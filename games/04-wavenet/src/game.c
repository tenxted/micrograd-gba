#include "game.h"
#include "gfx.h"
#include "platform.h"
#include "wn.h"
#include "fx.h"
#ifdef HOST
#include <stdio.h>
#endif

#define NLEVEL 8
#define GOAL (FX_ONE + FX_HALF)

enum { SC_TITLE = 0, SC_SELECT, SC_BRIEF, SC_PLAY, SC_RANK };
enum { KN_TREE = 0, KN_TANH, KN_EMB, KN_LOSS, KN_LIN, KN_LR };

#if !defined(HOST) && !defined(WASM)
static WnNet g_net __attribute__((section(".ewram")));
#else
static WnNet g_net;
#endif

static WnCfg g_snap;
static int g_screen;
static int g_level;
static int g_sel;
static int g_frame;
static int g_run;
static int g_mode;
static int g_lens;
static int g_knob;
static int g_slot;
static int g_streak;
static u16 g_cleared;
static u8 g_rank[NLEVEL];
static int g_last_rank;
static int g_last_patches;
static int g_last_epochs;

static const char *k_name[NLEVEL] = {
    "FLAT", "ACCUM", "TANH", "UPHILL",
    "SCALE", "MATMUL", "TWIN", "GAUNTLET"
};

static const char *k_why[NLEVEL] = {
    "FLAT SLAB, NO PAIRS",
    "EMB OVERWRITES",
    "TANH DROPS 1-T*T",
    "LOSS CLIMBS UPHILL",
    "STEPS SKIP BATCH",
    "DX DIES IN TREE",
    "TWO KERNELS WRONG",
    "THREE KERNELS LEFT"
};

static const char *k_fixed[NLEVEL] = {
    "PAIRS FUSE UPWARD",
    "EMB ADDS EACH HIT",
    "TANH KEEPS 1-T*T",
    "LOSS POINTS DOWN",
    "STEP DIVIDES BY B",
    "DX FLOWS DOWN",
    "BOTH KERNELS CLEAN",
    "KERNELS ARE CLEAN"
};

static const char *k_hint[NLEVEL] = {
    "A TURNS THE TREE ON",
    "A USES += ON EMB",
    "A RESTORES 1-T*T",
    "A FLIPS THE LOSS SIGN",
    "A DIVIDES BY BATCH",
    "A RETURNS DX",
    "FIX EMB, THEN TANH",
    "FIX LOSS TANH EMB"
};

static const u8 k_knobs[NLEVEL][4] = {
    { KN_TREE },
    { KN_EMB },
    { KN_TANH },
    { KN_LOSS },
    { KN_LOSS, KN_LR },
    { KN_LIN },
    { KN_EMB, KN_TANH },
    { KN_LOSS, KN_TANH, KN_EMB }
};
static const u8 k_nknob[NLEVEL] = { 1, 1, 1, 1, 2, 1, 2, 3 };
static const u8 k_par_p[NLEVEL] = { 1, 1, 1, 1, 1, 1, 2, 3 };
static const int k_par_e[NLEVEL] = { 36, 36, 36, 36, 36, 36, 36, 36 };

static int hit(u16 k, u16 p, u16 m) { return (k & m) && !(p & m); }

static int fast_on(void) { return g_mode & 1; }
static int names_on(void) { return g_mode >= 2; }

static void take_snap(void) { g_snap = g_net.cfg; }

static int count_patches(void) {
    int n = 0;
    if (g_net.cfg.tree != g_snap.tree) n++;
    if (g_net.cfg.tanh_bw != g_snap.tanh_bw) n++;
    if (g_net.cfg.emb_bw != g_snap.emb_bw) n++;
    if (g_net.cfg.loss_bw != g_snap.loss_bw) n++;
    if (g_net.cfg.lin_bw != g_snap.lin_bw) n++;
    if (g_net.cfg.lr_i != g_snap.lr_i) n++;
    return n;
}

static int rank_of(int patches, int epochs) {
    if (patches <= k_par_p[g_level] && epochs <= k_par_e[g_level]) {
        return 3;
    }
    if (patches <= k_par_p[g_level] + 1 && epochs <= k_par_e[g_level] * 3) {
        return 2;
    }
    return 1;
}

static int lesson_ok(void) {
    WnCfg *c = &g_net.cfg;
    switch (g_level) {
    case 0: return c->tree == 1;
    case 1: return c->emb_bw == PATCH_OK;
    case 2: return c->tanh_bw == PATCH_OK;
    case 3: return c->loss_bw == PATCH_OK;
    case 4: return c->loss_bw == PATCH_OK;
    case 5: return c->lin_bw == PATCH_OK;
    case 6: return c->emb_bw == PATCH_OK && c->tanh_bw == PATCH_OK;
    default: return c->loss_bw == PATCH_OK && c->tanh_bw == PATCH_OK && c->emb_bw == PATCH_OK;
    }
}

static int metric_ok(void) { return g_net.nll <= GOAL; }

static void load_level(int level) {
    WnCfg c;
    g_level = level;
    if (g_level < 0) g_level = 0;
    if (g_level >= NLEVEL) g_level = NLEVEL - 1;
    wn_default(&c);
    switch (g_level) {
    case 0: c.tree = 0; break;
    case 1: c.emb_bw = PATCH_NO_ACCUM; break;
    case 2: c.tanh_bw = PATCH_SKIP_SQ; break;
    case 3: c.loss_bw = PATCH_SIGN; break;
    case 4: c.loss_bw = PATCH_BAD_SCALE; break;
    case 5: c.lin_bw = PATCH_DROP_DX; break;
    case 6:
        c.emb_bw = PATCH_NO_ACCUM;
        c.tanh_bw = PATCH_SKIP_SQ;
        break;
    default:
        c.loss_bw = PATCH_SIGN;
        c.tanh_bw = PATCH_SKIP_SQ;
        c.emb_bw = PATCH_NO_ACCUM;
        break;
    }
    g_net.cfg = c;
    wn_reset(&g_net);
    take_snap();
    g_knob = 0;
    g_slot = 7;
    g_streak = 0;
    g_run = 0;
    g_mode = 0;
    g_lens = 0;
    g_screen = SC_BRIEF;
}

static void cycle_knob(void) {
    WnCfg *c = &g_net.cfg;
    int id = k_knobs[g_level][g_knob];
    if (id == KN_TREE) {
        c->tree = (u8)(c->tree ? 0 : 1);
    } else if (id == KN_TANH) {
        c->tanh_bw = (u8)(c->tanh_bw == PATCH_OK ? PATCH_SKIP_SQ : PATCH_OK);
    } else if (id == KN_EMB) {
        c->emb_bw = (u8)(c->emb_bw == PATCH_OK ? PATCH_NO_ACCUM : PATCH_OK);
    } else if (id == KN_LOSS) {
        if (c->loss_bw == PATCH_OK) c->loss_bw = PATCH_SIGN;
        else if (c->loss_bw == PATCH_SIGN) c->loss_bw = PATCH_BAD_SCALE;
        else c->loss_bw = PATCH_OK;
    } else if (id == KN_LIN) {
        c->lin_bw = (u8)(c->lin_bw == PATCH_OK ? PATCH_DROP_DX : PATCH_OK);
    } else {
        c->lr_i = (u8)((c->lr_i + 1) % 5);
    }
    g_streak = 0;
    wn_reset(&g_net);
    plat_sfx(SFX_OK);
}

static void restore_snap(void) {
    g_net.cfg = g_snap;
    g_streak = 0;
    g_run = 0;
    wn_reset(&g_net);
}

static void after_epoch(void) {
    if (lesson_ok() && metric_ok()) {
        g_streak++;
    } else {
        g_streak = 0;
    }
    if (g_streak >= 2 && g_screen == SC_PLAY) {
        int patches = count_patches();
        int rank = rank_of(patches, g_net.epoch);
        g_last_rank = rank;
        g_last_patches = patches;
        g_last_epochs = g_net.epoch;
        g_rank[g_level] = (u8)rank;
        g_cleared = (u16)(g_cleared | (1u << g_level));
        g_run = 0;
        g_screen = SC_RANK;
        plat_sfx(SFX_WIN);
    }
}

static void knob_line(int id, char *b) {
    WnCfg *c = &g_net.cfg;
    const char *s = "LR";
    int i = 0;
    if (id == KN_TREE) s = c->tree ? "TREE  8-4-2-1" : "TREE  FLAT";
    else if (id == KN_TANH) s = c->tanh_bw == PATCH_OK ? "TANH  DH*(1-TT)" : "TANH  PASSTHRU";
    else if (id == KN_EMB) s = c->emb_bw == PATCH_OK ? "EMB   +=" : "EMB   OVERWRITE";
    else if (id == KN_LOSS) {
        if (c->loss_bw == PATCH_SIGN) s = "LOSS  P+Y";
        else if (c->loss_bw == PATCH_BAD_SCALE) s = "LOSS  NO /B";
        else s = "LOSS  P-Y";
    } else if (id == KN_LIN) s = c->lin_bw == PATCH_OK ? "LIN   DX=DY*WT" : "LIN   DX=0";
    while (s[i] && i < 22) {
        b[i] = s[i];
        i++;
    }
    b[i] = 0;
}

static int knob_bad(int id) {
    WnCfg *c = &g_net.cfg;
    if (id == KN_TREE) return !c->tree;
    if (id == KN_TANH) return c->tanh_bw != PATCH_OK;
    if (id == KN_EMB) return c->emb_bw != PATCH_OK;
    if (id == KN_LOSS) return c->loss_bw != PATCH_OK;
    if (id == KN_LIN) return c->lin_bw != PATCH_OK;
    return 0;
}

static u8 node_col(int idx) {
    int m = g_lens == 1 ? g_net.gmag[idx] : g_net.mag[idx];
    if (g_lens == 2) {
        if (!g_net.cfg.tree) return C_BAD;
        if (g_net.cfg.lin_bw != PATCH_OK && idx < 7) return C_BAD;
        if (g_net.cfg.tanh_bw != PATCH_OK && idx < 7) return C_MARK;
        if (g_net.cfg.emb_bw != PATCH_OK && idx >= 7) return C_BAD;
        if (g_net.cfg.loss_bw != PATCH_OK && idx == 0) return C_BAD;
    }
    if (m >= 10) return C_WHITE;
    if (m >= 6) return C_DATA;
    if (m >= 2) return C_DATA_DIM;
    return C_PANEL;
}

static void draw_node(int x, int y, int w, int h, int idx, int on) {
    u8 face = node_col(idx);
    u8 edge = on ? C_GOLD : C_WIRE;
    gfx_rect(x, y, w, h, face);
    gfx_frame(x, y, w, h, edge);
}

static int repeated_earlier(int i) {
    int k;
    int tok = g_net.show_ctx[i];
    if (g_net.cfg.emb_bw != PATCH_NO_ACCUM) return 0;
    for (k = i + 1; k < WN_BLK; k++) {
        if (g_net.show_ctx[k] == tok) return 1;
    }
    return 0;
}

static void draw_tree(void) {
    int i;
    int lx[8];
    int py[4], px[4];
    int mx[2];
    int base = 16;
    for (i = 0; i < 8; i++) lx[i] = 6 + i * 16;
    for (i = 0; i < 4; i++) {
        px[i] = (lx[2 * i] + lx[2 * i + 1] + 10) / 2;
        py[i] = base + 36;
    }
    mx[0] = (px[0] + px[1]) / 2;
    mx[1] = (px[2] + px[3]) / 2;
    if (!g_net.cfg.tree) {
        gfx_rect(lx[0], base + 28, lx[7] + 14 - lx[0], 14, C_BAD);
        gfx_frame(lx[0], base + 28, lx[7] + 14 - lx[0], 14, C_GOLD);
        gfx_text(lx[0] + 36, base + 31, "FLAT", C_WHITE);
        for (i = 0; i < 8; i++) {
            gfx_line(lx[i] + 6, base + 42, lx[i] + 6, base + 62, C_WIRE);
        }
    } else {
        int rx = (mx[0] + mx[1]) / 2 - 7;
        draw_node(rx, base + 4, 16, 12, 0, g_slot < 0);
        gfx_line(mx[0], base + 22, rx + 4, base + 16, C_WIRE_ON);
        gfx_line(mx[1], base + 22, rx + 12, base + 16, C_WIRE_ON);
        draw_node(mx[0] - 7, base + 22, 14, 12, 1, 0);
        draw_node(mx[1] - 7, base + 22, 14, 12, 2, 0);
        for (i = 0; i < 4; i++) {
            int parent = i < 2 ? mx[0] : mx[1];
            gfx_line(px[i], py[i], parent, base + 34, C_WIRE);
            draw_node(px[i] - 6, py[i], 12, 10, 3 + i, 0);
            gfx_line(lx[2 * i] + 6, base + 62, px[i] - 2, py[i] + 10, C_WIRE);
            gfx_line(lx[2 * i + 1] + 6, base + 62, px[i] + 2, py[i] + 10, C_WIRE);
        }
    }
    for (i = 0; i < 8; i++) {
        char lab[2];
        int tok = g_net.show_ctx[i];
        u8 col = C_INK;
        lab[0] = tok == 0 ? '.' : (char)('A' + tok - 1);
        lab[1] = 0;
        draw_node(lx[i], base + 62, 14, 14, 7 + i, i == g_slot);
        gfx_text(lx[i] + 3, base + 65, lab, col);
        if (repeated_earlier(i)) {
            gfx_text(lx[i] + 8, base + 54, "!", C_BAD);
        }
    }
}

static void draw_side(void) {
    int x = 148;
    int y = 16;
    if (!names_on()) {
        int i;
        int n = g_net.curve_n;
        int goal_y;
        gfx_frame(x, y, 88, 74, C_GOLD_DIM);
        gfx_text(x + 4, y + 2, "NLL", C_MUTED);
        goal_y = y + 68 - (int)((s64)GOAL * 52 / FX_FROM_INT(4));
        if (goal_y < y + 12) goal_y = y + 12;
        gfx_hline(x + 2, goal_y, 84, C_GOLD_DIM);
        for (i = 1; i < n; i++) {
            int x0 = x + 4 + (i - 1) * 76 / (n - 1);
            int x1 = x + 4 + i * 76 / (n - 1);
            int y0 = y + 68 - (int)((s64)g_net.curve[i - 1] * 52 / FX_FROM_INT(4));
            int y1 = y + 68 - (int)((s64)g_net.curve[i] * 52 / FX_FROM_INT(4));
            if (y0 < y + 12) y0 = y + 12;
            if (y1 < y + 12) y1 = y + 12;
            if (y0 > y + 68) y0 = y + 68;
            if (y1 > y + 68) y1 = y + 68;
            gfx_line(x0, y0, x1, y1, C_PLOT);
        }
    }
}

static void draw_names(void) {
    int i;
    gfx_text(148, 16, "SAYS", C_MUTED);
    for (i = 0; i < WN_NAMES; i++) {
        u8 col = g_net.say_stop[i] ? C_INK : C_BAD;
        const char *s = g_net.say[i][0] ? g_net.say[i] : "-";
        gfx_text(148, 28 + i * 14, s, col);
    }
}

static void draw_hud(void) {
    gfx_text(4, 2, k_name[g_level], C_TITLE);
    gfx_fx(76, 2, g_net.nll, C_WHITE);
    gfx_text(128, 2, g_lens == 0 ? "ACT" : g_lens == 1 ? "GRAD" : "BUG", C_MUTED);
    gfx_text(168, 2, fast_on() ? "4X" : "1X", C_GOLD);
    gfx_text(192, 2, names_on() ? "SAY" : "PLOT", C_MUTED);
}

static void draw_knobs(void) {
    int i;
    int n = k_nknob[g_level];
    for (i = 0; i < n; i++) {
        char line[24];
        int id = k_knobs[g_level][i];
        int y = 100 + i * 10;
        u8 col = i == g_knob ? C_GOLD : C_MUTED;
        int k;
        for (k = 0; k < 24; k++) line[k] = 0;
        knob_line(id, line);
        gfx_text(4, y, line, col);
        if (id == KN_LR) {
            gfx_fx(28, y, g_net.lr, col);
        }
        if (knob_bad(id)) {
            gfx_text(132, y, "!", C_BAD);
        }
    }
}

static void gfx_int(int x, int y, int v, u8 c) {
    char dig[8];
    int n = 0;
    int i;
    if (v < 0) {
        v = 0;
    }
    if (v == 0) {
        gfx_text(x, y, "0", c);
        return;
    }
    while (v > 0 && n < 6) {
        dig[n++] = (char)('0' + (v % 10));
        v /= 10;
    }
    for (i = 0; i < n; i++) {
        char one[2];
        one[0] = dig[n - 1 - i];
        one[1] = 0;
        gfx_text(x + i * 8, y, one, c);
    }
}

static void draw_play(void) {
    draw_hud();
    gfx_hline(0, 12, 240, C_GOLD_DIM);
    draw_tree();
    if (names_on()) draw_names();
    else draw_side();
    gfx_hline(0, 96, 240, C_GOLD_DIM);
    draw_knobs();
    gfx_text(4, 132, k_hint[g_level], C_MUTED);
    gfx_text(4, 142, lesson_ok() ? k_fixed[g_level] : k_why[g_level], lesson_ok() ? C_GOOD : C_MARK);
    gfx_text(176, 142, "E", C_MUTED);
    gfx_int(188, 142, g_net.epoch, C_WHITE);
    gfx_text(4, 152, g_run ? "RUN" : "PAUSE", g_run ? C_GOOD : C_MUTED);
}

static void draw_title(void) {
    gfx_center(28, "SABOTAGED", C_GOLD);
    gfx_center(44, "WAVENET", C_TITLE);
    gfx_center(64, "8 TO 4 TO 2 TO 1", C_MUTED);
    gfx_center(88, "PATCH THE BACKWARD", C_INK);
    gfx_center(100, "PASS. WATCH THE TREE.", C_INK);
    gfx_center(132, "START", C_GOLD);
}

static void draw_select(void) {
    int i;
    gfx_text(4, 2, "CASES", C_TITLE);
    for (i = 0; i < NLEVEL; i++) {
        int y = 16 + i * 16;
        u8 col = i == g_sel ? C_GOLD : C_INK;
        char n[2];
        n[0] = (char)('1' + i);
        n[1] = 0;
        if (i == g_sel) gfx_rect(2, y - 2, 150, 14, C_BOX_ON);
        gfx_text(6, y, n, col);
        gfx_text(22, y, k_name[i], col);
        if (g_cleared & (1u << i)) {
            gfx_text(100, y, g_rank[i] == 3 ? "S" : g_rank[i] == 2 ? "A" : "B", C_GOOD);
        }
    }
    gfx_text(160, 40, "8 CHAR", C_MUTED);
    gfx_text(160, 52, "CONTEXT", C_MUTED);
    gfx_text(160, 72, "PAIRS", C_MUTED);
    gfx_text(160, 84, "FUSE UP", C_MUTED);
}

static void draw_brief(void) {
    gfx_text(4, 16, k_name[g_level], C_TITLE);
    gfx_text(4, 36, k_why[g_level], C_MARK);
    gfx_text(4, 56, k_hint[g_level], C_INK);
    gfx_text(4, 84, "TREE  8-4-2-1", C_MUTED);
    gfx_text(4, 96, "GOAL  NLL 1.50", C_MUTED);
    gfx_center(132, "A STARTS", C_GOLD);
}

static void draw_rank(void) {
    const char *r = g_last_rank == 3 ? "S" : g_last_rank == 2 ? "A" : "B";
    gfx_center(28, k_name[g_level], C_TITLE);
    gfx_center(48, r, C_GOLD);
    gfx_text(70, 72, "PATCHES", C_MUTED);
    gfx_int(140, 72, g_last_patches, C_WHITE);
    gfx_text(70, 86, "EPOCHS", C_MUTED);
    gfx_int(140, 86, g_last_epochs, C_WHITE);
    gfx_fx(70, 108, g_net.nll, C_DATA);
    gfx_center(136, "A  NEXT", C_GOLD);
}

void game_init(void) {
    int i;
    gfx_init_pal();
    g_screen = SC_TITLE;
    g_level = 0;
    g_sel = 0;
    g_cleared = 0;
    for (i = 0; i < NLEVEL; i++) g_rank[i] = 0;
    wn_default(&g_net.cfg);
    wn_reset(&g_net);
}

void game_update(u16 keys, u16 prev) {
    if (g_screen == SC_TITLE) {
        if (hit(keys, prev, KEY_START) || hit(keys, prev, KEY_A)) {
            g_screen = SC_SELECT;
            plat_sfx(SFX_BLIP);
        }
        return;
    }
    if (g_screen == SC_SELECT) {
        if (hit(keys, prev, KEY_UP)) g_sel = (g_sel + NLEVEL - 1) % NLEVEL;
        if (hit(keys, prev, KEY_DOWN)) g_sel = (g_sel + 1) % NLEVEL;
        if (hit(keys, prev, KEY_A) || hit(keys, prev, KEY_START)) {
            load_level(g_sel);
            plat_sfx(SFX_BLIP);
        }
        if (hit(keys, prev, KEY_B)) g_screen = SC_TITLE;
        return;
    }
    if (g_screen == SC_BRIEF) {
        if (hit(keys, prev, KEY_A) || hit(keys, prev, KEY_START)) {
            g_screen = SC_PLAY;
            g_run = 0;
            plat_sfx(SFX_BLIP);
        }
        if (hit(keys, prev, KEY_B)) g_screen = SC_SELECT;
        return;
    }
    if (g_screen == SC_RANK) {
        if (hit(keys, prev, KEY_A) || hit(keys, prev, KEY_START)) {
            if (g_level + 1 < NLEVEL) load_level(g_level + 1);
            else g_screen = SC_SELECT;
            plat_sfx(SFX_BLIP);
        }
        if (hit(keys, prev, KEY_B)) g_screen = SC_SELECT;
        return;
    }
    if (hit(keys, prev, KEY_UP)) {
        g_knob--;
        if (g_knob < 0) g_knob = k_nknob[g_level] - 1;
    }
    if (hit(keys, prev, KEY_DOWN)) {
        g_knob++;
        if (g_knob >= k_nknob[g_level]) g_knob = 0;
    }
    if (hit(keys, prev, KEY_LEFT)) {
        g_slot--;
        if (g_slot < 0) g_slot = 7;
    }
    if (hit(keys, prev, KEY_RIGHT)) {
        g_slot++;
        if (g_slot > 7) g_slot = 0;
    }
    if (hit(keys, prev, KEY_A)) cycle_knob();
    if (hit(keys, prev, KEY_B)) {
        restore_snap();
        plat_sfx(SFX_BAD);
    }
    if (hit(keys, prev, KEY_START)) {
        g_run = !g_run;
        plat_sfx(SFX_BLIP);
    }
    if (hit(keys, prev, KEY_SELECT)) {
        g_mode = (g_mode + 1) & 3;
        plat_sfx(SFX_BLIP);
    }
    if (hit(keys, prev, KEY_L)) {
        g_lens = (g_lens + 2) % 3;
    }
    if (hit(keys, prev, KEY_R)) {
        g_lens = (g_lens + 1) % 3;
    }
    if (g_run) {
        g_frame++;
        if (fast_on()) {
            if ((g_frame & 1) == 0 && wn_train_steps(&g_net, 64)) after_epoch();
        } else if ((g_frame & 7) == 0 && wn_train_steps(&g_net, 1)) {
            after_epoch();
        }
    }
}

void game_draw(void) {
    gfx_clear(C_NAVY);
    if (g_screen == SC_TITLE) draw_title();
    else if (g_screen == SC_SELECT) draw_select();
    else if (g_screen == SC_BRIEF) draw_brief();
    else if (g_screen == SC_RANK) draw_rank();
    else draw_play();
}

#ifdef HOST
static int solved_now(void) { return lesson_ok() && metric_ok(); }

void game_boot_level(int level) {
    load_level(level);
    g_screen = SC_PLAY;
}

void game_host_fix(void) {
    WnCfg *c = &g_net.cfg;
    if (g_level == 0) c->tree = 1;
    if (g_level == 1) c->emb_bw = PATCH_OK;
    if (g_level == 2) c->tanh_bw = PATCH_OK;
    if (g_level == 3) c->loss_bw = PATCH_OK;
    if (g_level == 4) c->loss_bw = PATCH_OK;
    if (g_level == 5) c->lin_bw = PATCH_OK;
    if (g_level == 6) {
        c->emb_bw = PATCH_OK;
        c->tanh_bw = PATCH_OK;
    }
    if (g_level == 7) {
        c->loss_bw = PATCH_OK;
        c->tanh_bw = PATCH_OK;
        c->emb_bw = PATCH_OK;
    }
    g_streak = 0;
    wn_reset(&g_net);
    g_screen = SC_PLAY;
}

void game_host_epochs(int n) {
    int i;
    for (i = 0; i < n; i++) {
        if (g_screen != SC_PLAY) return;
        while (!wn_train_steps(&g_net, 1)) {
        }
        after_epoch();
    }
}

int game_screen(void) { return g_screen; }

int game_host_test(void) {
    int fails = 0;
    int level;
    WnNet probe;
    if (wn_ln(FX_ONE) != 0) {
        printf("ln1\n");
        fails++;
    }
    if (wn_ln(FX_FROM_INT(27)) < FX_FROM_INT(3) || wn_ln(FX_FROM_INT(27)) > FX_FROM_INT(3) + FX_HALF) {
        printf("ln27\n");
        fails++;
    }
    if (fx_abs(wn_exp(0) - FX_ONE) > FX_ONE / 50) {
        printf("exp\n");
        fails++;
    }
    wn_default(&probe.cfg);
    if (!wn_grad_ok(&probe)) {
        printf("grad\n");
        fails++;
    }
    for (level = 0; level < NLEVEL; level++) {
        int e;
        game_boot_level(level);
        for (e = 0; e < k_par_e[level]; e++) {
            while (!wn_train_steps(&g_net, 1)) {
            }
            if (g_screen == SC_PLAY && solved_now()) after_epoch();
        }
        if (g_screen == SC_RANK || solved_now()) {
            printf("L%d unfixed solved nll %.2f\n", level, g_net.nll / 65536.0);
            fails++;
        }
        game_host_fix();
        for (e = 0; e < k_par_e[level]; e++) {
            if (g_screen != SC_PLAY) break;
            while (!wn_train_steps(&g_net, 1)) {
            }
            after_epoch();
        }
        if (g_screen != SC_RANK || g_last_rank < 2) {
            printf("L%d fix missed rank %d nll %.2f epoch %d tree %d th %d emb %d loss %d lin %d\n",
                   level, g_screen == SC_RANK ? g_last_rank : 0,
                   g_net.nll / 65536.0, g_net.epoch,
                   g_net.cfg.tree, g_net.cfg.tanh_bw, g_net.cfg.emb_bw,
                   g_net.cfg.loss_bw, g_net.cfg.lin_bw);
            fails++;
        }
    }
    return fails;
}
#endif
