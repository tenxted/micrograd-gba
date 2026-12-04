#include "game.h"
#include "gfx.h"
#include "platform.h"
#include "gpt.h"
#include "fx.h"
#ifdef HOST
#include <stdio.h>
#endif

#define NLEVEL 8
#define GOAL ((FX_ONE * 145) / 100)

enum { SC_TITLE = 0, SC_SELECT, SC_BRIEF, SC_PLAY, SC_RANK };
enum { KN_POS = 0, KN_CAUSAL, KN_SCALE, KN_RESID, KN_LN, KN_HEADS };

#if !defined(HOST) && !defined(WASM)
static GptNet g_net __attribute__((section(".ewram")));
#else
static GptNet g_net;
#endif

static GptCfg g_snap;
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
    "LEAK", "POS", "SCALE", "RESID",
    "NORM", "HEADS", "BOTH", "MELT"
};

static const char *k_why[NLEVEL] = {
    "FUTURE CELLS ARE LIT",
    "NO POSITION SIGNAL",
    "DOTS ARE UNSCALED",
    "RESIDUAL OVERWRITES",
    "NORMS DRIFT EACH STEP",
    "ONLY ONE HEAD IS ON",
    "LEAK AND NO SCALE",
    "POS MASK AND +RES"
};

static const char *k_fixed[NLEVEL] = {
    "CAUSAL MASK HOLDS",
    "POS ADDED TO TOKENS",
    "SCORES DIVIDED BY DK",
    "RESIDUAL ADDS BACK",
    "LAYERNORM IS ON",
    "TWO HEADS ARE ON",
    "MASK AND SCALE ON",
    "BLOCKS ARE PATCHED"
};

static const char *k_hint[NLEVEL] = {
    "A MASKS THE FUTURE",
    "A ADDS POSITIONS",
    "A DIVIDES BY SQRT",
    "A RESTORES + RESID",
    "A TURNS NORM ON",
    "A TURNS HEAD 2 ON",
    "FIX MASK, THEN SCALE",
    "FIX POS MASK +RES"
};

static const u8 k_knobs[NLEVEL][4] = {
    { KN_CAUSAL },
    { KN_POS },
    { KN_SCALE },
    { KN_RESID },
    { KN_LN },
    { KN_HEADS },
    { KN_CAUSAL, KN_SCALE },
    { KN_POS, KN_CAUSAL, KN_RESID }
};
static const u8 k_nknob[NLEVEL] = { 1, 1, 1, 1, 1, 1, 2, 3 };
static const u8 k_par_p[NLEVEL] = { 1, 1, 1, 1, 1, 1, 2, 3 };
static const int k_par_e[NLEVEL] = { 28, 28, 28, 28, 28, 28, 28, 28 };

static int hit(u16 k, u16 p, u16 m) { return (k & m) && !(p & m); }

static int fast_on(void) { return g_mode & 1; }
static int names_on(void) { return g_mode >= 2; }

static int heads_now(void) { return g_net.cfg.n_heads >= 2 ? 2 : 1; }

static void take_snap(void) { g_snap = g_net.cfg; }

static int count_patches(void) {
    int n = 0;
    if (g_net.cfg.pos != g_snap.pos) n++;
    if (g_net.cfg.causal != g_snap.causal) n++;
    if (g_net.cfg.scale != g_snap.scale) n++;
    if (g_net.cfg.resid != g_snap.resid) n++;
    if (g_net.cfg.ln != g_snap.ln) n++;
    if (g_net.cfg.n_heads != g_snap.n_heads) n++;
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
    GptCfg *c = &g_net.cfg;
    switch (g_level) {
    case 0: return c->causal == 1;
    case 1: return c->pos == 1;
    case 2: return c->scale == 1;
    case 3: return c->resid == 1;
    case 4: return c->ln == 1;
    case 5: return c->n_heads >= 2;
    case 6: return c->causal == 1 && c->scale == 1;
    default: return c->pos == 1 && c->causal == 1 && c->resid == 1;
    }
}

static int metric_ok(void) { return g_net.nll <= GOAL; }

static void load_level(int level) {
    GptCfg c;
    g_level = level;
    if (g_level < 0) g_level = 0;
    if (g_level >= NLEVEL) g_level = NLEVEL - 1;
    gpt_default(&c);
    switch (g_level) {
    case 0: c.causal = 0; break;
    case 1: c.pos = 0; break;
    case 2: c.scale = 0; break;
    case 3: c.resid = 0; break;
    case 4: c.ln = 0; break;
    case 5: c.n_heads = 1; break;
    case 6:
        c.causal = 0;
        c.scale = 0;
        break;
    default:
        c.n_layers = 2;
        c.pos = 0;
        c.causal = 0;
        c.resid = 0;
        break;
    }
    g_net.cfg = c;
    gpt_reset(&g_net);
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
    GptCfg *c = &g_net.cfg;
    int id = k_knobs[g_level][g_knob];
    if (id == KN_POS) c->pos = (u8)(c->pos ? 0 : 1);
    else if (id == KN_CAUSAL) c->causal = (u8)(c->causal ? 0 : 1);
    else if (id == KN_SCALE) c->scale = (u8)(c->scale ? 0 : 1);
    else if (id == KN_RESID) c->resid = (u8)(c->resid ? 0 : 1);
    else if (id == KN_LN) c->ln = (u8)(c->ln ? 0 : 1);
    else c->n_heads = (u8)(c->n_heads >= 2 ? 1 : 2);
    g_streak = 0;
    gpt_reset(&g_net);
    plat_sfx(SFX_OK);
}

static void restore_snap(void) {
    g_net.cfg = g_snap;
    g_streak = 0;
    g_run = 0;
    gpt_reset(&g_net);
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
    GptCfg *c = &g_net.cfg;
    const char *s = "HEADS  1";
    int i = 0;
    if (id == KN_POS) s = c->pos ? "POS EMBED ON" : "POS EMBED OFF";
    else if (id == KN_CAUSAL) s = c->causal ? "CAUSAL MASK ON" : "CAUSAL MASK OFF";
    else if (id == KN_SCALE) s = c->scale ? "QK SCALE ON" : "QK SCALE OFF";
    else if (id == KN_RESID) s = c->resid ? "RESID  +=" : "RESID  ASSIGN";
    else if (id == KN_LN) s = c->ln ? "LAYERNORM ON" : "LAYERNORM OFF";
    else s = c->n_heads >= 2 ? "HEADS  2" : "HEADS  1";
    while (s[i] && i < 22) {
        b[i] = s[i];
        i++;
    }
    b[i] = 0;
}

static int knob_bad(int id) {
    GptCfg *c = &g_net.cfg;
    if (id == KN_POS) return !c->pos;
    if (id == KN_CAUSAL) return !c->causal;
    if (id == KN_SCALE) return !c->scale;
    if (id == KN_RESID) return !c->resid;
    if (id == KN_LN) return !c->ln;
    return c->n_heads < 2;
}

static int lens_head(void) {
    if (g_lens == 0) return 0;
    if (g_lens == 1 && heads_now() == 2) return 1;
    return 0;
}

static int lens_leak(void) {
    return g_lens == 2 || (g_lens == 1 && heads_now() == 1);
}

static void draw_grid(void) {
    int row;
    int col;
    int head = lens_head();
    int leak = lens_leak();
    int x0 = 20;
    int y0 = 24;
    for (col = 0; col < GPT_T; col++) {
        char d[2];
        d[0] = (char)('0' + col);
        d[1] = 0;
        gfx_text(x0 + col * 11 + 1, 16, d, col == g_slot ? C_GOLD : C_MUTED);
    }
    for (row = 0; row < GPT_T; row++) {
        char d[2];
        char tok[2];
        int ch = g_net.show_tok[row];
        d[0] = (char)('0' + row);
        d[1] = 0;
        tok[0] = ch == 0 ? '.' : (char)('A' + ch - 1);
        tok[1] = 0;
        gfx_text(8, y0 + row * 8, d, row == g_slot ? C_GOLD : C_MUTED);
        gfx_text(112, y0 + row * 8, tok, C_INK);
        for (col = 0; col < GPT_T; col++) {
            int x = x0 + col * 11;
            int y = y0 + row * 8;
            u8 a = g_net.att[head][row * GPT_T + col];
            int future = col > row;
            int masked = g_net.cfg.causal && future;
            u8 face = C_BOX;
            u8 edge = row == g_slot ? C_GOLD : C_WIRE;
            if (masked) {
                face = C_NAVY;
            } else if (leak && future) {
                face = a >= 40 ? C_BAD : C_MARK;
            } else if (a >= 200) {
                face = C_WHITE;
            } else if (a >= 120) {
                face = C_DATA;
            } else if (a >= 40) {
                face = C_DATA_DIM;
            }
            gfx_rect(x, y, 10, 7, face);
            gfx_frame(x, y, 10, 7, edge);
        }
    }
}

static void draw_bus(void) {
    GptCfg *c = &g_net.cfg;
    const char *lab[5] = { "POS", "MSK", "QK", "+R", "LN" };
    int on[5];
    int i;
    on[0] = c->pos;
    on[1] = c->causal;
    on[2] = c->scale;
    on[3] = c->resid;
    on[4] = c->ln;
    for (i = 0; i < 5; i++) {
        gfx_text(4 + i * 28, 88, lab[i], on[i] ? C_GOOD : C_BAD);
    }
}

static void draw_side(void) {
    int x = 148;
    int y = 16;
    if (!names_on()) {
        int i;
        int n = g_net.curve_n;
        int goal_y;
        gfx_frame(x, y, 88, 70, C_GOLD_DIM);
        gfx_text(x + 4, y + 2, "NLL", C_MUTED);
        goal_y = y + 64 - (int)((s64)GOAL * 48 / FX_FROM_INT(4));
        if (goal_y < y + 12) goal_y = y + 12;
        gfx_hline(x + 2, goal_y, 84, C_GOLD_DIM);
        for (i = 1; i < n; i++) {
            int x0 = x + 4 + (i - 1) * 76 / (n - 1);
            int x1 = x + 4 + i * 76 / (n - 1);
            int y0 = y + 64 - (int)((s64)g_net.curve[i - 1] * 48 / FX_FROM_INT(4));
            int y1 = y + 64 - (int)((s64)g_net.curve[i] * 48 / FX_FROM_INT(4));
            if (y0 < y + 12) y0 = y + 12;
            if (y1 < y + 12) y1 = y + 12;
            if (y0 > y + 64) y0 = y + 64;
            if (y1 > y + 64) y1 = y + 64;
            gfx_line(x0, y0, x1, y1, C_PLOT);
        }
    }
}

static void draw_names(void) {
    int i;
    gfx_text(148, 16, "SAYS", C_MUTED);
    for (i = 0; i < GPT_NAMES; i++) {
        u8 col = g_net.say_stop[i] ? C_INK : C_BAD;
        const char *s = g_net.say[i][0] ? g_net.say[i] : "-";
        gfx_text(148, 28 + i * 14, s, col);
    }
}

static void draw_hud(void) {
    const char *lens = "H0";
    gfx_text(4, 2, k_name[g_level], C_TITLE);
    gfx_fx(76, 2, g_net.nll, C_WHITE);
    if (lens_leak()) lens = "LEAK";
    else if (g_lens == 1) lens = "H1";
    gfx_text(128, 2, lens, C_MUTED);
    gfx_text(168, 2, fast_on() ? "4X" : "1X", C_GOLD);
    gfx_text(200, 2, names_on() ? "SAY" : "PLOT", C_MUTED);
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
        if (knob_bad(id)) {
            gfx_text(148, y, "!", C_BAD);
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
    draw_grid();
    draw_bus();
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
    gfx_center(44, "GPT", C_TITLE);
    gfx_center(64, "CAUSAL ATTENTION", C_MUTED);
    gfx_center(88, "PATCH THE MASK,", C_INK);
    gfx_center(100, "THE SCALE, THE SKIP.", C_INK);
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
        if (i == g_sel) gfx_rect(2, y - 2, 120, 14, C_BOX_ON);
        gfx_text(6, y, n, col);
        gfx_text(22, y, k_name[i], col);
        if (g_cleared & (1u << i)) {
            gfx_text(88, y, g_rank[i] == 3 ? "S" : g_rank[i] == 2 ? "A" : "B", C_GOOD);
        }
    }
    gfx_text(148, 28, "T = 8", C_MUTED);
    gfx_text(148, 40, "CAUSAL", C_MUTED);
    gfx_text(148, 52, "GRID", C_MUTED);
    gfx_text(148, 72, "2 HEADS", C_MUTED);
    gfx_text(148, 84, "QK / DK", C_MUTED);
}

static void draw_brief(void) {
    gfx_text(4, 16, k_name[g_level], C_TITLE);
    gfx_text(4, 36, k_why[g_level], C_MARK);
    gfx_text(4, 56, k_hint[g_level], C_INK);
    gfx_text(4, 84, "T=8  HEADS 2", C_MUTED);
    gfx_text(4, 96, "GOAL  NLL 1.45", C_MUTED);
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
    gpt_default(&g_net.cfg);
    gpt_reset(&g_net);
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
            if ((g_frame & 1) == 0 && gpt_train_steps(&g_net, 64)) after_epoch();
        } else if ((g_frame & 7) == 0 && gpt_train_steps(&g_net, 1)) {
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
    GptCfg *c = &g_net.cfg;
    if (g_level == 0) c->causal = 1;
    if (g_level == 1) c->pos = 1;
    if (g_level == 2) c->scale = 1;
    if (g_level == 3) c->resid = 1;
    if (g_level == 4) c->ln = 1;
    if (g_level == 5) c->n_heads = 2;
    if (g_level == 6) {
        c->causal = 1;
        c->scale = 1;
    }
    if (g_level == 7) {
        c->pos = 1;
        c->causal = 1;
        c->resid = 1;
    }
    g_streak = 0;
    gpt_reset(&g_net);
    g_screen = SC_PLAY;
}

void game_host_epochs(int n) {
    int i;
    for (i = 0; i < n; i++) {
        if (g_screen != SC_PLAY) return;
        while (!gpt_train_steps(&g_net, 1)) {
        }
        after_epoch();
    }
}

int game_screen(void) { return g_screen; }

int game_host_test(void) {
    int fails = 0;
    int level;
    GptNet probe;
    if (gpt_ln(FX_ONE) != 0) {
        printf("ln1\n");
        fails++;
    }
    if (gpt_ln(FX_FROM_INT(27)) < FX_FROM_INT(3) || gpt_ln(FX_FROM_INT(27)) > FX_FROM_INT(3) + FX_HALF) {
        printf("ln27\n");
        fails++;
    }
    if (fx_abs(gpt_exp(0) - FX_ONE) > FX_ONE / 50) {
        printf("exp\n");
        fails++;
    }
    gpt_default(&probe.cfg);
    if (!gpt_grad_ok(&probe)) {
        printf("grad\n");
        fails++;
    }
    for (level = 0; level < NLEVEL; level++) {
        int e;
        game_boot_level(level);
        for (e = 0; e < k_par_e[level]; e++) {
            while (!gpt_train_steps(&g_net, 1)) {
            }
            if (g_screen == SC_PLAY && solved_now()) after_epoch();
        }
        if (g_screen == SC_RANK || solved_now()) {
            printf("L%d unfixed solved nll %.2f leak %u spike %u c %u s %u p %u r %u n %u h %u\n",
                   level, g_net.nll / 65536.0, g_net.leak_pct, g_net.spike_pct,
                   g_net.cfg.causal, g_net.cfg.scale, g_net.cfg.pos, g_net.cfg.resid,
                   g_net.cfg.ln, g_net.cfg.n_heads);
            fails++;
        }
        game_host_fix();
        for (e = 0; e < k_par_e[level]; e++) {
            if (g_screen != SC_PLAY) break;
            while (!gpt_train_steps(&g_net, 1)) {
            }
            after_epoch();
        }
        if (g_screen != SC_RANK || g_last_rank < 2) {
            printf("L%d fix missed rank %d nll %.2f epoch %d c %u s %u p %u r %u n %u h %u lay %u\n",
                   level, g_screen == SC_RANK ? g_last_rank : 0,
                   g_net.nll / 65536.0, g_net.epoch,
                   g_net.cfg.causal, g_net.cfg.scale, g_net.cfg.pos, g_net.cfg.resid,
                   g_net.cfg.ln, g_net.cfg.n_heads, g_net.cfg.n_layers);
            fails++;
        }
    }
    return fails;
}
#endif
