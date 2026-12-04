#include "game.h"
#include "gfx.h"
#include "platform.h"
#include "lm.h"
#include "fx.h"
#ifdef HOST
#include <stdio.h>
#endif

#define NLEVEL 8

enum { SC_TITLE = 0, SC_SELECT, SC_BRIEF, SC_PLAY, SC_RANK };
enum { VIEW_HEAT = 0, VIEW_BARS, VIEW_LOSS };

enum {
    KN_DOT = 0,
    KN_NORM,
    KN_SMOOTH,
    KN_SHIFT,
    KN_LOSS,
    KN_SAMP,
    KN_BLOCK,
    KN_INIT,
    KN_LR
};

static const char *k_name[NLEVEL] = {
    "DOT MAP", "RAW ROW", "ZERO TRAP", "ECHO",
    "SIGN FLIP", "BLIND", "SAT NET", "MELTDOWN"
};

static const char *k_why[NLEVEL] = {
    "DOT IS THE WRONG SLOT",
    "ROWS ARE NOT PROBS",
    "A RARE NAME IS DEAD",
    "IT ECHOES ONE LETTER",
    "LOSS CLIMBS UPHILL",
    "CONTEXT IS ONE CHAR",
    "TANH IS PINNED SHUT",
    "FOUR FAULTS TO PATCH"
};

static const fx k_goal[NLEVEL] = {
    FX_ONE + FX_ONE / 2 + FX_ONE / 20,
    FX_FROM_INT(2),
    FX_FROM_INT(3) + (FX_ONE / 10) * 6,
    FX_FROM_INT(2),
    FX_FROM_INT(2),
    FX_ONE,
    FX_ONE + FX_ONE / 20,
    FX_ONE + FX_ONE / 20
};

static const u8 k_par_p[NLEVEL] = { 1, 1, 1, 2, 1, 1, 1, 4 };
static const int k_par_e[NLEVEL] = { 4, 4, 4, 4, 8, 16, 24, 24 };

static const u8 k_knobs[NLEVEL][4] = {
    { KN_DOT, 0, 0, 0 },
    { KN_NORM, 0, 0, 0 },
    { KN_SMOOTH, 0, 0, 0 },
    { KN_SHIFT, KN_SAMP, 0, 0 },
    { KN_LOSS, 0, 0, 0 },
    { KN_BLOCK, 0, 0, 0 },
    { KN_INIT, 0, 0, 0 },
    { KN_BLOCK, KN_LOSS, KN_SAMP, KN_LR }
};
static const u8 k_nknob[NLEVEL] = { 1, 1, 1, 2, 1, 1, 1, 4 };

static LM g_lm;
static LMCfg g_snap;
static fx g_lrs[4];
static u8 g_nlr;
static fx g_ref;
static int g_screen;
static int g_level;
static int g_sel;
static int g_frame;
static int g_run;
static int g_fast;
static int g_view;
static int g_knob;
static int g_row;
static int g_streak;
static u16 g_cleared;
static u8 g_rank[NLEVEL];
static int g_last_rank;
static int g_last_patches;
static int g_last_epochs;
static int g_model_gen;
static u8 g_heat_col[VOCAB * VOCAB];
static int g_heat_key;

static int hit(u16 k, u16 p, u16 m) { return (k & m) && !(p & m); }

static char row_ch(int row) {
    if (row <= 0 || row >= VOCAB) {
        return '.';
    }
    return (char)('A' + row - 1);
}

static void take_snap(void) { g_snap = g_lm.cfg; }

static int count_patches(void) {
    int n = 0;
    if (g_lm.cfg.dot_at != g_snap.dot_at) n++;
    if (g_lm.cfg.normalize != g_snap.normalize) n++;
    if (g_lm.cfg.smooth != g_snap.smooth) n++;
    if (g_lm.cfg.shift != g_snap.shift) n++;
    if (g_lm.cfg.neg_log != g_snap.neg_log) n++;
    if (g_lm.cfg.argmax != g_snap.argmax) n++;
    if (g_lm.cfg.block != g_snap.block) n++;
    if (g_lm.cfg.init_i != g_snap.init_i) n++;
    if (g_lm.cfg.lr_i != g_snap.lr_i) n++;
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
    switch (g_level) {
    case 0:
        return g_lm.cfg.dot_at == 0 && lm_stops(&g_lm) >= 4;
    case 1:
        return g_lm.cfg.normalize == 1;
    case 2:
        return g_lm.cfg.smooth == 1;
    case 3:
        return g_lm.cfg.shift && !g_lm.cfg.argmax && lm_unique_samples(&g_lm) >= 2;
    case 4:
        return g_lm.cfg.neg_log == 1;
    case 5:
        return g_lm.cfg.block == 3;
    case 6:
        return g_lm.cfg.init_i != 0;
    default:
        return g_lm.cfg.block == 3 && g_lm.cfg.neg_log && !g_lm.cfg.argmax && g_lm.cfg.lr_i != 0;
    }
}

static void after_epoch(void) {
    if (lesson_ok() && g_lm.nll < k_goal[g_level]) {
        g_streak++;
    } else {
        g_streak = 0;
    }
    if (g_streak >= 2 && g_screen == SC_PLAY) {
        g_last_patches = count_patches();
        g_last_epochs = g_lm.epoch;
        g_last_rank = rank_of(g_last_patches, g_last_epochs);
        g_rank[g_level] = (u8)g_last_rank;
        g_cleared = (u16)(g_cleared | (1u << g_level));
        g_run = 0;
        g_screen = SC_RANK;
        plat_sfx(SFX_WIN);
    }
}

static void boot_cfg(LMCfg *c) {
    lm_default(c);
    c->lr = FX_ONE / 4;
    c->lr_i = 0;
}

static void load_level(int id) {
    LMCfg c;
    if (id < 0) {
        id = 0;
    }
    if (id >= NLEVEL) {
        id = NLEVEL - 1;
    }
    g_level = id;
    g_knob = 0;
    g_row = 0;
    g_streak = 0;
    g_run = 0;
    g_fast = 0;
    g_view = VIEW_HEAT;
    boot_cfg(&c);
    g_nlr = 1;
    g_lrs[0] = FX_ONE / 4;
    switch (id) {
    case 0:
        c.dot_at = 1;
        break;
    case 1:
        c.normalize = 0;
        break;
    case 2:
        c.smooth = 0;
        c.eval_rare = 1;
        break;
    case 3:
        c.shift = 0;
        c.argmax = 1;
        break;
    case 4:
        c.mode = MODE_GRAD;
        c.neg_log = 0;
        c.lr = FX_ONE / 2;
        g_lrs[0] = c.lr;
        break;
    case 5:
        c.mode = MODE_MLP;
        c.block = 1;
        c.init_i = 2;
        c.lr = FX_ONE / 10;
        g_lrs[0] = c.lr;
        break;
    case 6:
        c.mode = MODE_MLP;
        c.block = 3;
        c.init_i = 0;
        c.lr = FX_ONE / 10;
        g_lrs[0] = c.lr;
        break;
    default:
        c.mode = MODE_MLP;
        c.block = 1;
        c.neg_log = 0;
        c.argmax = 1;
        c.init_i = 2;
        c.lr_i = 0;
        g_lrs[0] = FX_FROM_INT(2);
        g_lrs[1] = FX_ONE / 2;
        g_lrs[2] = FX_ONE / 10;
        g_lrs[3] = FX_ONE / 20;
        g_nlr = 4;
        c.lr = g_lrs[0];
        break;
    }
    g_lm.cfg = c;
    g_model_gen++;
    lm_reset_run(&g_lm);
    g_ref = lm_bigram_ref();
    take_snap();
}

static void cycle_knob(void) {
    u8 id = k_knobs[g_level][g_knob];
    LMCfg *c = &g_lm.cfg;
    switch (id) {
    case KN_DOT:
        c->dot_at = (u8)(c->dot_at ? 0 : 1);
        break;
    case KN_NORM:
        c->normalize = (u8)(c->normalize ? 0 : 1);
        break;
    case KN_SMOOTH:
        c->smooth = (u8)(c->smooth ? 0 : 1);
        break;
    case KN_SHIFT:
        c->shift = (u8)(c->shift ? 0 : 1);
        break;
    case KN_LOSS:
        c->neg_log = (u8)(c->neg_log ? 0 : 1);
        break;
    case KN_SAMP:
        c->argmax = (u8)(c->argmax ? 0 : 1);
        break;
    case KN_BLOCK:
        c->block = (u8)(c->block >= 3 ? 1 : c->block + 1);
        break;
    case KN_INIT:
        c->init_i = (u8)((c->init_i + 1) % 3);
        break;
    case KN_LR:
        c->lr_i = (u8)((c->lr_i + 1) % g_nlr);
        c->lr = g_lrs[c->lr_i];
        break;
    default:
        break;
    }
    g_streak = 0;
    g_model_gen++;
    lm_reset_run(&g_lm);
    plat_sfx(SFX_OK);
}

static void restore_snap(void) {
    g_lm.cfg = g_snap;
    g_streak = 0;
    g_run = 0;
    g_model_gen++;
    lm_reset_run(&g_lm);
}

static u8 heat_col(fx p, fx den) {
    fx t;
    if (den <= 0) {
        den = FX_ONE;
    }
    t = fx_div(p, den);
    if (t < FX_ONE / 32) {
        return C_NAVY;
    }
    if (t < FX_ONE / 10) {
        return C_DATA_DIM;
    }
    if (t < FX_ONE / 4) {
        return C_DATA;
    }
    if (t < FX_ONE / 2) {
        return C_GOLD;
    }
    return C_WHITE;
}

static void draw_hud(void) {
    gfx_rect(0, 0, SCREEN_W, 16, C_NAVY);
    gfx_hline(0, 16, SCREEN_W, C_GOLD_DIM);
    gfx_text(2, 4, k_name[g_level], C_TITLE);
    gfx_fx(108, 4, g_lm.nll, (lesson_ok() && g_lm.nll < k_goal[g_level]) ? C_GOOD : C_GRAD);
    gfx_text(168, 4, g_view == VIEW_BARS ? "BARS" : g_view == VIEW_LOSS ? "LOSS" : "HEAT", C_MUTED);
    gfx_text(208, 4, g_fast ? "4X" : "1X", C_INK);
}

static void draw_names(void) {
    int i;
    gfx_text(164, 18, "SAYS", C_MUTED);
    for (i = 0; i < LM_SAMPLES; i++) {
        int bad = !g_lm.sample_stop[i] || g_lm.samples[i][0] == '.';
        gfx_text(164, 30 + i * 10, g_lm.samples[i], bad ? C_BAD : C_INK);
    }
}

static void draw_heat(void) {
    int key = g_model_gen * 100000 + g_lm.epoch;
    int r;
    int c;
    gfx_text(96, 20, "CTX", C_MUTED);
    {
        char lab[2];
        lab[0] = row_ch(g_row);
        lab[1] = 0;
        gfx_text(96, 32, lab, C_GOLD);
    }
    if (key != g_heat_key) {
        fx p[VOCAB];
        for (r = 0; r < VOCAB; r++) {
            fx den = FX_ONE;
            fx mx = 0;
            lm_row_probs(&g_lm, r, p);
            if (!g_lm.cfg.normalize && g_lm.cfg.mode == MODE_COUNT) {
                for (c = 0; c < VOCAB; c++) {
                    if (p[c] > mx) {
                        mx = p[c];
                    }
                }
                den = mx > 0 ? mx : FX_ONE;
            }
            for (c = 0; c < VOCAB; c++) {
                g_heat_col[r * VOCAB + c] = heat_col(p[c], den);
            }
        }
        g_heat_key = key;
    }
    for (r = 0; r < VOCAB; r++) {
        for (c = 0; c < VOCAB; c++) {
            gfx_rect(4 + c * 3, 20 + r * 3, 3, 3, g_heat_col[r * VOCAB + c]);
        }
        if (r == g_row) {
            gfx_rect(2, 20 + r * 3, 2, 3, C_GOLD);
        }
    }
}

static void draw_bars(void) {
    fx p[VOCAB];
    int c;
    char lab[2];
    lm_row_probs(&g_lm, g_row, p);
    lab[0] = row_ch(g_row);
    lab[1] = 0;
    gfx_text(4, 18, "NEXT", C_MUTED);
    gfx_text(44, 18, lab, C_GOLD);
    for (c = 0; c < VOCAB; c++) {
        int h = fx_to_int(fx_mul(p[c] > FX_ONE ? FX_ONE : p[c], FX_FROM_INT(64)));
        int x = 6 + c * 5;
        u8 col = c == 0 ? C_MARK : (c == g_row ? C_GOLD : C_DATA);
        if (h < 1 && p[c] > 0) {
            h = 1;
        }
        if (h > 64) {
            h = 64;
        }
        gfx_rect(x, 96 - h, 4, h, col);
        gfx_hline(x, 97, 4, C_WIRE);
    }
    gfx_text(4, 102, ". A", C_MUTED);
    gfx_text(124, 102, "Z", C_MUTED);
}

static void draw_loss(void) {
    int x0 = 8;
    int y0 = 22;
    int w = 148;
    int h = 86;
    int i;
    fx peak = FX_FROM_INT(4);
    gfx_rect(x0, y0, w, h, C_NAVY);
    gfx_frame(x0, y0, w, h, C_WIRE);
    if (g_ref > 0 && g_ref < peak) {
        int y = y0 + h - 8 - fx_to_int(fx_mul(fx_div(g_ref, peak), FX_FROM_INT(h - 16)));
        gfx_hline(x0 + 2, y, w - 4, C_GOLD_DIM);
    }
    for (i = 1; i < g_lm.hist_n; i++) {
        int xa = x0 + 4 + (i - 1) * (w - 8) / (g_lm.hist_n > 1 ? g_lm.hist_n : 1);
        int xb = x0 + 4 + i * (w - 8) / (g_lm.hist_n > 1 ? g_lm.hist_n : 1);
        int ya = y0 + h - 8 - fx_to_int(fx_mul(fx_div(g_lm.hist[i - 1] > peak ? peak : g_lm.hist[i - 1], peak), FX_FROM_INT(h - 16)));
        int yb = y0 + h - 8 - fx_to_int(fx_mul(fx_div(g_lm.hist[i] > peak ? peak : g_lm.hist[i], peak), FX_FROM_INT(h - 16)));
        gfx_line(xa, ya, xb, yb, C_GRAD);
    }
    gfx_text(x0 + 4, y0 + 2, "NLL", C_MUTED);
    gfx_fx(x0 + 36, y0 + 2, g_lm.nll, C_GRAD);
}

static void knob_label(u8 id, char *buf) {
    const LMCfg *c = &g_lm.cfg;
    buf[0] = 0;
    switch (id) {
    case KN_DOT:
        buf[0] = 'D'; buf[1] = 'O'; buf[2] = 'T'; buf[3] = ' ';
        buf[4] = (char)('0' + (c->dot_at ? 1 : 0));
        buf[5] = 0;
        break;
    case KN_NORM:
        buf[0] = 'N'; buf[1] = 'O'; buf[2] = 'R'; buf[3] = 'M'; buf[4] = ' ';
        buf[5] = c->normalize ? 'Y' : 'N';
        buf[6] = 0;
        break;
    case KN_SMOOTH:
        buf[0] = '+'; buf[1] = c->smooth ? '1' : '0'; buf[2] = 0;
        break;
    case KN_SHIFT:
        buf[0] = 'Y'; buf[1] = '='; buf[2] = c->shift ? 'N' : 'X'; buf[3] = 0;
        break;
    case KN_LOSS:
        buf[0] = c->neg_log ? '-' : '+';
        buf[1] = 'L'; buf[2] = 'O'; buf[3] = 'G'; buf[4] = 0;
        break;
    case KN_SAMP:
        buf[0] = c->argmax ? 'M' : 'D';
        buf[1] = c->argmax ? 'A' : 'R';
        buf[2] = c->argmax ? 'X' : 'A';
        buf[3] = c->argmax ? 0 : 'W';
        buf[4] = 0;
        break;
    case KN_BLOCK:
        buf[0] = 'B'; buf[1] = 'L'; buf[2] = 'K'; buf[3] = ' ';
        buf[4] = (char)('0' + c->block);
        buf[5] = 0;
        break;
    case KN_INIT:
        buf[0] = 'I'; buf[1] = 'N'; buf[2] = 'I'; buf[3] = 'T'; buf[4] = 0;
        break;
    default:
        buf[0] = 'L'; buf[1] = 'R'; buf[2] = 0;
        break;
    }
}

static const char *knob_hint(u8 id) {
    switch (id) {
    case KN_DOT: return "A SWAPS . WITH A";
    case KN_NORM: return "A DIVIDES BY THE ROW";
    case KN_SMOOTH: return "A ADDS ONE COUNT";
    case KN_SHIFT: return "A PREDICTS THE NEXT";
    case KN_LOSS: return "A FLIPS THE LOSS SIGN";
    case KN_SAMP: return "A SAMPLES THE ROW";
    case KN_BLOCK: return "A WIDENS CONTEXT";
    case KN_INIT: return "A SCALES THE START";
    default: return "A CHANGES STEP SIZE";
    }
}

static void draw_inspector(void) {
    char buf[12];
    u8 id;
    gfx_rect(0, 114, SCREEN_W, 24, C_NAVY);
    gfx_hline(0, 114, SCREEN_W, C_GOLD_DIM);
    if (g_knob < 0 || g_knob >= k_nknob[g_level]) {
        g_knob = 0;
    }
    id = k_knobs[g_level][g_knob];
    knob_label(id, buf);
    gfx_text(4, 118, buf, C_GOLD);
    if (id == KN_INIT || id == KN_LR) {
        gfx_fx(48, 118, id == KN_LR ? g_lm.cfg.lr : g_lm.cfg.init_scale, C_INK);
    }
    if (k_nknob[g_level] > 1) {
        char nbuf[4];
        nbuf[0] = (char)('1' + g_knob);
        nbuf[1] = '/';
        nbuf[2] = (char)('0' + k_nknob[g_level]);
        nbuf[3] = 0;
        gfx_text(200, 118, nbuf, C_MUTED);
    }
    gfx_text(4, 128, knob_hint(id), C_MUTED);
}

static const char *coach(void) {
    if (!lesson_ok()) {
        return k_why[g_level];
    }
    if (g_lm.nll < k_goal[g_level]) {
        return "HOLDING. STAY ON IT";
    }
    return "FIXED. RUN IT IN";
}

static void draw_epoch(void) {
    char ep[8];
    int n = g_lm.epoch;
    int t = 0;
    int p = 0;
    char tmp[8];
    if (n == 0) {
        ep[p++] = '0';
    }
    while (n && t < 6) {
        tmp[t++] = (char)('0' + n % 10);
        n /= 10;
    }
    while (t) {
        ep[p++] = tmp[--t];
    }
    ep[p] = 0;
    gfx_text(196, 140, "E", C_MUTED);
    gfx_text(208, 140, ep, C_INK);
}

static void draw_play(void) {
    gfx_rect(0, 18, 160, 96, C_BG);
    if (g_view == VIEW_BARS) {
        draw_bars();
    } else if (g_view == VIEW_LOSS) {
        draw_loss();
    } else {
        draw_heat();
    }
    draw_names();
    draw_inspector();
    gfx_text(4, 140, coach(), C_GOLD);
    draw_epoch();
    gfx_text(4, 150, "A PATCH  B RESET  ST RUN", C_MUTED);
}

static void draw_title(void) {
    gfx_center(28, "SABOTAGED", C_GOLD);
    gfx_center(44, "MAKEMORE", C_TITLE);
    gfx_center(64, "PATCH. RUN. LISTEN.", C_INK);
    gfx_center(84, "NAMES FROM A BROKEN MODEL", C_MUTED);
    gfx_center(112, "PRESS START", (g_frame & 32) ? C_WHITE : C_MUTED);
}

static void draw_select(void) {
    int i;
    gfx_text(8, 4, "CASES", C_TITLE);
    for (i = 0; i < NLEVEL; i++) {
        int y = 20 + i * 14;
        if (i == g_sel) {
            gfx_rect(6, y - 2, 200, 12, C_PANEL);
        }
        gfx_text(12, y, k_name[i], i == g_sel ? C_GOLD : C_INK);
        if (g_cleared & (1u << i)) {
            gfx_text(168, y, g_rank[i] == 3 ? "S" : g_rank[i] == 2 ? "A" : "B", C_GOOD);
        }
    }
    gfx_text(8, 146, k_why[g_sel], C_MUTED);
}

static void draw_brief(void) {
    gfx_center(28, k_name[g_level], C_TITLE);
    gfx_center(48, "SYMPTOM", C_MUTED);
    gfx_center(64, k_why[g_level], C_GOLD);
    gfx_center(88, "RUN SPEAKS THE MODEL", C_INK);
    gfx_center(104, "PATCH IT. THEN THE NLL FALLS", C_INK);
    gfx_center(128, "A ENTER", (g_frame & 16) ? C_WHITE : C_GOLD);
}

static void draw_rank(void) {
    const char *r = g_last_rank == 3 ? "S" : g_last_rank == 2 ? "A" : "B";
    char buf[8];
    int n = g_last_patches;
    int e = g_last_epochs;
    int t = 0;
    int p = 0;
    char tmp[8];
    gfx_center(24, "CASE CLOSED", C_GOOD);
    gfx_center(48, r, C_GOLD);
    gfx_center(72, k_name[g_level], C_TITLE);
    gfx_text(48, 96, "PATCH", C_MUTED);
    buf[0] = (char)('0' + (n % 10));
    buf[1] = 0;
    gfx_text(104, 96, buf, C_INK);
    gfx_text(136, 96, "EP", C_MUTED);
    if (e == 0) {
        tmp[t++] = '0';
    }
    while (e && p < 6) {
        buf[p++] = (char)('0' + e % 10);
        e /= 10;
    }
    while (p) {
        tmp[t++] = buf[--p];
    }
    tmp[t] = 0;
    gfx_text(160, 96, tmp, C_INK);
    gfx_center(128, "A NEXT CASE", (g_frame & 16) ? C_WHITE : C_GOLD);
}

void game_init(void) {
    int i;
    gfx_init_pal();
    g_screen = SC_TITLE;
    g_level = 0;
    g_sel = 0;
    g_frame = 0;
    g_cleared = 0;
    for (i = 0; i < NLEVEL; i++) {
        g_rank[i] = 0;
    }
}

void game_update(u16 keys, u16 prev) {
    g_frame++;
    if (g_screen == SC_TITLE) {
        if (hit(keys, prev, KEY_START) || hit(keys, prev, KEY_A)) {
            g_screen = SC_SELECT;
            plat_sfx(SFX_OK);
        }
        return;
    }
    if (g_screen == SC_SELECT) {
        if (hit(keys, prev, KEY_UP) && g_sel > 0) {
            g_sel--;
            plat_sfx(SFX_BLIP);
        }
        if (hit(keys, prev, KEY_DOWN) && g_sel < NLEVEL - 1) {
            g_sel++;
            plat_sfx(SFX_BLIP);
        }
        if (hit(keys, prev, KEY_A) || hit(keys, prev, KEY_START)) {
            load_level(g_sel);
            g_screen = SC_BRIEF;
            plat_sfx(SFX_OK);
        }
        if (hit(keys, prev, KEY_B)) {
            g_screen = SC_TITLE;
        }
        return;
    }
    if (g_screen == SC_BRIEF) {
        if (hit(keys, prev, KEY_A) || hit(keys, prev, KEY_START)) {
            g_screen = SC_PLAY;
        }
        if (hit(keys, prev, KEY_B)) {
            g_screen = SC_SELECT;
        }
        return;
    }
    if (g_screen == SC_RANK) {
        if (hit(keys, prev, KEY_A) || hit(keys, prev, KEY_START)) {
            g_sel = g_level;
            g_screen = SC_SELECT;
        }
        return;
    }
    if (hit(keys, prev, KEY_UP) && g_knob > 0) {
        g_knob--;
        plat_sfx(SFX_BLIP);
    }
    if (hit(keys, prev, KEY_DOWN) && g_knob + 1 < k_nknob[g_level]) {
        g_knob++;
        plat_sfx(SFX_BLIP);
    }
    if (hit(keys, prev, KEY_LEFT)) {
        g_row = (g_row + VOCAB - 1) % VOCAB;
    }
    if (hit(keys, prev, KEY_RIGHT)) {
        g_row = (g_row + 1) % VOCAB;
    }
    if (hit(keys, prev, KEY_A)) {
        cycle_knob();
    }
    if (hit(keys, prev, KEY_B)) {
        restore_snap();
        plat_sfx(SFX_BLIP);
    }
    if (hit(keys, prev, KEY_START)) {
        g_run = !g_run;
        plat_sfx(g_run ? SFX_FLOW : SFX_BLIP);
    }
    if (hit(keys, prev, KEY_SELECT)) {
        if (!g_fast && g_view == VIEW_HEAT) {
            g_fast = 1;
        } else if (g_fast && g_view == VIEW_HEAT) {
            g_fast = 0;
            g_view = VIEW_BARS;
        } else if (!g_fast && g_view == VIEW_BARS) {
            g_fast = 1;
        } else if (g_fast && g_view == VIEW_BARS) {
            g_fast = 0;
            g_view = VIEW_LOSS;
        } else if (!g_fast && g_view == VIEW_LOSS) {
            g_fast = 1;
        } else {
            g_fast = 0;
            g_view = VIEW_HEAT;
        }
        plat_sfx(SFX_BLIP);
    }
    if (hit(keys, prev, KEY_L) || hit(keys, prev, KEY_R)) {
        lm_sample(&g_lm, LM_SAMPLES);
        plat_sfx(SFX_STEP);
    }
    if (g_run && (g_frame % (g_fast ? 2 : 8)) == 0) {
        int chunk = g_lm.cfg.mode == MODE_COUNT ? 1 : (g_fast ? 48 : 16);
        if (lm_train_steps(&g_lm, chunk)) {
            after_epoch();
        }
    }
}

void game_draw(void) {
    gfx_sky();
    switch (g_screen) {
    case SC_TITLE:
        draw_title();
        break;
    case SC_SELECT:
        draw_select();
        break;
    case SC_BRIEF:
        draw_brief();
        break;
    case SC_PLAY:
        draw_hud();
        draw_play();
        break;
    case SC_RANK:
        draw_rank();
        break;
    default:
        break;
    }
}

#ifdef HOST
static void host_fix(void) {
    switch (g_level) {
    case 0:
        g_lm.cfg.dot_at = 0;
        break;
    case 1:
        g_lm.cfg.normalize = 1;
        break;
    case 2:
        g_lm.cfg.smooth = 1;
        break;
    case 3:
        g_lm.cfg.shift = 1;
        g_lm.cfg.argmax = 0;
        break;
    case 4:
        g_lm.cfg.neg_log = 1;
        break;
    case 5:
        g_lm.cfg.block = 3;
        break;
    case 6:
        g_lm.cfg.init_i = 2;
        break;
    default:
        g_lm.cfg.block = 3;
        g_lm.cfg.neg_log = 1;
        g_lm.cfg.argmax = 0;
        g_lm.cfg.lr_i = 2;
        g_lm.cfg.lr = g_lrs[2];
        break;
    }
    g_streak = 0;
    g_model_gen++;
    lm_reset_run(&g_lm);
}

int game_host_test(void) {
    int level;
    int fails = 0;
    fx ln27 = -lm_ln(FX_ONE / 27);
    if (lm_ln(FX_ONE) != 0) {
        printf("ln(1) %d\n", (int)lm_ln(FX_ONE));
        fails++;
    }
    if (ln27 < FX_FROM_INT(3) || ln27 > FX_FROM_INT(3) + FX_ONE / 2) {
        printf("ln(27) %d\n", (int)ln27);
        fails++;
    }
    if (fx_abs(lm_exp(0) - FX_ONE) > FX_ONE / 50) {
        printf("exp0 %d\n", (int)lm_exp(0));
        fails++;
    }
    for (level = 0; level < NLEVEL; level++) {
        int e;
        load_level(level);
        g_screen = SC_PLAY;
        for (e = 0; e < k_par_e[level]; e++) {
            lm_epoch(&g_lm);
            after_epoch();
        }
        if (g_screen == SC_RANK || (lesson_ok() && g_lm.nll < k_goal[level])) {
            printf("L%d unfixed solved nll=%d lesson=%d\n", level, (int)g_lm.nll, lesson_ok());
            fails++;
        }
        load_level(level);
        g_screen = SC_PLAY;
        host_fix();
        for (e = 0; e < k_par_e[level]; e++) {
            if (g_screen == SC_RANK) {
                break;
            }
            lm_epoch(&g_lm);
            after_epoch();
        }
        if (g_screen != SC_RANK) {
            printf("L%d fix missed nll=%d ep=%d lesson=%d\n", level, (int)g_lm.nll, g_lm.epoch, lesson_ok());
            fails++;
        } else if (g_last_rank < 2) {
            printf("L%d rank B patches=%d ep=%d\n", level, g_last_patches, g_last_epochs);
            fails++;
        }
    }
    return fails;
}

void game_boot_level(int id) {
    load_level(id);
    g_screen = SC_PLAY;
}

int game_screen(void) { return g_screen; }

void game_host_fix(void) { host_fix(); }

void game_host_epochs(int n) {
    int i;
    g_screen = SC_PLAY;
    for (i = 0; i < n && g_screen == SC_PLAY; i++) {
        lm_epoch(&g_lm);
        after_epoch();
    }
}
#endif
