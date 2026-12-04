#include "game.h"
#include "gfx.h"
#include "platform.h"
#include "net.h"
#include "fx.h"
#ifdef HOST
#include <stdio.h>
#endif

#define NLEVEL 8

enum { SC_TITLE = 0, SC_SELECT, SC_BRIEF, SC_PLAY, SC_RANK };
enum { KN_OUT = 0, KN_INIT, KN_LR, KN_BN, KN_BIAS, KN_MOM, KN_GAIN };

#if !defined(HOST) && !defined(WASM)
static ActNet g_net __attribute__((section(".ewram")));
#else
static ActNet g_net;
#endif

static ActCfg g_snap;
static int g_screen;
static int g_level;
static int g_sel;
static int g_frame;
static int g_run;
static int g_fast;
static int g_eval;
static int g_lens;
static int g_knob;
static int g_streak;
static u16 g_cleared;
static u8 g_rank[NLEVEL];
static int g_last_rank;
static int g_last_patches;
static int g_last_epochs;

static const char *k_name[NLEVEL] = {
    "HOCKEY", "EDGES", "GRAVE", "RESCUE",
    "BIAS", "AMNESIA", "RATIOS", "MELT"
};

static const char *k_why[NLEVEL] = {
    "LOGITS ARE TOO LOUD",
    "TANH PINNED AT +-1",
    "RELU UNITS ARE DEAD",
    "NO NORM, LAYERS SAT",
    "BIAS GRAD IS ZERO",
    "EVAL LOST THE BATCH",
    "UPDATE RATIOS SPLIT",
    "FOUR FAULTS TO PATCH"
};

static const char *k_hint[NLEVEL][4] = {
    { "A SCALES THE OUTPUT" },
    { "A SETS KAIMING INIT" },
    { "A STEPS THE RATE", "A SETS KAIMING INIT" },
    { "A TURNS BATCHNORM ON" },
    { "A DROPS DEAD BIAS" },
    { "A SETS BN MOMENTUM" },
    { "A SETS THE GAIN", "A STEPS THE RATE" },
    { "A SCALES THE OUTPUT", "A SETS KAIMING INIT", "A SETS BN MOMENTUM", "A DROPS DEAD BIAS" }
};

static const u8 k_knobs[NLEVEL][4] = {
    { KN_OUT },
    { KN_INIT },
    { KN_LR, KN_INIT },
    { KN_BN },
    { KN_BIAS },
    { KN_MOM },
    { KN_GAIN, KN_LR },
    { KN_OUT, KN_INIT, KN_MOM, KN_BIAS }
};
static const u8 k_nknob[NLEVEL] = { 1, 1, 2, 1, 1, 1, 2, 4 };
static const u8 k_par_p[NLEVEL] = { 1, 1, 1, 1, 1, 1, 3, 4 };
static const int k_par_e[NLEVEL] = { 20, 24, 16, 20, 28, 36, 6, 32 };

static const fx k_lr_tab[5] = {
    FX_ONE + FX_HALF, FX_ONE / 2, FX_ONE / 10, FX_ONE / 50, FX_ONE / 100
};
static const fx k_gain_tab[4] = {
    FX_HALF, FX_ONE, (FX_ONE * 5) / 3, FX_FROM_INT(3)
};
static const fx k_mom_tab[3] = { 0, FX_ONE / 20, FX_ONE };

static int hit(u16 k, u16 p, u16 m) { return (k & m) && !(p & m); }

static void take_snap(void) { g_snap = g_net.cfg; }

static int count_patches(void) {
    int n = 0;
    if (g_net.cfg.init_h != g_snap.init_h) n++;
    if (g_net.cfg.init_out != g_snap.init_out) n++;
    if (g_net.cfg.use_bias != g_snap.use_bias) n++;
    if (g_net.cfg.bn != g_snap.bn) n++;
    if (g_net.cfg.mom_i != g_snap.mom_i) n++;
    if (g_net.cfg.gain_i != g_snap.gain_i) n++;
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

static int ratios_ok(void) {
    int i;
    for (i = 0; i <= g_net.cfg.n_hid && i < ACT_L; i++) {
        int r = g_net.ratio10[i];
        if (r < -40 || r > -20) {
            return 0;
        }
    }
    return 1;
}

static int lesson_ok(void) {
    switch (g_level) {
    case 0:
        return g_net.cfg.init_out == INIT_SMALL && g_net.esat[g_net.cfg.n_hid] < 25;
    case 1:
        return g_net.cfg.init_h == INIT_KAIMING && g_net.esat[1] < 30 && g_net.esat[2] < 30;
    case 2:
        return g_net.esat[1] < 40 && g_net.esat[2] < 40 && g_net.cfg.lr_i >= 3;
    case 3:
        return g_net.cfg.bn && g_net.esat[0] < 25 && g_net.esat[1] < 25 && g_net.esat[2] < 25;
    case 4:
        return !g_net.cfg.use_bias;
    case 5:
        return g_net.cfg.mom_i == 1 && g_net.esat[2] < 30;
    case 6:
        return ratios_ok();
    default:
        return g_net.cfg.init_out == INIT_SMALL && g_net.cfg.init_h == INIT_KAIMING &&
               g_net.cfg.mom_i == 1 && !g_net.cfg.use_bias;
    }
}

static int metric_ok(void) {
    switch (g_level) {
    case 0: return g_net.trn < FX_FROM_INT(2) + FX_HALF;
    case 1: return g_net.trn < FX_FROM_INT(2) + FX_ONE / 3;
    case 2: return g_net.trn < FX_FROM_INT(2) + FX_ONE / 5;
    case 3: return g_net.trn < FX_FROM_INT(2) + FX_HALF;
    case 4: return g_net.trn < FX_FROM_INT(2) + FX_HALF;
    case 5: return g_net.evl < FX_FROM_INT(2) + FX_ONE / 20;
    case 6: return 1;
    default: return g_net.evl < FX_FROM_INT(2) + FX_ONE / 3;
    }
}

static void load_level(int level) {
    ActCfg c;
    g_level = level;
    if (g_level < 0) g_level = 0;
    if (g_level >= NLEVEL) g_level = NLEVEL - 1;
    act_default(&c);
    c.n_hid = ACT_H;
    c.act = ACT_TANH;
    c.init_h = INIT_KAIMING;
    c.init_out = INIT_SMALL;
    c.use_bias = 1;
    c.bn = 0;
    c.mom_i = 1;
    c.gain_i = 1;
    c.lr_i = 2;
    switch (g_level) {
    case 0:
        c.init_out = INIT_UNIT;
        break;
    case 1:
        c.init_h = INIT_UNIT;
        break;
    case 2:
        c.act = ACT_RELU;
        c.init_h = INIT_UNIT;
        c.lr_i = 0;
        break;
    case 3:
        c.gain_i = 3;
        c.bn = 0;
        break;
    case 4:
        c.bn = 1;
        c.use_bias = 1;
        c.mom_i = 1;
        break;
    case 5:
        c.bn = 1;
        c.mom_i = 0;
        c.gain_i = 3;
        c.init_h = INIT_UNIT;
        break;
    case 6:
        c.init_h = INIT_UNIT;
        c.gain_i = 3;
        c.lr_i = 2;
        c.init_out = INIT_SMALL;
        break;
    default:
        c.bn = 1;
        c.mom_i = 0;
        c.use_bias = 1;
        c.init_h = INIT_UNIT;
        c.init_out = INIT_UNIT;
        c.gain_i = 1;
        c.lr_i = 2;
        break;
    }
    g_net.cfg = c;
    act_reset(&g_net);
    take_snap();
    g_knob = 0;
    g_streak = 0;
    g_run = 0;
    g_fast = 0;
    g_eval = 0;
    g_lens = 0;
    g_screen = SC_BRIEF;
}

static void cycle_knob(void) {
    ActCfg *c = &g_net.cfg;
    int id = k_knobs[g_level][g_knob];
    if (id == KN_OUT) {
        c->init_out = c->init_out == INIT_SMALL ? INIT_UNIT : INIT_SMALL;
    } else if (id == KN_INIT) {
        c->init_h = c->init_h == INIT_KAIMING ? INIT_UNIT : INIT_KAIMING;
    } else if (id == KN_LR) {
        c->lr_i = (u8)((c->lr_i + 1) % 5);
    } else if (id == KN_BN) {
        c->bn = (u8)(c->bn ? 0 : 1);
    } else if (id == KN_BIAS) {
        c->use_bias = (u8)(c->use_bias ? 0 : 1);
    } else if (id == KN_MOM) {
        c->mom_i = (u8)((c->mom_i + 1) % 3);
    } else if (id == KN_GAIN) {
        c->gain_i = (u8)((c->gain_i + 1) % 4);
    }
    g_streak = 0;
    act_reset(&g_net);
    plat_sfx(SFX_OK);
}

static void restore_snap(void) {
    g_net.cfg = g_snap;
    g_streak = 0;
    g_run = 0;
    act_reset(&g_net);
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

static void knob_text(char *buf) {
    int id = k_knobs[g_level][g_knob];
    if (id == KN_OUT) {
        buf[0] = 0;
        gfx_text(4, 122, g_net.cfg.init_out == INIT_SMALL ? "OUT 0.1" : "OUT 4.0", C_GOLD);
        return;
    }
    if (id == KN_INIT) {
        gfx_text(4, 122, g_net.cfg.init_h == INIT_KAIMING ? "INIT KAIM" : "INIT UNIT", C_GOLD);
        return;
    }
    if (id == KN_LR) {
        gfx_text(4, 122, "LR", C_GOLD);
        gfx_fx(28, 122, k_lr_tab[g_net.cfg.lr_i], C_GOLD);
        return;
    }
    if (id == KN_BN) {
        gfx_text(4, 122, g_net.cfg.bn ? "BN ON" : "BN OFF", C_GOLD);
        return;
    }
    if (id == KN_BIAS) {
        gfx_text(4, 122, g_net.cfg.use_bias ? "BIAS ON" : "BIAS OFF", C_GOLD);
        return;
    }
    if (id == KN_MOM) {
        gfx_text(4, 122, "MOM", C_GOLD);
        gfx_fx(36, 122, k_mom_tab[g_net.cfg.mom_i], C_GOLD);
        return;
    }
    gfx_text(4, 122, "GAIN", C_GOLD);
    gfx_fx(44, 122, k_gain_tab[g_net.cfg.gain_i], C_GOLD);
    (void)buf;
}

static void draw_hud(void) {
    const char *lens = g_lens == 0 ? "H" : (g_lens == 1 ? "DH" : "UP");
    char spd[8];
    u8 okc = (lesson_ok() && metric_ok()) ? C_GOOD : C_GRAD;
    gfx_text(2, 2, k_name[g_level], C_GOLD);
    gfx_fx(64, 2, g_net.trn, okc);
    gfx_fx(120, 2, g_net.evl, g_eval ? C_GOLD : C_DATA);
    spd[0] = lens[0];
    spd[1] = lens[1] ? lens[1] : ' ';
    spd[2] = ' ';
    spd[3] = g_fast ? '4' : '1';
    spd[4] = 'X';
    spd[5] = 0;
    if (!lens[1]) {
        spd[1] = ' ';
        spd[2] = g_fast ? '4' : '1';
        spd[3] = 'X';
        spd[4] = 0;
    }
    gfx_text(188, 2, spd, g_eval ? C_GOLD : C_MUTED);
    gfx_hline(0, 12, 240, C_GOLD_DIM);
}

static void draw_bars(int x, int y, const u8 *bins, u8 col) {
    int i;
    for (i = 0; i < ACT_HIST; i++) {
        int h = bins[i];
        if (h < 1 && bins[i]) {
            h = 1;
        }
        if (h > 16) {
            h = 16;
        }
        if (h > 0) {
            gfx_rect(x + i * 3, y - h * 2, 2, h * 2, col);
        }
    }
}

static void draw_gauge(int x, int y, int ratio10) {
    int w = 48;
    int gx;
    int tx;
    gfx_hline(x, y, w, C_MUTED);
    gx = x + ((-30 + 50) * w) / 55;
    gfx_vline(gx, y - 10, 14, C_GOLD_DIM);
    tx = x + ((ratio10 + 50) * w) / 55;
    if (tx < x) tx = x;
    if (tx > x + w - 1) tx = x + w - 1;
    gfx_rect(tx - 1, y - 8, 3, 8, (ratio10 >= -40 && ratio10 <= -20) ? C_GOOD : C_BAD);
}

static void draw_cards(void) {
    int i;
    static const char *title[4] = { "L1", "L2", "L3", "OUT" };
    for (i = 0; i < 4; i++) {
        int x = 4 + i * 58;
        int on = (i < g_net.cfg.n_hid) || i == g_net.cfg.n_hid;
        const u8 *bins;
        u8 pct;
        u8 col;
        char num[4];
        gfx_frame(x, 16, 56, 60, C_PANEL);
        gfx_text(x + 2, 18, title[i], C_INK);
        if (!on) {
            continue;
        }
        if (g_lens == 2) {
            draw_gauge(x + 4, 62, g_net.ratio10[i]);
            gfx_text(x + 4, 66, "-3", C_GOLD_DIM);
        } else {
            bins = g_lens == 1 ? g_net.ghist[i] : (g_eval ? g_net.ehist[i] : g_net.hist[i]);
            col = g_lens == 1 ? C_GRAD : C_DATA;
            draw_bars(x + 4, 64, bins, col);
        }
        pct = g_eval ? g_net.esat[i] : g_net.sat[i];
        if (pct >= 100) {
            gfx_text(x + 26, 18, "100", C_BAD);
        } else if (pct >= 10) {
            num[0] = (char)('0' + pct / 10);
            num[1] = (char)('0' + pct % 10);
            num[2] = 0;
            gfx_text(x + 32, 18, num, pct >= 40 ? C_BAD : C_GOOD);
        } else {
            num[0] = (char)('0' + pct);
            num[1] = 0;
            gfx_text(x + 40, 18, num, C_GOOD);
        }
    }
}

static void draw_plot(void) {
    int n = g_net.curve_n;
    int i;
    int x0 = 4;
    int y0 = 80;
    int h = 26;
    gfx_frame(x0, y0, 148, 30, C_PANEL);
    gfx_hline(x0 + 2, y0 + 4 + (h * 33) / 80, 144, C_GOLD_DIM);
    if (n < 2) {
        return;
    }
    for (i = 1; i < n; i++) {
        int x1 = x0 + 4 + ((i - 1) * 136) / (ACT_CURVE - 1);
        int x2 = x0 + 4 + (i * 136) / (ACT_CURVE - 1);
        int t1 = g_net.curve_t[i - 1];
        int t2 = g_net.curve_t[i];
        int e1 = g_net.curve_e[i - 1];
        int e2 = g_net.curve_e[i];
        int y1;
        int y2;
        if (t1 > FX_FROM_INT(8)) t1 = FX_FROM_INT(8);
        if (t2 > FX_FROM_INT(8)) t2 = FX_FROM_INT(8);
        if (e1 > FX_FROM_INT(8)) e1 = FX_FROM_INT(8);
        if (e2 > FX_FROM_INT(8)) e2 = FX_FROM_INT(8);
        y1 = y0 + 2 + h - (int)(((s64)t1 * h) / FX_FROM_INT(8));
        y2 = y0 + 2 + h - (int)(((s64)t2 * h) / FX_FROM_INT(8));
        gfx_line(x1, y1, x2, y2, C_DATA);
        y1 = y0 + 2 + h - (int)(((s64)e1 * h) / FX_FROM_INT(8));
        y2 = y0 + 2 + h - (int)(((s64)e2 * h) / FX_FROM_INT(8));
        gfx_line(x1, y1, x2, y2, C_GOLD);
    }
}

static void draw_names(void) {
    int i;
    gfx_text(156, 78, g_eval ? "EVAL" : "SAYS", C_MUTED);
    for (i = 0; i < ACT_NAMES; i++) {
        u8 col = g_net.say_stop[i] ? C_INK : C_BAD;
        const char *s = g_net.say[i][0] ? g_net.say[i] : ".";
        gfx_text(156, 86 + i * 8, s, col);
    }
}

static const char *coach(void) {
    if (lesson_ok() && metric_ok()) {
        return "HOLDING. STAY ON IT";
    }
    if (lesson_ok()) {
        return "FIXED. RUN IT IN";
    }
    return k_why[g_level];
}

static void draw_play(void) {
    char scratch[4];
    draw_hud();
    draw_cards();
    draw_plot();
    draw_names();
    gfx_hline(0, 120, 240, C_GOLD_DIM);
    knob_text(scratch);
    if (k_nknob[g_level] > 1) {
        char idx[4];
        idx[0] = (char)('1' + g_knob);
        idx[1] = '/';
        idx[2] = (char)('0' + k_nknob[g_level]);
        idx[3] = 0;
        gfx_text(200, 122, idx, C_MUTED);
    }
    gfx_text(4, 130, k_hint[g_level][g_knob], C_MUTED);
    gfx_text(4, 140, coach(), C_GOLD);
    gfx_text(188, 140, "E", C_MUTED);
    {
        char ep[4];
        int e = g_net.epoch;
        if (e > 99) e = 99;
        if (e >= 10) {
            ep[0] = (char)('0' + e / 10);
            ep[1] = (char)('0' + e % 10);
            ep[2] = 0;
        } else {
            ep[0] = (char)('0' + e);
            ep[1] = 0;
        }
        gfx_text(200, 140, ep, C_INK);
    }
    if (g_level == 4 && g_net.cfg.use_bias && g_net.cfg.bn) {
        gfx_text(140, 122, "DB 0.00", g_net.dbias[0] < (FX_ONE / 50) ? C_BAD : C_INK);
    }
    gfx_text(4, 150, "A PATCH  B RESET  ST RUN", C_MUTED);
}

static void draw_title(void) {
    gfx_clear(C_NAVY);
    gfx_center(36, "SABOTAGED", C_GOLD);
    gfx_center(52, "BATCHNORM", C_TITLE);
    gfx_center(78, "PATCH. RUN. LOOK.", C_GOLD);
    gfx_center(96, "A DEEP NET, BROKEN OPEN", C_MUTED);
    gfx_center(124, "PRESS START", C_WHITE);
}

static void draw_select(void) {
    int i;
    gfx_clear(C_NAVY);
    gfx_text(8, 6, "CASES", C_GOLD);
    for (i = 0; i < NLEVEL; i++) {
        int y = 20 + i * 14;
        if (i == g_sel) {
            gfx_rect(6, y - 2, 160, 12, C_PANEL);
        }
        gfx_text(10, y, k_name[i], i == g_sel ? C_WHITE : C_GOLD);
        if (g_rank[i]) {
            gfx_text(120, y, g_rank[i] == 3 ? "S" : (g_rank[i] == 2 ? "A" : "B"), C_GOOD);
        }
    }
    gfx_text(8, 146, k_why[g_sel], C_MUTED);
}

static void draw_brief(void) {
    gfx_clear(C_NAVY);
    gfx_center(36, k_name[g_level], C_GOLD);
    gfx_center(58, k_why[g_level], C_INK);
    gfx_center(88, "PATCH IT. THEN RUN.", C_GOLD);
    gfx_center(120, "A START", C_WHITE);
}

static void draw_rank(void) {
    char line[16];
    const char *r = g_last_rank == 3 ? "S" : (g_last_rank == 2 ? "A" : "B");
    gfx_clear(C_NAVY);
    gfx_center(28, "CASE CLOSED", C_GOOD);
    gfx_center(52, r, C_WHITE);
    gfx_center(74, k_name[g_level], C_GOLD);
    line[0] = 'P';
    line[1] = ' ';
    line[2] = (char)('0' + g_last_patches);
    line[3] = 0;
    gfx_text(64, 100, "PATCH", C_MUTED);
    gfx_text(112, 100, line + 2, C_INK);
    gfx_text(136, 100, "EP", C_MUTED);
    {
        char ep[4];
        int e = g_last_epochs;
        if (e > 99) e = 99;
        if (e >= 10) {
            ep[0] = (char)('0' + e / 10);
            ep[1] = (char)('0' + e % 10);
            ep[2] = 0;
        } else {
            ep[0] = (char)('0' + e);
            ep[1] = 0;
        }
        gfx_text(160, 100, ep, C_INK);
    }
    gfx_center(128, "A NEXT CASE", C_GOLD);
    (void)line;
}

void game_init(void) {
    int i;
    gfx_init_pal();
    g_screen = SC_TITLE;
    g_sel = 0;
    g_frame = 0;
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
        if (hit(keys, prev, KEY_UP) && g_sel > 0) g_sel--;
        if (hit(keys, prev, KEY_DOWN) && g_sel + 1 < NLEVEL) g_sel++;
        if (hit(keys, prev, KEY_A) || hit(keys, prev, KEY_START)) {
            load_level(g_sel);
            plat_sfx(SFX_OK);
        }
        return;
    }
    if (g_screen == SC_BRIEF) {
        if (hit(keys, prev, KEY_A) || hit(keys, prev, KEY_START)) {
            g_screen = SC_PLAY;
            plat_sfx(SFX_OK);
        }
        if (hit(keys, prev, KEY_B)) {
            g_screen = SC_SELECT;
        }
        return;
    }
    if (g_screen == SC_RANK) {
        if (hit(keys, prev, KEY_A) || hit(keys, prev, KEY_START)) {
            g_screen = SC_SELECT;
            plat_sfx(SFX_OK);
        }
        return;
    }
    if (hit(keys, prev, KEY_START)) {
        g_run = !g_run;
        plat_sfx(g_run ? SFX_FLOW : SFX_BLIP);
    }
    if (hit(keys, prev, KEY_B)) {
        restore_snap();
        plat_sfx(SFX_BAD);
    }
    if (hit(keys, prev, KEY_A)) {
        cycle_knob();
    }
    if (hit(keys, prev, KEY_UP) && g_knob > 0) g_knob--;
    if (hit(keys, prev, KEY_DOWN) && g_knob + 1 < k_nknob[g_level]) g_knob++;
    if (hit(keys, prev, KEY_SELECT)) {
        int step = (g_fast ? 2 : 0) + (g_eval ? 1 : 0);
        step = (step + 1) % 4;
        g_fast = step >= 2;
        g_eval = step & 1;
        plat_sfx(SFX_BLIP);
    }
    if (hit(keys, prev, KEY_L) || hit(keys, prev, KEY_R)) {
        int dir = hit(keys, prev, KEY_R) ? 1 : -1;
        g_lens = (g_lens + dir + 3) % 3;
        plat_sfx(SFX_BLIP);
    }
    if (g_run) {
        int period = g_fast ? 2 : 8;
        if ((g_frame % period) == 0) {
            int batches = g_fast ? 5 : 1;
            if (act_train_steps(&g_net, batches)) {
                after_epoch();
            }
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
static int solved_now(void) {
    return lesson_ok() && metric_ok();
}

void game_boot_level(int level) {
    load_level(level);
    g_screen = SC_PLAY;
}

void game_host_fix(void) {
    ActCfg *c = &g_net.cfg;
    if (g_level == 0) c->init_out = INIT_SMALL;
    if (g_level == 1) c->init_h = INIT_KAIMING;
    if (g_level == 2) c->lr_i = 3;
    if (g_level == 3) c->bn = 1;
    if (g_level == 4) c->use_bias = 0;
    if (g_level == 5) c->mom_i = 1;
    if (g_level == 6) {
        c->init_h = INIT_KAIMING;
        c->gain_i = 1;
        c->lr_i = 3;
    }
    if (g_level == 7) {
        c->init_out = INIT_SMALL;
        c->init_h = INIT_KAIMING;
        c->mom_i = 1;
        c->use_bias = 0;
    }
    g_streak = 0;
    act_reset(&g_net);
    g_screen = SC_PLAY;
}

void game_host_epochs(int n) {
    int i;
    for (i = 0; i < n; i++) {
        if (g_screen != SC_PLAY) {
            return;
        }
        while (!act_train_steps(&g_net, 8)) {
        }
        after_epoch();
    }
}

int game_screen(void) { return g_screen; }

int game_host_test(void) {
    int fails = 0;
    int level;
    ActNet probe;
    if (act_ln(FX_ONE) != 0) {
        printf("ln1\n");
        fails++;
    }
    if (act_ln(FX_FROM_INT(27)) < FX_FROM_INT(3) || act_ln(FX_FROM_INT(27)) > FX_FROM_INT(3) + FX_HALF) {
        printf("ln27\n");
        fails++;
    }
    if (fx_abs(act_exp(0) - FX_ONE) > FX_ONE / 50) {
        printf("exp\n");
        fails++;
    }
    if (fx_abs(act_rsqrt(FX_ONE) - FX_ONE) > FX_ONE / 20) {
        printf("rsqrt\n");
        fails++;
    }
    act_default(&probe.cfg);
    if (!act_grad_ok(&probe)) {
        printf("grad\n");
        fails++;
    }
    for (level = 0; level < NLEVEL; level++) {
        int e;
        game_boot_level(level);
        for (e = 0; e < k_par_e[level]; e++) {
            while (!act_train_steps(&g_net, 8)) {
            }
            if (g_screen == SC_PLAY && solved_now()) {
                after_epoch();
            }
        }
        if (g_screen == SC_RANK || solved_now()) {
            printf("L%d unfixed solved trn %.2f evl %.2f\n", level, g_net.trn / 65536.0, g_net.evl / 65536.0);
            fails++;
        }
        game_host_fix();
        for (e = 0; e < k_par_e[level]; e++) {
            if (g_screen != SC_PLAY) {
                break;
            }
            while (!act_train_steps(&g_net, 8)) {
            }
            after_epoch();
        }
        if (g_screen != SC_RANK || g_last_rank < 2) {
            printf("L%d fix missed rank %d trn %.2f evl %.2f esat %d %d %d %d r %d %d %d %d\n",
                   level, g_screen == SC_RANK ? g_last_rank : 0,
                   g_net.trn / 65536.0, g_net.evl / 65536.0,
                   g_net.esat[0], g_net.esat[1], g_net.esat[2], g_net.esat[3],
                   g_net.ratio10[0], g_net.ratio10[1], g_net.ratio10[2], g_net.ratio10[3]);
            fails++;
        }
    }
    return fails;
}
#endif
