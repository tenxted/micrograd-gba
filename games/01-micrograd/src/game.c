#include "game.h"
#include "gfx.h"
#include "platform.h"
#include "value.h"
#include "fx.h"
#ifdef HOST
#include <stdio.h>
#endif

#define NLEVEL 8

enum { SC_TITLE = 0, SC_SELECT, SC_BRIEF, SC_PLAY, SC_RANK };

enum { FK_NODE = 0, FK_ZERO, FK_LR, FK_ORD };

enum { OV_BOTH = 0, OV_FWD, OV_BACK, OV_DIAG };

typedef struct {
    u8 op[MAX_NODES];
    u8 accum[MAX_NODES];
    u8 preset_i[MAX_NODES];
    u8 back[MAX_NODES];
    u8 zero;
    u8 lr_i;
} Snap;

typedef struct {
    u8 kind;
    u8 idx;
    int x, y;
} Foc;

typedef struct {
    u8 a, b;
    u8 t;
    u8 back;
} Pulse;

static const char *k_name[NLEVEL] = {
    "DEAD WIRE", "DIAMOND", "SAT WALL", "HANGOVER",
    "WOBBLE", "BAD ORDER", "NEURON", "MELTDOWN"
};

static const char *k_why[NLEVEL] = {
    "GATE OUTPUTS ZERO",
    "PATH DROPS A GRAD",
    "TANH IS PINNED FLAT",
    "GRAD IS NEVER CLEARED",
    "STEP SIZE IS WILD",
    "BACKWARD TOO SOON",
    "TWO FAULTS TO PATCH",
    "THREE FAULTS, XOR"
};

static const fx k_goal[NLEVEL] = {
    FX_ONE / 25, FX_ONE / 20, FX_ONE / 20, FX_ONE / 15,
    FX_ONE / 15, FX_ONE / 15, FX_ONE / 8, FX_ONE / 3
};

static const u8 k_par_p[NLEVEL] = { 1, 1, 1, 1, 1, 1, 2, 3 };
static const int k_par_e[NLEVEL] = { 6, 50, 40, 70, 70, 70, 160, 80 };

static Net g_net;
static Snap g_snap;
static int g_screen;
static int g_level;
static int g_sel;
static int g_frame;
static int g_run;
static int g_fast;
static int g_fit;
static int g_overlay;
static int g_tick;
static int g_streak;
static int g_watch[4];
static int g_order_edit;
static fx g_lrs[5];
static u8 g_nlr;
static u8 g_lr_i;
static u16 g_cleared;
static u8 g_rank[NLEVEL];
static int g_last_rank;
static int g_last_patches;
static int g_last_epochs;
static Foc g_foc[48];
static int g_nf;
static int g_cur;
static Pulse g_pulse[40];
static int g_npulse;
static u8 g_plot[24 * 28];
static int g_plot_w;
static int g_plot_h;
static int g_plot_age;

static int hit(u16 k, u16 p, u16 m) { return (k & m) && !(p & m); }

static const char *op_name(u8 op) {
    switch (op) {
    case OP_CONST: return "CON";
    case OP_PARAM: return "PAR";
    case OP_INPUT: return "IN";
    case OP_ADD: return "ADD";
    case OP_SUB: return "SUB";
    case OP_MUL: return "MUL";
    case OP_TANH: return "TNH";
    case OP_RELU: return "REL";
    case OP_MSE: return "MSE";
    default: return "?";
    }
}

static void sync_lr(void) {
    if (g_nlr == 0) {
        return;
    }
    if (g_lr_i >= g_nlr) {
        g_lr_i = (u8)(g_nlr - 1);
    }
    g_net.lr = g_lrs[g_lr_i];
}

static void take_snap(void) {
    int i;
    g_snap.zero = g_net.zero_grad;
    g_snap.lr_i = g_lr_i;
    for (i = 0; i < g_net.count; i++) {
        g_snap.op[i] = g_net.n[i].op;
        g_snap.accum[i] = g_net.n[i].accum;
        g_snap.preset_i[i] = g_net.n[i].preset_i;
        g_snap.back[i] = g_net.back[i];
    }
}

static void restart_run(void) {
    int i;
    sync_lr();
    for (i = 0; i < g_net.count; i++) {
        Node *n = &g_net.n[i];
        n->grad = 0;
        n->faults = 0;
        if (n->op == OP_PARAM) {
            n->data = n->preset[n->preset_i];
        }
    }
    g_net.hist_n = 0;
    g_net.epoch = 0;
    g_net.loss_now = 0;
    g_net.boom = 0;
    g_streak = 0;
    g_npulse = 0;
    g_plot_age = 99;
}

static void restore_snap(void) {
    int i;
    g_net.zero_grad = g_snap.zero;
    g_lr_i = g_snap.lr_i;
    for (i = 0; i < g_net.count; i++) {
        g_net.n[i].op = g_snap.op[i];
        g_net.n[i].accum = g_snap.accum[i];
        g_net.n[i].preset_i = g_snap.preset_i[i];
        if (g_net.n[i].op == OP_PARAM) {
            g_net.n[i].data = g_net.n[i].preset[g_net.n[i].preset_i];
        }
        g_net.back[i] = g_snap.back[i];
    }
    restart_run();
}

static int count_patches(void) {
    int i;
    int p = 0;
    int order_diff = 0;
    if (g_net.zero_grad != g_snap.zero) {
        p++;
    }
    if (g_lr_i != g_snap.lr_i) {
        p++;
    }
    for (i = 0; i < g_net.count; i++) {
        if (g_net.n[i].op != g_snap.op[i]) {
            p++;
        }
        if (g_net.n[i].accum != g_snap.accum[i]) {
            p++;
        }
        if (g_net.n[i].preset_i != g_snap.preset_i[i]) {
            p++;
        }
        if (g_net.back[i] != g_snap.back[i]) {
            order_diff = 1;
        }
    }
    return p + order_diff;
}

static int lesson_ok(void) {
    switch (g_level) {
    case 0:
        return g_net.n[g_watch[0]].op == OP_RELU;
    case 1:
        return g_net.n[g_watch[0]].accum == 1;
    case 2:
        return g_net.n[g_watch[0]].preset_i != 0;
    case 3:
        return g_net.zero_grad == 1;
    case 4:
        return g_lr_i != 0;
    case 5:
        return net_back_ok(&g_net);
    case 6:
        return g_net.n[g_watch[0]].op == OP_MUL && g_net.zero_grad == 1;
    case 7:
        return g_net.n[g_watch[0]].preset_i != 0 &&
               g_net.n[g_watch[1]].accum == 1 && g_lr_i != 0;
    default:
        return 0;
    }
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

static void set_lrs(const fx *v, int n, int which) {
    int i;
    g_nlr = (u8)n;
    for (i = 0; i < n; i++) {
        g_lrs[i] = v[i];
    }
    g_lr_i = (u8)which;
    sync_lr();
}

static void std_lrs(void) {
    fx v[4];
    v[0] = FX_ONE / 100;
    v[1] = FX_ONE / 20;
    v[2] = FX_ONE / 10;
    v[3] = FX_ONE / 4;
    set_lrs(v, 4, 2);
}

static void wild_lrs(void) {
    fx v[5];
    v[0] = FX_FROM_INT(2);
    v[1] = FX_ONE / 4;
    v[2] = FX_ONE / 10;
    v[3] = FX_ONE / 20;
    v[4] = FX_ONE / 100;
    set_lrs(v, 5, 0);
}

static int visible(const Node *n) { return n->x < 200; }

#define MAX_VE 48
static u8 g_ve_a[MAX_VE];
static u8 g_ve_b[MAX_VE];
static int g_nve;

static void add_ve(int a, int b) {
    int i;
    if (a < 0 || b < 0 || a == b || !visible(&g_net.n[a]) || !visible(&g_net.n[b])) {
        return;
    }
    for (i = 0; i < g_nve; i++) {
        if (g_ve_a[i] == a && g_ve_b[i] == b) {
            return;
        }
    }
    if (g_nve < MAX_VE) {
        g_ve_a[g_nve] = (u8)a;
        g_ve_b[g_nve] = (u8)b;
        g_nve++;
    }
}

/* Hidden gates stay off the 240px graph. A wire jumps to the next visible node. */
static void walk_ve(int dst, int id, int depth) {
    int k;
    if (id < 0 || depth > 16) {
        return;
    }
    if (visible(&g_net.n[id])) {
        add_ve(id, dst);
        return;
    }
    for (k = 0; k < g_net.n[id].nparent; k++) {
        walk_ve(dst, g_net.n[id].parent[k], depth + 1);
    }
}

static void build_vis_edges(void) {
    int i;
    int k;
    g_nve = 0;
    for (i = 0; i < g_net.count; i++) {
        if (!visible(&g_net.n[i])) {
            continue;
        }
        for (k = 0; k < g_net.n[i].nparent; k++) {
            walk_ve(i, g_net.n[i].parent[k], 0);
        }
    }
}

static void finish_level(void) { net_build_order(&g_net); }

static void load_level(int id) {
    int x, w, a, b, s, y, l, h, n, m;
    int x1, x2, w1, w2, bias, m1, m2, h1, h2, o;
    int a1, a2, b1, c1, c2, b2, v1, v2, b3;
    int m11, m12, s1, n1, m21, m22, s2, n2, p1, p2, so, no;
    fx pre[4];
    g_level = id;
    net_clear(&g_net);
    g_order_edit = 0;
    g_watch[0] = g_watch[1] = g_watch[2] = g_watch[3] = 0;
    std_lrs();
    switch (id) {
    case 0:
        x = net_add(&g_net, OP_INPUT, 0, 1, 8, 36, "X");
        a = net_add(&g_net, OP_CONST, 0, 1, 8, 64, "0");
        b = net_add(&g_net, OP_MUL, 0, 0, 52, 48, "G");
        y = net_add(&g_net, OP_CONST, 0, 1, 100, 64, "Y");
        l = net_add(&g_net, OP_MSE, 0, 1, 100, 32, "L");
        net_parents(&g_net, b, x, a);
        net_parents(&g_net, l, b, y);
        g_net.n[b].patch = PATCH_OP;
        g_watch[0] = b;
        net_mark_io(&g_net, x, NET_NONE, y, b, l);
        net_sample(&g_net, -FX_ONE, 0, 0);
        net_sample(&g_net, -FX_ONE / 2, 0, 0);
        net_sample(&g_net, FX_ONE / 2, 0, FX_ONE / 2);
        net_sample(&g_net, FX_ONE, 0, FX_ONE);
        net_sample(&g_net, FX_ONE + FX_ONE / 2, 0, FX_ONE + FX_ONE / 2);
        break;
    case 1:
        x = net_add(&g_net, OP_INPUT, 0, 1, 8, 28, "X");
        w = net_add(&g_net, OP_PARAM, 0, 0, 8, 58, "W");
        a = net_add(&g_net, OP_MUL, 0, 1, 50, 28, "A");
        b = net_add(&g_net, OP_MUL, 0, 1, 50, 58, "B");
        s = net_add(&g_net, OP_ADD, 0, 1, 96, 40, "S");
        y = net_add(&g_net, OP_CONST, 0, 1, 255, 0, "Y");
        l = net_add(&g_net, OP_MSE, 0, 1, 96, 70, "L");
        net_parents(&g_net, a, w, x);
        net_parents(&g_net, b, w, x);
        net_parents(&g_net, s, a, b);
        net_parents(&g_net, l, s, y);
        g_net.n[w].accum = 0;
        g_net.n[w].patch = PATCH_ACCUM;
        g_watch[0] = w;
        g_lr_i = 0;
        sync_lr();
        net_mark_io(&g_net, x, NET_NONE, y, s, l);
        net_sample(&g_net, FX_ONE, 0, FX_FROM_INT(2));
        net_sample(&g_net, -FX_ONE, 0, -FX_FROM_INT(2));
        net_sample(&g_net, FX_ONE / 2, 0, FX_ONE);
        net_sample(&g_net, -FX_ONE / 2, 0, -FX_ONE);
        net_sample(&g_net, FX_ONE + FX_ONE / 2, 0, FX_FROM_INT(3));
        break;
    case 2:
        x = net_add(&g_net, OP_INPUT, 0, 1, 8, 40, "X");
        w = net_add(&g_net, OP_PARAM, FX_FROM_INT(4), 0, 8, 68, "W");
        n = net_add(&g_net, OP_MUL, 0, 1, 52, 52, "N");
        h = net_add(&g_net, OP_TANH, 0, 1, 96, 36, "H");
        y = net_add(&g_net, OP_CONST, 0, 1, 255, 0, "Y");
        l = net_add(&g_net, OP_MSE, 0, 1, 96, 68, "L");
        net_parents(&g_net, n, w, x);
        net_parents(&g_net, h, n, -1);
        net_parents(&g_net, l, h, y);
        pre[0] = FX_FROM_INT(4);
        pre[1] = FX_ONE + FX_ONE / 5;
        pre[2] = (FX_ONE / 20) * 7;
        net_presets(&g_net, w, pre, 3, 0);
        g_watch[0] = w;
        net_mark_io(&g_net, x, NET_NONE, y, h, l);
        {
            static const int xs[] = { -3, -2, -1, 1, 2, 3 };
            int i;
            for (i = 0; i < 6; i++) {
                fx xv = (FX_ONE / 2) * xs[i];
                net_sample(&g_net, xv, 0, fx_tanh(fx_mul((FX_ONE / 20) * 7, xv)));
            }
        }
        break;
    case 3:
    case 4:
        x = net_add(&g_net, OP_INPUT, 0, 1, 12, 40, "X");
        w = net_add(&g_net, OP_PARAM, 0, 0, 12, 70, "W");
        m = net_add(&g_net, OP_MUL, 0, 1, 60, 52, "M");
        y = net_add(&g_net, OP_CONST, 0, 1, 255, 0, "Y");
        l = net_add(&g_net, OP_MSE, 0, 1, 104, 52, "L");
        net_parents(&g_net, m, w, x);
        net_parents(&g_net, l, m, y);
        g_watch[0] = w;
        net_mark_io(&g_net, x, NET_NONE, y, m, l);
        net_sample(&g_net, FX_ONE, 0, FX_ONE / 2);
        net_sample(&g_net, -FX_ONE, 0, -FX_ONE / 2);
        net_sample(&g_net, FX_ONE / 2, 0, FX_ONE / 4);
        net_sample(&g_net, -FX_ONE / 2, 0, -FX_ONE / 4);
        net_sample(&g_net, FX_ONE + FX_ONE / 2, 0, (FX_ONE / 4) * 3);
        net_sample(&g_net, -(FX_ONE + FX_ONE / 2), 0, -((FX_ONE / 4) * 3));
        if (id == 3) {
            g_net.zero_grad = 0;
        } else {
            wild_lrs();
        }
        break;
    case 5:
        x = net_add(&g_net, OP_INPUT, 0, 1, 8, 28, "X");
        w = net_add(&g_net, OP_PARAM, 0, 0, 8, 56, "W");
        m = net_add(&g_net, OP_MUL, 0, 1, 48, 40, "M");
        h = net_add(&g_net, OP_TANH, 0, 1, 92, 28, "H");
        y = net_add(&g_net, OP_CONST, 0, 1, 255, 0, "Y");
        l = net_add(&g_net, OP_MSE, 0, 1, 92, 56, "L");
        net_parents(&g_net, m, w, x);
        net_parents(&g_net, h, m, -1);
        net_parents(&g_net, l, h, y);
        g_watch[0] = m;
        g_watch[1] = h;
        g_order_edit = 1;
        net_mark_io(&g_net, x, NET_NONE, y, h, l);
        {
            static const int xs[] = { -2, -1, 1, 2 };
            int i;
            for (i = 0; i < 4; i++) {
                fx xv = (FX_ONE / 2) * xs[i];
                net_sample(&g_net, xv, 0, fx_tanh(fx_mul(FX_ONE / 2, xv)));
            }
        }
        break;
    case 6:
        x1 = net_add(&g_net, OP_INPUT, 0, 1, 4, 24, "X1");
        x2 = net_add(&g_net, OP_INPUT, 0, 1, 4, 46, "X2");
        w1 = net_add(&g_net, OP_PARAM, FX_ONE / 5, 0, 36, 24, "W1");
        w2 = net_add(&g_net, OP_PARAM, -FX_ONE / 4, 0, 36, 46, "W2");
        bias = net_add(&g_net, OP_PARAM, 0, 0, 4, 68, "B");
        m1 = net_add(&g_net, OP_SUB, 0, 0, 70, 24, "M1");
        m2 = net_add(&g_net, OP_MUL, 0, 1, 70, 46, "M2");
        s = net_add(&g_net, OP_ADD, 0, 1, 36, 68, "S");
        n = net_add(&g_net, OP_ADD, 0, 1, 70, 68, "N");
        h = net_add(&g_net, OP_TANH, 0, 1, 36, 90, "H");
        y = net_add(&g_net, OP_CONST, 0, 1, 255, 0, "Y");
        l = net_add(&g_net, OP_MSE, 0, 1, 70, 90, "L");
        net_parents(&g_net, m1, w1, x1);
        net_parents(&g_net, m2, w2, x2);
        net_parents(&g_net, s, m1, m2);
        net_parents(&g_net, n, s, bias);
        net_parents(&g_net, h, n, -1);
        net_parents(&g_net, l, h, y);
        g_net.n[m1].patch = PATCH_OP;
        g_watch[0] = m1;
        g_lr_i = 1;
        sync_lr();
        net_mark_io(&g_net, x1, x2, y, h, l);
        net_sample(&g_net, -FX_ONE, -FX_ONE, -FX_ONE);
        net_sample(&g_net, -FX_ONE - FX_ONE / 5, -FX_ONE / 2, -FX_ONE);
        net_sample(&g_net, -FX_ONE / 2, -FX_ONE, -FX_ONE);
        net_sample(&g_net, FX_ONE, FX_ONE - FX_ONE / 5, FX_ONE);
        net_sample(&g_net, FX_ONE - FX_ONE / 4, FX_ONE, FX_ONE);
        net_sample(&g_net, FX_ONE + FX_ONE / 10, FX_ONE / 3, FX_ONE);
        break;
    default:
        x1 = net_add(&g_net, OP_INPUT, 0, 1, 4, 26, "X1");
        x2 = net_add(&g_net, OP_INPUT, 0, 1, 4, 52, "X2");
        pre[0] = FX_FROM_INT(8);
        pre[1] = FX_FROM_INT(3);
        a1 = net_add(&g_net, OP_PARAM, pre[0], 0, 36, 26, "A1");
        a2 = net_add(&g_net, OP_PARAM, FX_FROM_INT(3), 0, 255, 0, "A2");
        b1 = net_add(&g_net, OP_PARAM, -FX_FROM_INT(2), 0, 255, 0, "B1");
        c1 = net_add(&g_net, OP_PARAM, -FX_FROM_INT(3), 0, 255, 0, "C1");
        c2 = net_add(&g_net, OP_PARAM, -FX_FROM_INT(3), 0, 255, 0, "C2");
        b2 = net_add(&g_net, OP_PARAM, -FX_FROM_INT(2), 0, 255, 0, "B2");
        v1 = net_add(&g_net, OP_PARAM, -FX_FROM_INT(3), 0, 255, 0, "V1");
        v2 = net_add(&g_net, OP_PARAM, -FX_FROM_INT(3), 0, 255, 0, "V2");
        b3 = net_add(&g_net, OP_PARAM, -FX_FROM_INT(3), 0, 255, 0, "B3");
        m11 = net_add(&g_net, OP_MUL, 0, 1, 255, 0, "");
        m12 = net_add(&g_net, OP_MUL, 0, 1, 255, 0, "");
        s1 = net_add(&g_net, OP_ADD, 0, 1, 255, 0, "");
        n1 = net_add(&g_net, OP_ADD, 0, 1, 255, 0, "");
        h1 = net_add(&g_net, OP_TANH, 0, 1, 78, 26, "H1");
        m21 = net_add(&g_net, OP_MUL, 0, 1, 255, 0, "");
        m22 = net_add(&g_net, OP_MUL, 0, 1, 255, 0, "");
        s2 = net_add(&g_net, OP_ADD, 0, 1, 255, 0, "");
        n2 = net_add(&g_net, OP_ADD, 0, 1, 255, 0, "");
        h2 = net_add(&g_net, OP_TANH, 0, 1, 78, 52, "H2");
        p1 = net_add(&g_net, OP_MUL, 0, 1, 255, 0, "");
        p2 = net_add(&g_net, OP_MUL, 0, 1, 255, 0, "");
        so = net_add(&g_net, OP_ADD, 0, 1, 255, 0, "");
        no = net_add(&g_net, OP_ADD, 0, 1, 255, 0, "");
        o = net_add(&g_net, OP_TANH, 0, 1, 112, 38, "O");
        y = net_add(&g_net, OP_CONST, 0, 1, 255, 0, "Y");
        l = net_add(&g_net, OP_MSE, 0, 1, 112, 64, "L");
        net_parents(&g_net, m11, a1, x1);
        net_parents(&g_net, m12, a2, x2);
        net_parents(&g_net, s1, m11, m12);
        net_parents(&g_net, n1, s1, b1);
        net_parents(&g_net, h1, n1, -1);
        net_parents(&g_net, m21, c1, x1);
        net_parents(&g_net, m22, c2, x2);
        net_parents(&g_net, s2, m21, m22);
        net_parents(&g_net, n2, s2, b2);
        net_parents(&g_net, h2, n2, -1);
        net_parents(&g_net, p1, v1, h1);
        net_parents(&g_net, p2, v2, h2);
        net_parents(&g_net, so, p1, p2);
        net_parents(&g_net, no, so, b3);
        net_parents(&g_net, o, no, -1);
        net_parents(&g_net, l, o, y);
        net_presets(&g_net, a1, pre, 2, 0);
        g_net.n[x1].accum = 0;
        g_net.n[x1].patch = PATCH_ACCUM;
        g_watch[0] = a1;
        g_watch[1] = x1;
        wild_lrs();
        net_mark_io(&g_net, x1, x2, y, o, l);
        net_sample(&g_net, -FX_ONE, -FX_ONE, -FX_ONE);
        net_sample(&g_net, -FX_ONE, FX_ONE, FX_ONE);
        net_sample(&g_net, FX_ONE, -FX_ONE, FX_ONE);
        net_sample(&g_net, FX_ONE, FX_ONE, -FX_ONE);
        break;
    }
    finish_level();
    if (id == 3 || id == 6) {
        g_net.zero_grad = 0;
    }
    if (id == 5) {
        int i;
        int ih = -1;
        int im = -1;
        for (i = 0; i < g_net.norder; i++) {
            if (g_net.back[i] == g_watch[1]) {
                ih = i;
            }
            if (g_net.back[i] == g_watch[0]) {
                im = i;
            }
        }
        if (ih >= 0 && im >= 0) {
            u8 tmp = g_net.back[ih];
            g_net.back[ih] = g_net.back[im];
            g_net.back[im] = tmp;
        }
    }
    take_snap();
    restart_run();
    g_run = 0;
    g_tick = 0;
}

static void build_focus(void) {
    int i;
    g_nf = 0;
    for (i = 0; i < g_net.count; i++) {
        if (!visible(&g_net.n[i])) {
            continue;
        }
        g_foc[g_nf].kind = FK_NODE;
        g_foc[g_nf].idx = (u8)i;
        g_foc[g_nf].x = g_net.n[i].x + 10;
        g_foc[g_nf].y = g_net.n[i].y + 6;
        g_nf++;
    }
    g_foc[g_nf].kind = FK_ZERO;
    g_foc[g_nf].idx = 0;
    g_foc[g_nf].x = 128;
    g_foc[g_nf].y = 6;
    g_nf++;
    g_foc[g_nf].kind = FK_LR;
    g_foc[g_nf].idx = 0;
    g_foc[g_nf].x = 176;
    g_foc[g_nf].y = 6;
    g_nf++;
    if (g_order_edit) {
        for (i = 0; i < g_net.norder && g_nf < 48; i++) {
            g_foc[g_nf].kind = FK_ORD;
            g_foc[g_nf].idx = (u8)i;
            g_foc[g_nf].x = 36 + i * 16;
            g_foc[g_nf].y = 96;
            g_nf++;
        }
    }
    if (g_cur >= g_nf) {
        g_cur = 0;
    }
}

static void focus_watch(void) {
    int i;
    build_focus();
    g_cur = 0;
    for (i = 0; i < g_nf; i++) {
        if (g_foc[i].kind == FK_NODE && g_foc[i].idx == g_watch[0]) {
            g_cur = i;
            break;
        }
    }
}

static void enter_level(int id) {
    load_level(id);
    g_screen = SC_BRIEF;
}

static int move_focus(int dx, int dy) {
    int cx = g_foc[g_cur].x;
    int cy = g_foc[g_cur].y;
    int best = -1;
    int best_score = 1 << 30;
    int i;
    for (i = 0; i < g_nf; i++) {
        int vx = g_foc[i].x - cx;
        int vy = g_foc[i].y - cy;
        int pri;
        int sec;
        int score;
        if (i == g_cur) {
            continue;
        }
        pri = dx ? vx * dx : vy * dy;
        sec = dx ? (vy < 0 ? -vy : vy) : (vx < 0 ? -vx : vx);
        if (pri < 4) {
            continue;
        }
        score = pri + sec * 4;
        if (score < best_score) {
            best_score = score;
            best = i;
        }
    }
    if (best >= 0) {
        g_cur = best;
        plat_sfx(SFX_BLIP);
        return 1;
    }
    return 0;
}

static void cycle_op(Node *n) {
    static const u8 ops[] = { OP_MUL, OP_ADD, OP_SUB, OP_TANH, OP_RELU };
    int i;
    int at = 0;
    for (i = 0; i < 5; i++) {
        if (ops[i] == n->op) {
            at = i;
            break;
        }
    }
    n->op = ops[(at + 1) % 5];
}

static void apply_focus(void) {
    Foc *f = &g_foc[g_cur];
    if (f->kind == FK_NODE) {
        Node *n = &g_net.n[f->idx];
        if (n->patch & PATCH_OP) {
            cycle_op(n);
        } else if (n->patch & PATCH_ACCUM) {
            n->accum = (u8)(1 - n->accum);
        } else if (n->patch & PATCH_PRESET) {
            n->preset_i = (u8)((n->preset_i + 1) % n->preset_n);
            n->data = n->preset[n->preset_i];
        } else if (!g_run) {
            g_tick = 0;
            net_epoch(&g_net);
            plat_sfx(SFX_STEP);
            return;
        } else {
            return;
        }
        restart_run();
        plat_sfx(SFX_OK);
        return;
    }
    if (f->kind == FK_ZERO) {
        g_net.zero_grad = (u8)(1 - g_net.zero_grad);
        restart_run();
        plat_sfx(SFX_OK);
        return;
    }
    if (f->kind == FK_LR) {
        g_lr_i = (u8)((g_lr_i + 1) % g_nlr);
        restart_run();
        plat_sfx(SFX_OK);
        return;
    }
    if (f->kind == FK_ORD && g_net.norder > 1) {
        int i = f->idx;
        int j = (i + 1) % g_net.norder;
        u8 tmp = g_net.back[i];
        g_net.back[i] = g_net.back[j];
        g_net.back[j] = tmp;
        restart_run();
        plat_sfx(SFX_OK);
    }
}

static void spawn_pulses(void) {
    int i;
    build_vis_edges();
    g_npulse = 0;
    for (i = 0; i < g_nve && g_npulse + 1 < 40; i++) {
        g_pulse[g_npulse].a = g_ve_a[i];
        g_pulse[g_npulse].b = g_ve_b[i];
        g_pulse[g_npulse].t = (u8)((i * 5) & 15);
        g_pulse[g_npulse].back = 0;
        g_npulse++;
        g_pulse[g_npulse].a = g_ve_a[i];
        g_pulse[g_npulse].b = g_ve_b[i];
        g_pulse[g_npulse].t = (u8)((i * 5) & 15);
        g_pulse[g_npulse].back = 1;
        g_npulse++;
    }
}

static void after_epoch(void) {
    spawn_pulses();
    if (lesson_ok() && !g_net.boom && g_net.loss_now < k_goal[g_level]) {
        g_streak++;
    } else {
        g_streak = 0;
    }
    if (g_streak >= 2 && g_screen == SC_PLAY) {
        g_last_patches = count_patches();
        g_last_epochs = g_net.epoch;
        g_last_rank = rank_of(g_last_patches, g_last_epochs);
        g_rank[g_level] = (u8)g_last_rank;
        g_cleared = (u16)(g_cleared | (1u << g_level));
        g_run = 0;
        g_screen = SC_RANK;
        plat_sfx(SFX_WIN);
    } else if (g_net.boom) {
        plat_sfx(SFX_BAD);
    }
}

static void draw_hud(void) {
    gfx_rect(0, 0, SCREEN_W, 16, C_NAVY);
    gfx_hline(0, 16, SCREEN_W, C_GOLD_DIM);
    gfx_text(2, 4, k_name[g_level], C_TITLE);
    gfx_text(120, 4, g_net.zero_grad ? "ZR" : "Z!", g_net.zero_grad ? C_GOOD : C_BAD);
    gfx_text(148, 4, "LR", C_MUTED);
    gfx_fx(164, 4, g_net.lr, C_GOLD);
    gfx_text(210, 4, g_fast ? "4X" : "1X", C_INK);
}

static u8 node_col(const Node *n, int on) {
    if (on) {
        return C_GOLD;
    }
    if (n->faults & (FAULT_DEAD | FAULT_BOOM)) {
        return C_BAD;
    }
    if (n->faults & FAULT_SAT) {
        return C_MARK;
    }
    if (n->faults & FAULT_DROP) {
        return C_GATE;
    }
    if (n->faults & FAULT_STALE) {
        return C_ORANGE;
    }
    if (n->patch) {
        return C_DATA;
    }
    return C_WIRE;
}

static void node_center(const Node *n, int *x, int *y) {
    *x = n->x + 12;
    *y = n->y + 6;
}

static void draw_wires(void) {
    int i;
    build_vis_edges();
    for (i = 0; i < g_nve; i++) {
        int x0, y0, x1, y1;
        node_center(&g_net.n[g_ve_a[i]], &x0, &y0);
        node_center(&g_net.n[g_ve_b[i]], &x1, &y1);
        gfx_line(x0, y0, x1, y1, C_WIRE);
    }
}

static void draw_pulses(void) {
    int i;
    if (g_overlay == OV_DIAG) {
        return;
    }
    for (i = 0; i < g_npulse; i++) {
        Pulse *p = &g_pulse[i];
        Node *a = &g_net.n[p->a];
        Node *b = &g_net.n[p->b];
        int x0, y0, x1, y1, x, y;
        int t = p->t;
        if (p->back && g_overlay == OV_FWD) {
            continue;
        }
        if (!p->back && g_overlay == OV_BACK) {
            continue;
        }
        if (t > 16) {
            continue;
        }
        node_center(a, &x0, &y0);
        node_center(b, &x1, &y1);
        if (p->back) {
            x = x1 + (x0 - x1) * t / 16;
            y = y1 + (y0 - y1) * t / 16;
            gfx_diamond(x, y, 2, C_ORANGE);
        } else {
            x = x0 + (x1 - x0) * t / 16;
            y = y0 + (y1 - y0) * t / 16;
            gfx_diamond(x, y, 2, C_PLOT);
        }
    }
}

static void draw_nodes(void) {
    int i;
    for (i = 0; i < g_net.count; i++) {
        Node *n = &g_net.n[i];
        int on;
        int bw;
        if (!visible(n)) {
            continue;
        }
        on = g_foc[g_cur].kind == FK_NODE && g_foc[g_cur].idx == i;
        gfx_rect(n->x, n->y, 26, 14, n->op == OP_PARAM ? C_BOX_ON : C_FACE);
        gfx_frame(n->x, n->y, 26, 14, (on && !n->faults) ? C_GOLD : node_col(n, 0));
        gfx_text(n->x + 2, n->y + 3, n->name, on ? C_GOLD : (n->locked ? C_MUTED : C_INK));
        bw = fx_abs(n->grad) >> (FX_SHIFT - 3);
        if (bw > 22) {
            bw = 22;
        }
        if (bw > 0) {
            gfx_hline(n->x + 2, n->y + 12, bw, C_ORANGE);
        }
    }
}

static void draw_order(void) {
    int i;
    if (!g_order_edit) {
        return;
    }
    gfx_text(4, 92, "ORD", C_MUTED);
    for (i = 0; i < g_net.norder; i++) {
        int on = g_foc[g_cur].kind == FK_ORD && g_foc[g_cur].idx == i;
        u8 col = net_back_ok(&g_net) ? C_GOOD : C_BAD;
        gfx_text(36 + i * 16, 92, g_net.n[g_net.back[i]].name, on ? C_GOLD : col);
    }
}

static void refresh_plot(void) {
    int x;
    int y;
    g_plot_w = g_fit && g_net.two_d ? 28 : 40;
    g_plot_h = g_fit && g_net.two_d ? 24 : 1;
    if (g_fit && g_net.two_d) {
        for (y = 0; y < g_plot_h; y++) {
            for (x = 0; x < g_plot_w; x++) {
                fx px = -FX_FROM_INT(2) + fx_div(FX_FROM_INT(x * 4), FX_FROM_INT(g_plot_w));
                fx py = FX_FROM_INT(2) - fx_div(FX_FROM_INT(y * 4), FX_FROM_INT(g_plot_h));
                fx v = net_peek(&g_net, px, py);
                g_plot[y * g_plot_w + x] = v >= 0 ? C_DATA_DIM : C_GRAD_DIM;
            }
        }
    }
    g_plot_age = 0;
}

static void draw_plot(void) {
    int x0 = 152;
    int y0 = 22;
    int w = 84;
    int h = 88;
    gfx_rect(x0, y0, w, h, C_NAVY);
    gfx_frame(x0, y0, w, h, C_WIRE);
    if (g_fit && g_net.two_d) {
        int x, y, s;
        if (g_plot_age > 8 || g_plot_w != 28) {
            refresh_plot();
        }
        for (y = 0; y < 24; y++) {
            for (x = 0; x < 28; x++) {
                gfx_rect(x0 + 2 + x * 3, y0 + 4 + y * 3, 3, 3, g_plot[y * 28 + x]);
            }
        }
        for (s = 0; s < g_net.ns; s++) {
            Sample *sm = &g_net.sample[s];
            int sx = x0 + 2 + fx_to_int(fx_mul(sm->x0 + FX_FROM_INT(2), FX_FROM_INT(21)));
            int sy = y0 + 4 + fx_to_int(fx_mul(FX_FROM_INT(2) - sm->x1, FX_FROM_INT(18)));
            gfx_diamond(sx, sy, 2, sm->y >= 0 ? C_GOLD : C_WHITE);
        }
        gfx_text(x0 + 4, y0 + h - 10, "BOUND", C_MUTED);
        return;
    }
    if (g_fit) {
        int i;
        int prevx = -1;
        int prevy = 0;
        fx peak = FX_ONE;
        (void)peak;
        for (i = 0; i < 40; i++) {
            fx xv = -FX_FROM_INT(2) + fx_div(FX_FROM_INT(i), FX_FROM_INT(10));
            fx pv = net_peek(&g_net, xv, 0);
            int sx = x0 + 4 + i * 2;
            int sy = y0 + h / 2 - fx_to_int(fx_mul(pv, FX_FROM_INT(24)));
            if (sy < y0 + 2) {
                sy = y0 + 2;
            }
            if (sy > y0 + h - 4) {
                sy = y0 + h - 4;
            }
            if (prevx >= 0) {
                gfx_line(prevx, prevy, sx, sy, C_PLOT);
            }
            prevx = sx;
            prevy = sy;
        }
        for (i = 0; i < g_net.ns; i++) {
            int sx = x0 + 4 + fx_to_int(fx_mul(g_net.sample[i].x0 + FX_FROM_INT(2), FX_FROM_INT(20)));
            int sy = y0 + h / 2 - fx_to_int(fx_mul(g_net.sample[i].y, FX_FROM_INT(24)));
            gfx_diamond(sx, sy, 2, C_GOLD);
        }
        gfx_text(x0 + 4, y0 + 2, "FIT", C_MUTED);
        return;
    }
    {
        int i;
        fx peak = FX_ONE / 10;
        for (i = 0; i < g_net.hist_n; i++) {
            if (g_net.hist[i] > peak) {
                peak = g_net.hist[i];
            }
        }
        for (i = 1; i < g_net.hist_n; i++) {
            int xa = x0 + 4 + (i - 1) * (w - 8) / (g_net.hist_n > 1 ? g_net.hist_n : 1);
            int xb = x0 + 4 + i * (w - 8) / (g_net.hist_n > 1 ? g_net.hist_n : 1);
            int ya = y0 + h - 8 - fx_to_int(fx_mul(fx_div(g_net.hist[i - 1], peak), FX_FROM_INT(h - 16)));
            int yb = y0 + h - 8 - fx_to_int(fx_mul(fx_div(g_net.hist[i], peak), FX_FROM_INT(h - 16)));
            gfx_line(xa, ya, xb, yb, g_net.boom ? C_BAD : C_GRAD);
        }
        gfx_text(x0 + 4, y0 + 2, "LOSS", C_MUTED);
        gfx_fx(x0 + 4, y0 + 12, g_net.loss_now, C_GRAD);
    }
}

static void draw_inspector(void) {
    Foc *f = &g_foc[g_cur];
    gfx_rect(0, 116, SCREEN_W, 22, C_NAVY);
    gfx_hline(0, 116, SCREEN_W, C_GOLD_DIM);
    if (f->kind == FK_NODE) {
        Node *n = &g_net.n[f->idx];
        gfx_text(4, 120, n->name, C_TITLE);
        gfx_text(32, 120, op_name(n->op), C_GOLD);
        gfx_text(64, 120, "D", C_MUTED);
        gfx_fx(76, 120, n->data, C_DATA);
        gfx_text(124, 120, "G", C_MUTED);
        gfx_fx(136, 120, n->grad, C_ORANGE);
        if (n->patch & PATCH_ACCUM) {
            gfx_text(188, 120, n->accum ? "+=" : "=", n->accum ? C_GOOD : C_BAD);
        } else if (!n->accum && (n->faults & FAULT_DROP)) {
            gfx_text(188, 120, "=", C_BAD);
        }
        if (n->patch & PATCH_PRESET) {
            gfx_text(4, 130, "A CYCLES START WEIGHT", C_MUTED);
        } else if (n->patch & PATCH_OP) {
            gfx_text(4, 130, "A CYCLES THE GATE", C_MUTED);
        } else if (n->patch & PATCH_ACCUM) {
            gfx_text(4, 130, "A TOGGLES = AND +=", C_MUTED);
        } else {
            gfx_text(4, 130, g_run ? "LOCKED" : "A STEPS ONE EPOCH", C_MUTED);
        }
        return;
    }
    if (f->kind == FK_ZERO) {
        gfx_text(4, 120, g_net.zero_grad ? "ZERO GRAD ON" : "ZERO GRAD OFF", g_net.zero_grad ? C_GOOD : C_BAD);
        gfx_text(4, 130, "A TOGGLES CLEARING GRAD", C_MUTED);
        return;
    }
    if (f->kind == FK_LR) {
        gfx_text(4, 120, "LEARNING RATE", C_GOLD);
        gfx_fx(120, 120, g_net.lr, C_INK);
        gfx_text(4, 130, "A CYCLES THE STEP SIZE", C_MUTED);
        return;
    }
    gfx_text(4, 120, net_back_ok(&g_net) ? "ORDER OK" : "ORDER STALE", net_back_ok(&g_net) ? C_GOOD : C_BAD);
    gfx_text(4, 130, "A SWAPS WITH THE NEXT", C_MUTED);
}

static const char *coach(void) {
    if (g_net.boom) {
        return "OFF THE CHART";
    }
    if (!lesson_ok()) {
        return k_why[g_level];
    }
    if (g_net.loss_now < k_goal[g_level]) {
        return "HOLDING. STAY ON IT";
    }
    return "FIXED. RUN IT IN";
}

static void draw_play(void) {
    char ep[12];
    gfx_rect(0, 18, 150, 98, C_BG);
    draw_wires();
    draw_pulses();
    draw_nodes();
    draw_order();
    draw_plot();
    draw_inspector();
    gfx_text(4, 142, coach(), C_GOLD);
    gfx_text(4, 152, "A ACT  B RESET  ST RUN", C_MUTED);
    gfx_text(196, 142, "E", C_MUTED);
    {
        int n = g_net.epoch;
        int p = 0;
        char tmp[8];
        int t = 0;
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
    }
    gfx_text(208, 142, ep, C_INK);
}

static void draw_title(void) {
    gfx_center(28, "SABOTAGED", C_GOLD);
    gfx_center(44, "MICROGRAD", C_TITLE);
    gfx_center(64, "PATCH. RUN. WATCH.", C_INK);
    gfx_center(84, "A LIVE SCALAR NET", C_MUTED);
    gfx_center(112, "PRESS START", (g_frame & 32) ? C_WHITE : C_MUTED);
    gfx_center(132, "DIAGNOSE THE CIRCUIT", C_MUTED);
}

static void draw_select(void) {
    int i;
    gfx_text(8, 4, "CASES", C_TITLE);
    for (i = 0; i < NLEVEL; i++) {
        int y = 20 + i * 14;
        int on = i == g_sel;
        if (on) {
            gfx_rect(6, y - 2, 200, 12, C_PANEL);
        }
        gfx_text(12, y, k_name[i], on ? C_GOLD : C_INK);
        if (g_cleared & (1u << i)) {
            gfx_text(150, y, g_rank[i] == 3 ? "S" : g_rank[i] == 2 ? "A" : "B", C_GOOD);
        }
    }
    gfx_text(8, 146, k_why[g_sel], C_MUTED);
}

static void draw_brief(void) {
    gfx_center(28, k_name[g_level], C_TITLE);
    gfx_center(48, "SYMPTOM", C_MUTED);
    gfx_center(64, k_why[g_level], C_GOLD);
    gfx_center(88, "RUN SHOWS THE BREAK", C_INK);
    gfx_center(104, "PATCH IT. THEN CONVERGE", C_INK);
    gfx_center(128, "A ENTER", (g_frame & 16) ? C_WHITE : C_GOLD);
}

static void draw_rank(void) {
    const char *r = g_last_rank == 3 ? "S" : g_last_rank == 2 ? "A" : "B";
    char buf[8];
    int n;
    gfx_center(24, "CASE CLOSED", C_GOOD);
    gfx_center(48, r, C_GOLD);
    gfx_center(72, k_name[g_level], C_TITLE);
    gfx_text(48, 96, "PATCH", C_MUTED);
    n = g_last_patches;
    buf[0] = (char)('0' + (n % 10));
    buf[1] = 0;
    if (n >= 10) {
        buf[0] = (char)('0' + n / 10);
        buf[1] = (char)('0' + n % 10);
        buf[2] = 0;
    }
    gfx_text(104, 96, buf, C_INK);
    gfx_text(136, 96, "EP", C_MUTED);
    n = g_last_epochs;
    {
        char tmp[8];
        int t = 0;
        int p = 0;
        if (n == 0) {
            tmp[t++] = '0';
        }
        while (n && p < 6) {
            buf[p++] = (char)('0' + n % 10);
            n /= 10;
        }
        while (p) {
            tmp[t++] = buf[--p];
        }
        tmp[t] = 0;
        gfx_text(160, 96, tmp, C_INK);
    }
    gfx_center(128, "A NEXT CASE", (g_frame & 16) ? C_WHITE : C_GOLD);
}

void game_init(void) {
    int i;
    gfx_init_pal();
    plat_set_pal(C_PLOT, 0x7C00 | 0x03E0 / 2); /* replaced below */
    plat_set_pal(C_PLOT, (u16)((6) | (26 << 5) | (28 << 10)));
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
    g_plot_age++;
    if (g_screen == SC_PLAY) {
        int i;
        for (i = 0; i < g_npulse; i++) {
            if (g_pulse[i].t < 20) {
                g_pulse[i].t++;
            }
        }
    }
    if ((keys & (KEY_LEFT | KEY_RIGHT | KEY_UP | KEY_DOWN)) == 0) {
        g_tick = 0;
    }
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
            enter_level(g_sel);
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
            focus_watch();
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
    if (hit(keys, prev, KEY_LEFT) || ((keys & KEY_LEFT) && g_tick > 10 && (g_frame & 3) == 0)) {
        move_focus(-1, 0);
    }
    if (hit(keys, prev, KEY_RIGHT) || ((keys & KEY_RIGHT) && g_tick > 10 && (g_frame & 3) == 0)) {
        move_focus(1, 0);
    }
    if (hit(keys, prev, KEY_UP) || ((keys & KEY_UP) && g_tick > 10 && (g_frame & 3) == 0)) {
        move_focus(0, -1);
    }
    if (hit(keys, prev, KEY_DOWN) || ((keys & KEY_DOWN) && g_tick > 10 && (g_frame & 3) == 0)) {
        move_focus(0, 1);
    }
    if (keys & (KEY_LEFT | KEY_RIGHT | KEY_UP | KEY_DOWN)) {
        g_tick++;
    }
    if (hit(keys, prev, KEY_A)) {
        build_focus();
        apply_focus();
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
        if (!g_fast && !g_fit) {
            g_fast = 1;
        } else if (g_fast && !g_fit) {
            g_fast = 0;
            g_fit = 1;
        } else if (!g_fast && g_fit) {
            g_fast = 1;
        } else {
            g_fast = 0;
            g_fit = 0;
        }
        g_plot_age = 99;
        plat_sfx(SFX_BLIP);
    }
    if (hit(keys, prev, KEY_L)) {
        g_overlay = (g_overlay + 3) % 4;
    }
    if (hit(keys, prev, KEY_R)) {
        g_overlay = (g_overlay + 1) % 4;
    }
    if (g_run) {
        if ((g_frame % (g_fast ? 2 : 8)) == 0) {
            net_epoch(&g_net);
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
        if (g_nf == 0) {
            build_focus();
        }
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
        g_net.n[g_watch[0]].op = OP_RELU;
        break;
    case 1:
        g_net.n[g_watch[0]].accum = 1;
        break;
    case 2:
        g_net.n[g_watch[0]].preset_i = 2;
        break;
    case 3:
        g_net.zero_grad = 1;
        break;
    case 4:
        g_lr_i = 2;
        break;
    case 5:
        restore_snap();
        {
            int i;
            for (i = 0; i < g_net.norder; i++) {
                g_net.back[i] = g_net.order[g_net.norder - 1 - i];
            }
        }
        break;
    case 6:
        g_net.n[g_watch[0]].op = OP_MUL;
        g_net.zero_grad = 1;
        break;
    default:
        g_net.n[g_watch[0]].preset_i = 1;
        g_net.n[g_watch[1]].accum = 1;
        g_lr_i = 2;
        break;
    }
    restart_run();
}

static int g_direct_fails;

static void expect(int cond, const char *msg) {
    if (!cond) {
        g_direct_fails++;
        /* host printf lives in game_host_test via the counter */
        (void)msg;
    }
}

int game_host_test(void) {
    int level;
    int fails = 0;
    Net t;
    g_direct_fails = 0;
    fx_dtanh(FX_FROM_INT(4));
    expect(fx_dtanh(FX_FROM_INT(4)) < FX_ONE / 40, "tanh deriv at 4");
    expect(fx_tanh(0) == 0 || fx_abs(fx_tanh(0)) < FX_ONE / 50, "tanh 0");
    expect(fx_abs(fx_tanh(FX_FROM_INT(2)) - (FX_ONE - FX_ONE / 25)) < FX_ONE / 10, "tanh 2");

    net_clear(&t);
    {
        int x = net_add(&t, OP_INPUT, FX_FROM_INT(2), 1, 0, 0, "X");
        int w = net_add(&t, OP_PARAM, FX_ONE, 0, 0, 0, "W");
        int m = net_add(&t, OP_MUL, 0, 1, 0, 0, "M");
        int y = net_add(&t, OP_CONST, FX_FROM_INT(2), 1, 0, 0, "Y");
        int l = net_add(&t, OP_MSE, 0, 1, 0, 0, "L");
        net_parents(&t, m, w, x);
        net_parents(&t, l, m, y);
        net_mark_io(&t, x, NET_NONE, y, m, l);
        net_sample(&t, FX_FROM_INT(2), 0, FX_FROM_INT(2));
        t.zero_grad = 1;
        t.lr = 0;
        net_build_order(&t);
        net_epoch(&t);
        /* pred = 1*2 = 2, loss 0, grad 0 */
        expect(fx_abs(t.n[m].data - FX_FROM_INT(2)) < FX_ONE / 20, "mul forward");
        expect(fx_abs(t.loss_now) < FX_ONE / 50, "mse zero");
    }
    net_clear(&t);
    {
        int x = net_add(&t, OP_INPUT, FX_ONE, 1, 0, 0, "X");
        int w = net_add(&t, OP_PARAM, 0, 0, 0, 0, "W");
        int a = net_add(&t, OP_MUL, 0, 1, 0, 0, "A");
        int b = net_add(&t, OP_MUL, 0, 1, 0, 0, "B");
        int s = net_add(&t, OP_ADD, 0, 1, 0, 0, "S");
        int y = net_add(&t, OP_CONST, 0, 1, 0, 0, "Y");
        int l = net_add(&t, OP_MSE, 0, 1, 0, 0, "L");
        fx half_g;
        fx full_g;
        net_parents(&t, a, w, x);
        net_parents(&t, b, w, x);
        net_parents(&t, s, a, b);
        net_parents(&t, l, s, y);
        net_mark_io(&t, x, NET_NONE, y, s, l);
        net_sample(&t, FX_ONE, 0, FX_FROM_INT(2));
        t.lr = 0;
        t.zero_grad = 1;
        t.n[w].accum = 0;
        net_build_order(&t);
        net_epoch(&t);
        half_g = fx_abs(t.n[w].grad);
        t.n[w].data = 0;
        t.n[w].grad = 0;
        t.n[w].accum = 1;
        t.epoch = 0;
        net_epoch(&t);
        full_g = fx_abs(t.n[w].grad);
        expect(full_g > half_g + half_g / 2, "diamond += doubles");
    }

    for (level = 0; level < NLEVEL; level++) {
        int e;
        load_level(level);
        g_screen = SC_PLAY;
        for (e = 0; e < k_par_e[level]; e++) {
            net_epoch(&g_net);
            after_epoch();
        }
        if (g_screen == SC_RANK || (lesson_ok() && g_net.loss_now < k_goal[level])) {
            printf("L%d unfixed still solved loss=%d ep=%d\n", level, (int)g_net.loss_now, g_net.epoch);
            fails++;
        }
        load_level(level);
        g_screen = SC_PLAY;
        host_fix();
        for (e = 0; e < k_par_e[level]; e++) {
            if (g_screen == SC_RANK) {
                break;
            }
            net_epoch(&g_net);
            after_epoch();
        }
        if (g_screen != SC_RANK) {
            int ni;
            printf("L%d fix missed loss=%d ep=%d lesson=%d boom=%d backok=%d\n", level, (int)g_net.loss_now,
                   g_net.epoch, lesson_ok(), g_net.boom, net_back_ok(&g_net));
            for (ni = 0; ni < g_net.count; ni++) {
                if (g_net.n[ni].op == OP_PARAM || ni == g_net.pred) {
                    printf("  %s data=%d grad=%d op=%d\n", g_net.n[ni].name, (int)g_net.n[ni].data,
                           (int)g_net.n[ni].grad, g_net.n[ni].op);
                }
            }
            fails++;
        } else if (g_last_rank < 2) {
            printf("L%d rank B patches=%d ep=%d\n", level, g_last_patches, g_last_epochs);
            fails++;
        }
    }
    return fails + g_direct_fails;
}

void game_boot_level(int id) {
    if (id < 0) {
        id = 0;
    }
    if (id >= NLEVEL) {
        id = NLEVEL - 1;
    }
    load_level(id);
    g_screen = SC_PLAY;
    focus_watch();
}

int game_screen(void) { return g_screen; }

int game_level_cleared(int id) { return (g_cleared & (1u << id)) != 0; }

void game_host_fix(void) { host_fix(); }

void game_host_epochs(int n) {
    int i;
    g_screen = SC_PLAY;
    for (i = 0; i < n && g_screen == SC_PLAY; i++) {
        net_epoch(&g_net);
        after_epoch();
    }
}
#endif
