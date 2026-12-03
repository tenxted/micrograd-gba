#include "game.h"
#include "gfx.h"
#include "platform.h"
#include "value.h"
#include "fx.h"

enum {
    SC_TITLE = 0,
    SC_SELECT,
    SC_BRIEF,
    SC_PLAY,
    SC_CLEAR,
    SC_END
};

enum {
    MD_PLOT = 0,
    MD_KNOBS,
    MD_GRAPH,
    MD_TANH,
    MD_TRAIN
};

enum { PH_FWD = 0, PH_BACK, PH_NUDGE };

enum {
    LV_BUMP = 0,
    LV_VALLEY,
    LV_KNOBS,
    LV_EXPR,
    LV_MUL,
    LV_PLUS,
    LV_CHAIN,
    LV_STEP,
    LV_TANH,
    LV_NEURON,
    LV_TWICE,
    LV_TRAIN,
    LV_COUNT
};

#define NODE_W 50
#define NODE_H 26
#define FX_EPS (FX_ONE / 5)
#define FX_NEURON_B 450990 /* 6.88135 */

typedef struct {
    const char *name;
    const char *line[4];
    const char *win;
    const char *why;
    const char *goal;
    const char *payoff;
    u8 mode;
} Level;

static const Level k_levels[LV_COUNT] = {
    { "A TINY BUMP",
      { "A NUDGES X BY A TINY H.",
        "THE CURVE RISES BY DF.",
        "SLOPE IS DF DIVIDED BY H.",
        "PLUS SLOPE: WALK RIGHT." },
      "YOU FOLLOWED THE SLOPE",
      "RISE OVER RUN",
      "GET F TO 6",
      "DF/H WAS THE WAY UP", MD_PLOT },
    { "FIND THE VALLEY",
      { "F IS A BOWL: 3X*X-4X+5.",
        "SLOPE PLUS MEANS GO LEFT.",
        "SLOPE MINUS: GO RIGHT.",
        "FLAT MEANS THE BOTTOM." },
      "FLAT SLOPE, LOWEST F",
      "WALK AGAINST THE SLOPE",
      "FIND THE BOTTOM",
      "THE BUMP MATCHED 6X-4", MD_PLOT },
    { "THREE KNOBS",
      { "D = A*B+C. ONE KNOB.",
        "SLOPE OF A IS JUST B.",
        "B IS -3, SO A GOES UP.",
        "C ALWAYS HAS SLOPE 1." },
      "A'S SLOPE WAS B",
      "ONE PARTIAL AT A TIME",
      "MAKE D <= 0",
      "B WAS -3, SO A CLIMBED", MD_KNOBS },
    { "THE EXPRESSION",
      { "A NODE REMEMBERS PARENTS.",
        "GREEN MEANS IT HAS A VALUE.",
        "? MEANS WAIT FOR THEM.",
        "EVAL UNTIL L IS FILLED." },
      "CHILDREN BEFORE PARENTS",
      "ORDER IS THE FORWARD PASS",
      "EVALUATE L",
      "THE GRAPH FILLED IN ORDER", MD_GRAPH },
    { "THE MUL GATE",
      { "RED IS THE INCOMING GRAD.",
        "A WIRE SHOWS ITS FACTOR.",
        "EACH CHILD TIMES THE OTHER.",
        "FIRE THE ORANGE MUL." },
      "D GOT F, F GOT D",
      "MUL TIMES THE OTHER INPUT",
      "FIRE L BACKWARD",
      "D -2 AND F 4", MD_GRAPH },
    { "PLUS ROUTES",
      { "PLUS HAS LOCAL SLOPE 1.",
        "IT COPIES THE INCOMING GRAD.",
        "CHAIN RULE: 1 TIMES IN.",
        "FIRE D. BOTH LEAVES MATCH." },
      "BOTH LEAVES GOT -2",
      "PLUS IS A COPY",
      "COPY GRAD TO E AND C",
      "COPIED. LOCAL SLOPE IS 1", MD_GRAPH },
    { "L=(A*B+C)*F",
      { "ORANGE IS READY TO FIRE.",
        "START AT L. WALK TO LEAVES.",
        "MUL SCALES. PLUS COPIES.",
        "EVERY LEAF GRAD MUST FILL." },
      "THE VIDEO'S NUMBERS",
      "LOCAL RULES, END TO END",
      "FILL EVERY LEAF GRAD",
      "A 6   B -4   C -2   F 4", MD_GRAPH },
    { "ONE STEP",
      { "GREEN EDGE: GRAD IS PLUS.",
        "RED EDGE: GRAD IS MINUS.",
        "A WALKS A LEAF THAT WAY.",
        "GET L ABOVE -7.50." },
      "L MOVED WITH THE GRAD",
      "THE GRADIENT IS A DIRECTION",
      "RAISE L PAST -7.50",
      "ONE STEP. L ROSE", MD_GRAPH },
    { "TANH",
      { "O=TANH(N) STAYS IN +-1.",
        "PURPLE IS THE GATE 1-O*O.",
        "SATURATE AND THE GATE DIES.",
        "THEN PARK THE GATE AT 0.50." },
      "GATE PARKED AT 0.50",
      "SATURATION KILLS THE GRAD",
      "GATE = 0.50",
      "NOT TOO FLAT, NOT TOO DEAD", MD_TANH },
    { "A NEURON",
      { "GRAY TABS ARE FROZEN DATA.",
        "GOLD TABS ARE WEIGHTS.",
        "X2 IS 0, SO W2 GETS 0.",
        "FIRE FROM O BACK TO LEAVES." },
      "W2 IS ZERO. TRUE.",
      "A DEAD INPUT TEACHES ZERO",
      "FIRE THE WHOLE NEURON",
      "W2 GOT NOTHING. X2 WAS 0", MD_GRAPH },
    { "USED TWICE",
      { "TWO WIRES LEAVE A.",
        "EACH CARRIES A COPY OF +1.",
        "THEY ADD. NOT OVERWRITE.",
        "A.GRAD LANDS ON 2." },
      "TWO PATHS ADDED",
      "PATHS ADD",
      "A.GRAD SHOULD BE 2",
      "1+1. A.GRAD IS 2", MD_GRAPH },
    { "TRAIN",
      { "FOUR BEATS. WATCH THE LAMPS.",
        "A DOES FWD, BACK, AND STEP.",
        "SELECT IS ZERO GRAD.",
        "SKIP ZERO AND THEY PILE." },
      "LOSS FELL ON PURPOSE",
      "THE LOOP, IN ORDER",
      "DRIVE LOSS DOWN",
      "FWD, ZERO, BACK, STEP", MD_TRAIN },
};

static int s_screen;
static int s_level;
static int s_cursor;
static int s_sel;
static int s_phase;
static int s_frame;
static int s_toast_t;
static int s_flash_t;
static int s_flash_i;
static int s_repeat;
static u16 s_cleared;
static u16 s_unlocked = 1;
static char s_toast[36];
static Graph s_g;

static fx s_plot_x;
static fx s_plot_slope;
static int s_plot_kind;
static int s_probed;

static fx s_knob[3];
static int s_knob_i;
static fx s_knob_slope;
static int s_knob_bumps;

static fx s_tn;
static int s_tstage;

static fx s_w1, s_w2, s_b;
static fx s_gw1, s_gw2, s_gb;
static fx s_pred[4];
static fx s_loss;
static fx s_eta;
static int s_eta_i;
static int s_need_zero;
static int s_piled;
static int s_steps;
static int s_won;
static int s_help;
static char s_coach[32];
static fx s_plot_df;
static fx s_plot_h;
static int s_spark_t;
static int s_spark_i;
static fx s_hist[40];
static int s_hist_n;
static int s_beat_t;
static fx s_l0;

static const fx k_xs[4][2] = {
    { FX_FROM_INT(1), FX_FROM_INT(1) },
    { FX_FROM_INT(1), -FX_FROM_INT(1) },
    { -FX_FROM_INT(1), FX_FROM_INT(1) },
    { -FX_FROM_INT(1), -FX_FROM_INT(1) }
};
static const fx k_ys[4] = {
    FX_ONE, -FX_ONE, -FX_ONE, -FX_ONE
};
static const fx k_etas[5] = {
    FX_ONE / 100, FX_ONE / 20, FX_ONE / 10, FX_ONE / 5, FX_ONE / 2
};

static fx f_of(fx x);

static int hit(u16 k, u16 p, u16 m) { return (k & m) && !(p & m); }

static void cpy(char *d, const char *s, int cap) {
    int i = 0;
    while (s[i] && i < cap - 1) {
        d[i] = s[i];
        i++;
    }
    d[i] = 0;
}

static void toast(const char *s) {
    cpy(s_toast, s, 36);
    s_toast_t = 90;
}

static void set_coach(const char *s) { cpy(s_coach, s, 30); }

static void refresh_coach(void) {
    Node *n;
    fx o, gate;
    if (s_toast_t > 0) {
        set_coach(s_toast);
        return;
    }
    switch (s_level) {
    case LV_BUMP:
        if (!s_probed) {
            set_coach("A BUMPS X. SLOPE IS DF/H");
        } else if (f_of(s_plot_x) >= FX_FROM_INT(6)) {
            set_coach("F HIT 6. YOU FOLLOWED SLOPE");
        } else if (s_plot_slope > 0) {
            set_coach("PLUS SLOPE. WALK RIGHT TO 6");
        } else if (s_plot_slope < 0) {
            set_coach("MINUS SLOPE. WALK LEFT");
        } else {
            set_coach("SLOPE 0. F IGNORES A NUDGE");
        }
        break;
    case LV_VALLEY:
        if (!s_probed) {
            set_coach("A READS SLOPE. WALK AGAINST");
        } else if (fx_abs(s_plot_slope) < FX_HALF && f_of(s_plot_x) < FX_FROM_INT(4)) {
            set_coach("FLAT. THE BUMP FOUND 6X-4");
        } else if (s_plot_slope > 0) {
            set_coach("6X-4 IS PLUS. GO LEFT");
        } else {
            set_coach("6X-4 IS MINUS. GO RIGHT");
        }
        break;
    case LV_KNOBS:
        if (!s_probed) {
            set_coach("A TURNS ONE KNOB. WATCH D");
        } else if (s_knob_i == 0) {
            set_coach("PARTIAL OF A EQUALS B");
        } else if (s_knob_i == 1) {
            set_coach("PARTIAL OF B EQUALS A");
        } else {
            set_coach("PARTIAL OF C IS ALWAYS 1");
        }
        break;
    case LV_EXPR:
        n = &s_g.n[s_cursor];
        if (s_g.n[s_g.out].ready) {
            set_coach("L FILLED. FORWARD PASS DONE");
        } else if (graph_can_eval(&s_g, (u8)s_cursor)) {
            set_coach("A: BOTH PARENTS READY. EVAL");
        } else if (n->ready) {
            set_coach("ALREADY HAS A VALUE. MOVE ON");
        } else {
            set_coach("THIS WAITS ON A ?. GO THERE");
        }
        break;
    case LV_MUL:
    case LV_PLUS:
    case LV_CHAIN:
    case LV_NEURON:
    case LV_TWICE:
        n = &s_g.n[s_cursor];
        if (s_phase == PH_BACK) {
            if (n->leaf) {
                set_coach("LEAVES RECEIVE. PICK AN OP");
            } else if (!n->armed) {
                set_coach("NOT ARMED. START FROM OUTPUT");
            } else if (n->fired) {
                set_coach("FIRED. NEXT ORANGE NODE");
            } else if (n->op == OP_MUL) {
                set_coach("A: FIRE. WIRES SHOW *FACTOR");
            } else if (n->op == OP_ADD) {
                if (n->child[0] == n->child[1]) {
                    set_coach("A: TWO +1 WIRES. THEY ADD");
                } else {
                    set_coach("A: COPY. WIRE SAYS +1");
                }
            } else if (n->op == OP_TANH) {
                set_coach("A: WIRE SHOWS THE GATE");
            } else {
                set_coach("A FIRES THE LOCAL RULE");
            }
        }
        break;
    case LV_STEP:
        n = &s_g.n[s_cursor];
        if (!n->leaf) {
            set_coach("PICK A LEAF. A NUDGES IT");
        } else if (n->frozen) {
            set_coach("GRAY TAB. DATA IS FROZEN");
        } else if (n->grad > 0) {
            set_coach("GREEN EDGE. A RAISES IT");
        } else if (n->grad < 0) {
            set_coach("RED EDGE. A LOWERS IT");
        } else {
            set_coach("NO EDGE COLOR. GRAD IS 0");
        }
        break;
    case LV_TANH:
        o = fx_tanh(s_tn);
        gate = FX_ONE - fx_mul(o, o);
        if (s_tstage == 0) {
            set_coach("HOLD RIGHT. PURPLE GATE DIES");
        } else if (fx_abs(gate - FX_HALF) < FX_ONE / 12) {
            set_coach("GATE 0.50. THAT IS THE SPOT");
        } else if (gate < FX_HALF) {
            set_coach("GATE TOO SMALL. COME BACK");
        } else {
            set_coach("GATE TOO OPEN. NUDGE OUT");
        }
        break;
    case LV_TRAIN:
        if (s_piled) {
            set_coach("RED LAMP. SELECT ZEROES THEM");
        } else if (s_need_zero) {
            set_coach("ZERO LAMP. SELECT, THEN A");
        } else if (s_steps == 0) {
            set_coach("A RUNS FWD, BACK, AND STEP");
        } else {
            set_coach("LOSS CURVE SHOULD FALL");
        }
        break;
    default:
        set_coach("ST OPENS THE LAB NOTE");
        break;
    }
}

static void nclear(Node *n) {
    int i;
    for (i = 0; i < 8; i++) {
        n->label[i] = 0;
    }
    n->op = OP_LEAF;
    n->x = n->y = 0;
    n->data = n->grad = 0;
    n->child[0] = n->child[1] = 0;
    n->nchild = n->leaf = n->weight = n->frozen = 0;
    n->ready = n->armed = n->fired = 0;
}

static u8 add_leaf(const char *lab, fx data, int x, int y, int weight, int frozen) {
    Node *n = &s_g.n[s_g.count];
    nclear(n);
    cpy(n->label, lab, 8);
    n->op = OP_LEAF;
    n->data = data;
    n->x = (s16)x;
    n->y = (s16)y;
    n->leaf = 1;
    n->weight = (u8)weight;
    n->frozen = (u8)frozen;
    n->ready = 1;
    return s_g.count++;
}

static u8 add_op(const char *lab, Op op, u8 a, u8 b, int x, int y) {
    Node *n = &s_g.n[s_g.count];
    nclear(n);
    cpy(n->label, lab, 8);
    n->op = op;
    n->x = (s16)x;
    n->y = (s16)y;
    n->child[0] = a;
    n->child[1] = b;
    n->nchild = (op == OP_TANH) ? 1 : 2;
    return s_g.count++;
}

static fx f_linear(fx x) { return fx_mul(FX_FROM_INT(2), x); }

static fx f_quad(fx x) {
    return fx_mul(FX_FROM_INT(3), fx_mul(x, x)) - fx_mul(FX_FROM_INT(4), x) + FX_FROM_INT(5);
}

static fx f_of(fx x) { return s_plot_kind ? f_quad(x) : f_linear(x); }

static fx knob_d(void) {
    return fx_mul(s_knob[0], s_knob[1]) + s_knob[2];
}

static void train_forward(void) {
    int i;
    s_loss = 0;
    for (i = 0; i < 4; i++) {
        fx n = fx_mul(s_w1, k_xs[i][0]) + fx_mul(s_w2, k_xs[i][1]) + s_b;
        fx o = fx_tanh(n);
        fx d = o - k_ys[i];
        s_pred[i] = o;
        s_loss += fx_mul(d, d);
    }
}

static void train_backward(int accumulate) {
    int i;
    if (!accumulate) {
        s_gw1 = s_gw2 = s_gb = 0;
    }
    for (i = 0; i < 4; i++) {
        fx n = fx_mul(s_w1, k_xs[i][0]) + fx_mul(s_w2, k_xs[i][1]) + s_b;
        fx o = fx_tanh(n);
        fx d = o - k_ys[i];
        fx dldo = fx_mul(FX_FROM_INT(2), d);
        fx dldn = fx_mul(dldo, FX_ONE - fx_mul(o, o));
        s_gw1 += fx_mul(dldn, k_xs[i][0]);
        s_gw2 += fx_mul(dldn, k_xs[i][1]);
        s_gb += dldn;
    }
}

static void build_famous(int with_l) {
    u8 a, b, c, e, d, f, l;
    s_g.count = 0;
    a = add_leaf("A", FX_FROM_INT(2), 12, 22, 1, 0);
    b = add_leaf("B", FX_FROM_INT(-3), 70, 22, 1, 0);
    e = add_op("E=A*B", OP_MUL, a, b, 40, 50);
    c = add_leaf("C", FX_FROM_INT(10), 130, 50, 1, 0);
    d = add_op("D=E+C", OP_ADD, e, c, 84, 78);
    f = add_leaf("F", FX_FROM_INT(-2), 176, 78, 1, 0);
    if (with_l) {
        l = add_op("L=D*F", OP_MUL, d, f, 124, 106);
        s_g.out = l;
    } else {
        s_g.out = d;
    }
}

static void load_level(int id) {
    s_level = id;
    s_cursor = 0;
    s_won = 0;
    s_help = 0;
    s_flash_t = 0;
    s_spark_t = 0;
    s_beat_t = 0;
    s_hist_n = 0;
    s_toast_t = 0;
    s_toast[0] = 0;
    s_coach[0] = 0;
    s_probed = 0;
    s_knob_bumps = 0;
    s_piled = 0;
    s_need_zero = 0;
    s_steps = 0;
    s_eta_i = 2;
    s_eta = k_etas[s_eta_i];
    s_g.count = 0;
    s_phase = PH_FWD;

    switch (id) {
    case LV_BUMP:
        s_plot_kind = 0;
        s_plot_x = FX_FROM_INT(1);
        s_plot_slope = 0;
        s_plot_df = 0;
        s_plot_h = FX_ONE / 4;
        break;
    case LV_VALLEY:
        s_plot_kind = 1;
        s_plot_x = FX_FROM_INT(2);
        s_plot_slope = 0;
        s_plot_df = 0;
        s_plot_h = FX_ONE / 1024;
        break;
    case LV_KNOBS:
        s_knob[0] = FX_FROM_INT(2);
        s_knob[1] = FX_FROM_INT(-3);
        s_knob[2] = FX_FROM_INT(10);
        s_knob_i = 0;
        s_knob_slope = 0;
        break;
    case LV_EXPR:
        build_famous(1);
        graph_reset_runtime(&s_g);
        s_phase = PH_FWD;
        break;
    case LV_MUL:
        s_g.count = 0;
        {
            u8 d = add_leaf("D", FX_FROM_INT(4), 40, 48, 1, 0);
            u8 f = add_leaf("F", FX_FROM_INT(-2), 140, 48, 1, 0);
            u8 l = add_op("L=D*F", OP_MUL, d, f, 90, 96);
            s_g.out = l;
        }
        graph_forward_all(&s_g);
        graph_zero_grad(&s_g);
        s_g.n[s_g.out].grad = FX_ONE;
        s_g.n[s_g.out].armed = 1;
        s_phase = PH_BACK;
        s_cursor = (int)s_g.out;
        break;
    case LV_PLUS:
        s_g.count = 0;
        {
            u8 e = add_leaf("E", FX_FROM_INT(-6), 30, 44, 1, 0);
            u8 c = add_leaf("C", FX_FROM_INT(10), 130, 44, 1, 0);
            u8 d = add_op("D=E+C", OP_ADD, e, c, 80, 96);
            s_g.out = d;
        }
        graph_forward_all(&s_g);
        graph_zero_grad(&s_g);
        s_g.n[s_g.out].grad = FX_FROM_INT(-2);
        s_g.n[s_g.out].armed = 1;
        s_phase = PH_BACK;
        s_cursor = (int)s_g.out;
        break;
    case LV_CHAIN:
        build_famous(1);
        graph_forward_all(&s_g);
        graph_zero_grad(&s_g);
        s_g.n[s_g.out].grad = FX_ONE;
        s_g.n[s_g.out].armed = 1;
        s_phase = PH_BACK;
        s_cursor = (int)s_g.out;
        break;
    case LV_STEP:
        build_famous(1);
        graph_forward_all(&s_g);
        graph_backward_all(&s_g);
        s_phase = PH_NUDGE;
        s_eta_i = 0;
        s_eta = k_etas[0];
        s_cursor = 0;
        s_l0 = s_g.n[s_g.out].data;
        break;
    case LV_TANH:
        s_tn = FX_FROM_INT(0);
        s_tstage = 0;
        break;
    case LV_NEURON:
        s_g.count = 0;
        {
            u8 x1 = add_leaf("X1", FX_FROM_INT(2), 4, 22, 0, 1);
            u8 w1 = add_leaf("W1", FX_FROM_INT(-3), 58, 22, 1, 0);
            u8 x2 = add_leaf("X2", 0, 122, 22, 0, 1);
            u8 w2 = add_leaf("W2", FX_FROM_INT(1), 180, 22, 1, 0);
            u8 xw1 = add_op("X1W1", OP_MUL, x1, w1, 16, 50);
            u8 xw2 = add_op("X2W2", OP_MUL, x2, w2, 148, 50);
            u8 s = add_op("SUM", OP_ADD, xw1, xw2, 28, 78);
            u8 bb = add_leaf("B", FX_NEURON_B, 176, 78, 1, 0);
            u8 n = add_op("N", OP_ADD, s, bb, 20, 106);
            u8 o = add_op("O", OP_TANH, n, 0, 150, 106);
            s_g.out = o;
        }
        graph_forward_all(&s_g);
        graph_zero_grad(&s_g);
        s_g.n[s_g.out].grad = FX_ONE;
        s_g.n[s_g.out].armed = 1;
        s_phase = PH_BACK;
        s_cursor = (int)s_g.out;
        break;
    case LV_TWICE:
        s_g.count = 0;
        {
            u8 a = add_leaf("A", FX_FROM_INT(3), 96, 36, 1, 0);
            u8 b = add_op("B=A+A", OP_ADD, a, a, 96, 96);
            s_g.out = b;
        }
        graph_forward_all(&s_g);
        graph_zero_grad(&s_g);
        s_g.n[s_g.out].grad = FX_ONE;
        s_g.n[s_g.out].armed = 1;
        s_phase = PH_BACK;
        s_cursor = (int)s_g.out;
        break;
    case LV_TRAIN:
        s_w1 = FX_ONE / 5;
        s_w2 = -FX_ONE / 8;
        s_b = FX_ONE / 10;
        s_gw1 = s_gw2 = s_gb = 0;
        train_forward();
        s_hist_n = 0;
        s_hist[s_hist_n++] = s_loss;
        break;
    default:
        break;
    }
}

static int unlocked(int id) {
    if (id == 0) {
        return 1;
    }
    return (s_unlocked & (u16)(1u << id)) != 0;
}

static void mark_cleared(int id) {
    s_cleared |= (u16)(1u << id);
    if (id + 1 < LV_COUNT) {
        s_unlocked |= (u16)(1u << (id + 1));
    }
}

static void win_level(void) {
    if (s_won) {
        return;
    }
    s_won = 1;
    mark_cleared(s_level);
    plat_sfx(SFX_WIN);
    s_screen = SC_CLEAR;
}

static int leaves_ok(void) {
    u8 i;
    for (i = 0; i < s_g.count; i++) {
        fx ng;
        if (!s_g.n[i].leaf) {
            continue;
        }
        if (!s_g.n[i].armed) {
            return 0;
        }
        ng = graph_numeric_grad(&s_g, i, FX_ONE / 16);
        if (fx_abs(ng - s_g.n[i].grad) > FX_ONE / 4) {
            return 0;
        }
    }
    return 1;
}

static int ops_fired(void) {
    u8 i;
    for (i = 0; i < s_g.count; i++) {
        if (s_g.n[i].op != OP_LEAF && !s_g.n[i].fired) {
            return 0;
        }
    }
    return 1;
}

static void check_win(void) {
    fx f;
    fx o;
    fx gate;
    switch (s_level) {
    case LV_BUMP:
        if (s_probed && f_of(s_plot_x) >= FX_FROM_INT(6)) {
            win_level();
        }
        break;
    case LV_VALLEY:
        f = f_of(s_plot_x);
        if (s_probed && f < FX_FROM_INT(4) && fx_abs(s_plot_slope) < FX_HALF) {
            win_level();
        }
        break;
    case LV_KNOBS:
        if (knob_d() <= 0) {
            win_level();
        }
        break;
    case LV_EXPR:
        if (s_g.n[s_g.out].ready) {
            win_level();
        }
        break;
    case LV_PLUS:
        if (s_g.n[s_g.out].fired && s_g.count >= 3 &&
            s_g.n[0].grad == s_g.n[s_g.out].grad &&
            s_g.n[1].grad == s_g.n[s_g.out].grad) {
            win_level();
        }
        break;
    case LV_MUL:
    case LV_CHAIN:
    case LV_NEURON:
    case LV_TWICE:
        if (ops_fired() && leaves_ok()) {
            win_level();
        }
        break;
    case LV_STEP:
        if (s_g.n[s_g.out].data > -FX_FROM_INT(7) - FX_HALF) {
            win_level();
        }
        break;
    case LV_TANH:
        o = fx_tanh(s_tn);
        gate = FX_ONE - fx_mul(o, o);
        if (s_tstage == 0 && fx_abs(o) > FX_ONE - FX_ONE / 10) {
            s_tstage = 1;
            toast("SATURATED. GATE NEAR 0");
            plat_sfx(SFX_OK);
        }
        if (s_tstage == 1 && fx_abs(gate - FX_HALF) < FX_ONE / 12) {
            win_level();
        }
        break;
    case LV_TRAIN:
        if (s_loss < FX_ONE / 3 && s_steps >= 3) {
            win_level();
        }
        break;
    default:
        break;
    }
}

static void move_cursor(int dx, int dy) {
    int i, best = -1, best_d = 999999;
    Node *c = &s_g.n[s_cursor];
    for (i = 0; i < s_g.count; i++) {
        int vx, vy, dist, dot;
        if (i == s_cursor) {
            continue;
        }
        vx = s_g.n[i].x - c->x;
        vy = s_g.n[i].y - c->y;
        dot = vx * dx + vy * dy;
        if (dot <= 0) {
            continue;
        }
        dist = vx * vx + vy * vy;
        if (dist < best_d) {
            best_d = dist;
            best = i;
        }
    }
    if (best >= 0) {
        s_cursor = best;
        plat_sfx(SFX_BLIP);
    }
}

static void try_eval(void) {
    if (graph_eval(&s_g, (u8)s_cursor)) {
        s_flash_i = s_cursor;
        s_flash_t = 20;
        plat_sfx(SFX_OK);
        toast("VALUE = FN OF PARENTS");
    } else {
        plat_sfx(SFX_BAD);
        toast("NEED BOTH PARENTS FIRST");
    }
}

static void try_fire(void) {
    Node *n = &s_g.n[s_cursor];
    if (n->op == OP_LEAF) {
        plat_sfx(SFX_BAD);
        toast("LEAVES ONLY RECEIVE GRADS");
        return;
    }
    if (!n->armed) {
        plat_sfx(SFX_BAD);
        toast("NOT ARMED. START AT OUTPUT");
        return;
    }
    if (n->fired) {
        toast("ALREADY FIRED. MOVE ON");
        return;
    }
    if (graph_fire(&s_g, (u8)s_cursor)) {
        s_flash_i = s_cursor;
        s_flash_t = 24;
        s_spark_i = s_cursor;
        s_spark_t = 36;
        plat_sfx(SFX_FLOW);
        if (n->op == OP_MUL && n->nchild == 2 &&
            (s_g.n[n->child[0]].data == 0 || s_g.n[n->child[1]].data == 0)) {
            toast("TIMES ZERO. THIS GRAD DIES");
        } else if (n->op == OP_MUL) {
            toast("FACTOR IS THE OTHER INPUT");
        } else if (n->op == OP_ADD && n->child[0] == n->child[1]) {
            toast("TWO PATHS. 1+1 ADDS");
        } else if (n->op == OP_ADD) {
            toast("COPIED. LOCAL SLOPE IS 1");
        } else if (n->op == OP_TANH) {
            toast("SCALED BY THE GATE 1-O*O");
        }
    }
}

static void try_nudge(int dir) {
    Node *n = &s_g.n[s_cursor];
    fx step;
    if (!n->leaf) {
        plat_sfx(SFX_BAD);
        toast("NUDGE A LEAF");
        return;
    }
    if (n->frozen) {
        plat_sfx(SFX_BAD);
        toast("DATA IS FROZEN");
        return;
    }
    step = fx_mul(s_eta, n->grad);
    n->data += (dir > 0) ? step : -step;
    graph_forward_all(&s_g);
    plat_sfx(SFX_STEP);
}

static void probe_plot(void) {
    fx h = s_plot_kind ? (FX_ONE / 1024) : (FX_ONE / 4);
    fx f0 = f_of(s_plot_x);
    fx f1 = f_of(s_plot_x + h);
    int first = !s_probed;
    s_plot_h = h;
    s_plot_df = f1 - f0;
    s_plot_slope = fx_div(s_plot_df, h);
    s_probed = 1;
    plat_sfx(SFX_OK);
    if (first) {
        toast(s_plot_kind ? "TINY H. BUMP VS 6X-4" : "SEE H AND DF ON THE CURVE");
    }
}

static void bump_knob(int dir) {
    fx h = FX_ONE / 2;
    fx d0 = knob_d();
    s_knob[s_knob_i] += dir > 0 ? h : -h;
    s_knob_slope = fx_div(knob_d() - d0, h);
    s_knob_bumps++;
    s_probed = 1;
    plat_sfx(SFX_STEP);
}

static void do_train_step(void) {
    int acc = s_need_zero && (s_gw1 != 0 || s_gw2 != 0 || s_gb != 0);
    if (acc) {
        s_piled = 1;
        toast("YOU FORGOT TO ZERO GRAD");
        plat_sfx(SFX_BAD);
    } else {
        plat_sfx(SFX_STEP);
    }
    train_backward(acc);
    s_w1 -= fx_mul(s_eta, s_gw1);
    s_w2 -= fx_mul(s_eta, s_gw2);
    s_b -= fx_mul(s_eta, s_gb);
    s_need_zero = 1;
    s_steps++;
    s_beat_t = 28;
    train_forward();
    if (s_hist_n < 40) {
        s_hist[s_hist_n++] = s_loss;
    } else {
        int i;
        for (i = 1; i < 40; i++) {
            s_hist[i - 1] = s_hist[i];
        }
        s_hist[39] = s_loss;
    }
}

static int start_is_help(void) {
    return s_level != LV_STEP && s_level != LV_TRAIN;
}

static int select_is_help(void) {
    return s_level == LV_STEP;
}

static void update_play(u16 k, u16 p) {
    int i;
    const Level *lv = &k_levels[s_level];

    if (s_help) {
        if (hit(k, p, KEY_A) || hit(k, p, KEY_B) || hit(k, p, KEY_START) || hit(k, p, KEY_SELECT)) {
            s_help = 0;
            plat_sfx(SFX_BLIP);
        }
        return;
    }

    if (hit(k, p, KEY_B) && s_screen == SC_PLAY) {
        s_screen = SC_SELECT;
        return;
    }
    if (hit(k, p, KEY_START) && start_is_help()) {
        s_help = 1;
        plat_sfx(SFX_OK);
        return;
    }
    if (hit(k, p, KEY_SELECT) && select_is_help()) {
        s_help = 1;
        plat_sfx(SFX_OK);
        return;
    }

    switch (lv->mode) {
    case MD_PLOT:
        if (hit(k, p, KEY_LEFT) || ((k & KEY_LEFT) && s_repeat > 14)) {
            s_plot_x -= FX_ONE / 10;
            s_repeat = 8;
            if (s_probed) {
                probe_plot();
            }
        }
        if (hit(k, p, KEY_RIGHT) || ((k & KEY_RIGHT) && s_repeat > 14)) {
            s_plot_x += FX_ONE / 10;
            s_repeat = 8;
            if (s_probed) {
                probe_plot();
            }
        }
        if (s_plot_x < -FX_FROM_INT(1)) {
            s_plot_x = -FX_FROM_INT(1);
        }
        if (s_plot_x > FX_FROM_INT(3)) {
            s_plot_x = FX_FROM_INT(3);
        }
        if (hit(k, p, KEY_A)) {
            probe_plot();
        }
        break;
    case MD_KNOBS:
        if (hit(k, p, KEY_LEFT)) {
            s_knob_i = (s_knob_i + 2) % 3;
            plat_sfx(SFX_BLIP);
        }
        if (hit(k, p, KEY_RIGHT)) {
            s_knob_i = (s_knob_i + 1) % 3;
            plat_sfx(SFX_BLIP);
        }
        if (hit(k, p, KEY_UP) || hit(k, p, KEY_A)) {
            bump_knob(1);
        }
        if (hit(k, p, KEY_DOWN) || hit(k, p, KEY_L)) {
            bump_knob(-1);
        }
        break;
    case MD_TANH:
        if (hit(k, p, KEY_LEFT) || ((k & KEY_LEFT) && s_repeat > 10)) {
            s_tn -= FX_ONE / 10;
            s_repeat = 6;
        }
        if (hit(k, p, KEY_RIGHT) || ((k & KEY_RIGHT) && s_repeat > 10)) {
            s_tn += FX_ONE / 10;
            s_repeat = 6;
        }
        if (s_tn < -FX_FROM_INT(4)) {
            s_tn = -FX_FROM_INT(4);
        }
        if (s_tn > FX_FROM_INT(4)) {
            s_tn = FX_FROM_INT(4);
        }
        break;
    case MD_GRAPH:
        if (hit(k, p, KEY_LEFT)) {
            move_cursor(-1, 0);
        }
        if (hit(k, p, KEY_RIGHT)) {
            move_cursor(1, 0);
        }
        if (hit(k, p, KEY_UP)) {
            move_cursor(0, -1);
        }
        if (hit(k, p, KEY_DOWN)) {
            move_cursor(0, 1);
        }
        if (hit(k, p, KEY_A)) {
            if (s_phase == PH_FWD) {
                try_eval();
            } else if (s_phase == PH_BACK) {
                try_fire();
            } else {
                try_nudge(1);
            }
        }
        if (hit(k, p, KEY_R) && s_phase == PH_NUDGE) {
            try_nudge(1);
        }
        if (hit(k, p, KEY_L) && s_phase == PH_NUDGE) {
            try_nudge(-1);
        }
        if (hit(k, p, KEY_SELECT) && s_phase == PH_BACK) {
            toast("PROBE: BUMP EACH LEAF BY H");
            for (i = 0; i < s_g.count; i++) {
                if (s_g.n[i].leaf && s_g.n[i].armed) {
                    fx ng = graph_numeric_grad(&s_g, (u8)i, FX_ONE / 16);
                    if (fx_abs(ng - s_g.n[i].grad) <= FX_ONE / 4) {
                        plat_sfx(SFX_OK);
                    }
                }
            }
        }
        if (s_phase == PH_NUDGE && (hit(k, p, KEY_LEFT) || hit(k, p, KEY_RIGHT))) {
            /* already moved cursor */
        }
        if (hit(k, p, KEY_START) && s_phase == PH_NUDGE) {
            s_eta_i = (s_eta_i + 1) % 5;
            s_eta = k_etas[s_eta_i];
            toast("STEP SIZE CHANGED");
        }
        break;
    case MD_TRAIN:
        if (hit(k, p, KEY_LEFT)) {
            if (s_eta_i > 0) {
                s_eta_i--;
                s_eta = k_etas[s_eta_i];
            }
        }
        if (hit(k, p, KEY_RIGHT)) {
            if (s_eta_i < 4) {
                s_eta_i++;
                s_eta = k_etas[s_eta_i];
            }
        }
        if (hit(k, p, KEY_SELECT)) {
            s_gw1 = s_gw2 = s_gb = 0;
            s_need_zero = 0;
            s_piled = 0;
            toast("ZERO GRAD");
            plat_sfx(SFX_OK);
        }
        if (hit(k, p, KEY_START) || hit(k, p, KEY_A)) {
            do_train_step();
        }
        break;
    default:
        break;
    }
    check_win();
}

static void draw_hud(void) {
    const char *ctrls = "B LAB";
    refresh_coach();
    gfx_rect(0, 0, SCREEN_W, 20, C_NAVY);
    gfx_rect(0, 136, SCREEN_W, 24, C_NAVY);
    gfx_hline(0, 19, SCREEN_W, C_GOLD_DIM);
    gfx_hline(0, 136, SCREEN_W, C_GOLD_DIM);
    gfx_text(4, 1, k_levels[s_level].name, C_TITLE);
    gfx_text(4, 10, "GOAL", C_MUTED);
    gfx_text(40, 10, k_levels[s_level].goal, C_GOLD);
    gfx_text(4, 138, s_coach, C_GOLD);
    switch (k_levels[s_level].mode) {
    case MD_PLOT:
        ctrls = "A PROBE  PAD MOVE  ST NOTE";
        break;
    case MD_KNOBS:
        ctrls = "A/UP +  DOWN -  ST NOTE";
        break;
    case MD_TANH:
        ctrls = "PAD NUDGE N  ST NOTE";
        break;
    case MD_GRAPH:
        if (s_phase == PH_FWD) {
            ctrls = "A EVAL  PAD MOVE  ST NOTE";
        } else if (s_phase == PH_BACK) {
            ctrls = "A FIRE  SEL CHECK  ST NOTE";
        } else {
            ctrls = "A NUDGE  ST SIZE  SEL NOTE";
        }
        break;
    case MD_TRAIN:
        ctrls = "A/ST STEP  SEL ZERO  PAD ETA";
        break;
    default:
        break;
    }
    gfx_text(4, 150, ctrls, C_MUTED);
}

static void fmt_trim(fx v, char *buf) {
    char *dot;
    fx_fmt(v, buf);
    dot = buf;
    while (*dot && *dot != '.') {
        dot++;
    }
    if (*dot == '.') {
        char *p = dot;
        while (*p) {
            p++;
        }
        while (p > dot + 1 && p[-1] == '0') {
            p--;
            *p = 0;
        }
        if (p > dot && p[-1] == '.') {
            p[-1] = 0;
        }
    }
}

static void edge_ends(const Node *n, int ci, int *x0, int *y0, int *x1, int *y1) {
    const Node *ch = &s_g.n[n->child[ci]];
    int spread = 0;
    int same_row;
    if (n->nchild == 2 && n->child[0] == n->child[1]) {
        spread = ci == 0 ? -10 : 10;
    }
    same_row = n->y + 6 > ch->y && ch->y + 6 > n->y;
    if (same_row) {
        *y0 = ch->y + NODE_H / 2;
        *y1 = n->y + NODE_H / 2;
        if (ch->x + spread <= n->x) {
            *x0 = ch->x + NODE_W;
            *x1 = n->x;
        } else {
            *x0 = ch->x;
            *x1 = n->x + NODE_W;
        }
        return;
    }
    *x0 = ch->x + NODE_W / 2 + spread;
    *y0 = ch->y + NODE_H - 1;
    *x1 = n->x + NODE_W / 2 + spread;
    *y1 = n->y + 1;
}

static void factor_label(const Node *n, int ci, char *buf) {
    if (n->op == OP_ADD) {
        cpy(buf, "+1", 12);
        return;
    }
    if (n->op == OP_TANH) {
        fx gate = FX_ONE - fx_mul(n->data, n->data);
        buf[0] = '*';
        fmt_trim(gate, buf + 1);
        return;
    }
    if (n->op == OP_MUL && n->nchild == 2) {
        buf[0] = '*';
        fmt_trim(s_g.n[n->child[ci ^ 1]].data, buf + 1);
        return;
    }
    buf[0] = 0;
}

static void draw_factor_tags(int node_i, u8 col) {
    const Node *n;
    int c;
    if (node_i < 0 || node_i >= s_g.count) {
        return;
    }
    n = &s_g.n[node_i];
    if (n->op == OP_LEAF) {
        return;
    }
    for (c = 0; c < n->nchild; c++) {
        int x0, y0, x1, y1, mx, my;
        char lab[12];
        edge_ends(n, c, &x0, &y0, &x1, &y1);
        factor_label(n, c, lab);
        if (!lab[0]) {
            continue;
        }
        mx = (x0 + x1) / 2 + 3;
        my = (y0 + y1) / 2 - 8;
        if (y0 > y1 - 8 && y0 < y1 + 8) {
            int lw = gfx_text_w(lab);
            mx = (x0 + x1) / 2 - lw / 2;
            my = n->y - 10;
        }
        if (my < 22) {
            my = 22;
        }
        if (mx < 2) {
            mx = 2;
        }
        if (mx > 188) {
            mx = 188;
        }
        gfx_label(mx, my, lab, col, C_NAVY);
    }
}

static void draw_node(int i) {
    Node *n = &s_g.n[i];
    int x = n->x;
    int y = n->y;
    int sel = (i == s_cursor);
    u8 face = n->leaf ? (n->frozen ? C_FROZEN_FACE : C_LEAF_FACE) : C_FACE;
    u8 edge = C_WIRE;
    u8 tab = C_GOLD_DIM;
    if (n->leaf) {
        tab = n->frozen ? C_MUTED : C_GOLD;
    }
    if (s_flash_t && i == s_flash_i) {
        edge = C_WHITE;
    } else if (sel) {
        edge = C_GOLD;
    } else if (n->armed && n->op != OP_LEAF && !n->fired) {
        edge = ((s_frame >> 3) & 1) ? C_ORANGE : C_GOLD;
    } else if (n->fired && n->op != OP_LEAF) {
        edge = C_GRAD_DIM;
    } else if (s_phase == PH_NUDGE && n->leaf && !n->frozen) {
        if (n->grad > 0) {
            edge = C_GOOD;
        } else if (n->grad < 0) {
            edge = C_GRAD;
        }
    }
    gfx_rect(x + 2, y + 2, NODE_W, NODE_H, C_SHADOW);
    gfx_rect(x, y, NODE_W, NODE_H, face);
    gfx_rect(x, y, 4, 9, tab);
    gfx_hline(x, y, NODE_W, C_HI);
    gfx_frame(x, y, NODE_W, NODE_H, edge);
    if (sel) {
        gfx_frame(x - 1, y - 1, NODE_W + 2, NODE_H + 2, C_GOLD);
    }
    gfx_text(x + 6, y + 1, n->label, n->frozen ? C_MUTED : C_INK);
    if (n->ready) {
        gfx_fx(x + 2, y + 9, n->data, C_DATA);
    } else {
        gfx_text(x + 2, y + 9, "?", C_MUTED);
    }
    if (n->armed || n->grad) {
        gfx_fx(x + 2, y + 17, n->grad, C_GRAD);
    } else if (s_phase == PH_BACK) {
        gfx_text(x + 2, y + 17, "...", C_GRAD_DIM);
    }
}

static void draw_wires(void) {
    int i, c;
    for (i = 0; i < s_g.count; i++) {
        Node *n = &s_g.n[i];
        for (c = 0; c < n->nchild; c++) {
            int x0, y0, x1, y1;
            u8 col = C_WIRE;
            const Node *ch = &s_g.n[n->child[c]];
            edge_ends(n, c, &x0, &y0, &x1, &y1);
            if (s_flash_t && i == s_flash_i) {
                col = C_WIRE_ON;
            } else if (n->fired) {
                col = C_GRAD_DIM;
            } else if (i == s_cursor && s_phase == PH_BACK) {
                col = C_GOLD;
            } else if (ch->ready && s_phase == PH_FWD) {
                col = C_DATA_DIM;
            }
            gfx_line(x0 + 1, y0 + 1, x1 + 1, y1 + 1, C_SHADOW);
            gfx_line(x0, y0, x1, y1, col);
            if (s_spark_t > 0 && i == s_spark_i) {
                int u = 36 - s_spark_t;
                int sx = x1 + (x0 - x1) * u / 36;
                int sy = y1 + (y0 - y1) * u / 36;
                gfx_diamond(sx, sy, 2, C_WHITE);
            }
        }
    }
}

static fx formula_slope(fx x) {
    if (s_plot_kind) {
        return fx_mul(FX_FROM_INT(6), x) - FX_FROM_INT(4);
    }
    return FX_FROM_INT(2);
}

static int mapx(fx x) {
    fx t = fx_div(x + FX_FROM_INT(1), FX_FROM_INT(4));
    int s = 16 + fx_to_int(fx_mul(t, FX_FROM_INT(200)));
    if (s < 16) {
        s = 16;
    }
    if (s > 216) {
        s = 216;
    }
    return s;
}

static int mapy(fx f) {
    fx lo = s_plot_kind ? FX_FROM_INT(2) : FX_FROM_INT(-4);
    fx t = fx_div(f - lo, FX_FROM_INT(20));
    int s = 132 - fx_to_int(fx_mul(t, FX_FROM_INT(76)));
    if (s < 58) {
        s = 58;
    }
    if (s > 124) {
        s = 124;
    }
    return s;
}

static void draw_plot(void) {
    fx x;
    int px = -1, py = 0;
    gfx_text(6, 22, s_plot_kind ? "F=3X*X-4X+5" : "F=2X", C_TITLE);
    if (s_probed && !s_plot_kind) {
        gfx_text(88, 22, "DF", C_GRAD);
        gfx_fx(112, 22, s_plot_df, C_GRAD);
        gfx_text(168, 22, "H", C_GOLD);
        gfx_fx(184, 22, s_plot_h, C_GOLD);
    } else if (s_probed) {
        gfx_text(128, 22, "6X-4", C_GOLD);
        gfx_fx(176, 22, formula_slope(s_plot_x), C_GOLD);
    }
    gfx_text(6, 34, "X", C_INK);
    gfx_fx(20, 34, s_plot_x, C_GOLD);
    gfx_text(72, 34, "F", C_INK);
    gfx_fx(86, 34, f_of(s_plot_x), C_DATA);
    if (s_probed) {
        gfx_text(148, 34, "S", C_GRAD);
        gfx_fx(164, 34, s_plot_slope, C_GRAD);
    }
    gfx_rect(16, 58, 208, 68, C_NAVY);
    gfx_frame(16, 58, 208, 68, C_WIRE);
    gfx_hline(16, 124, 208, C_PANEL);
    gfx_vline(16, 58, 66, C_PANEL);
    if (!s_plot_kind) {
        gfx_hline(17, mapy(0), 206, C_GRID);
    }
    for (x = -FX_FROM_INT(1); x <= FX_FROM_INT(3); x += FX_ONE / 16) {
        int sx = mapx(x);
        int sy = mapy(f_of(x));
        if (px >= 0) {
            gfx_line(px, py, sx, sy, C_PLOT_DIM);
            gfx_line(px, py - 1, sx, sy - 1, C_PLOT);
        }
        px = sx;
        py = sy;
    }
    {
        int sx = mapx(s_plot_x);
        int sy = mapy(f_of(s_plot_x));
        if (s_probed) {
            fx span = FX_ONE;
            int dir = s_plot_x > FX_FROM_INT(2) ? -1 : 1;
            fx x2 = s_plot_x + dir * span;
            int x1 = mapx(x2);
            int y1 = mapy(f_of(x2));
            gfx_line(sx, sy, x1, sy, C_GOLD);
            gfx_line(x1, sy, x1, y1, C_GRAD);
            gfx_line(sx, sy, x1, y1, C_WHITE);
        }
        gfx_diamond(sx, sy, 3, C_MARK);
    }
}

static int meter_x(fx d) {
    fx t = fx_div(d + FX_FROM_INT(8), FX_FROM_INT(20));
    int px = 16 + fx_to_int(fx_mul(t, FX_FROM_INT(208)));
    if (px < 16) {
        px = 16;
    }
    if (px > 222) {
        px = 222;
    }
    return px;
}

static void draw_knobs(void) {
    const char *names[3] = { "A", "B", "C" };
    const char *part[3] = { "DD/DA=B", "DD/DB=A", "DD/DC=1" };
    fx d = knob_d();
    int i;
    int zero = meter_x(0);
    int mark = meter_x(d);
    gfx_text(8, 22, "D=A*B+C", C_TITLE);
    gfx_fx(80, 22, d, d <= 0 ? C_GOOD : C_DATA);
    if (s_probed) {
        gfx_text(144, 22, "S", C_GRAD);
        gfx_fx(160, 22, s_knob_slope, C_GRAD);
    }
    gfx_rect(16, 36, zero - 16, 8, C_DATA_DIM);
    gfx_rect(zero, 36, 224 - zero, 8, C_PANEL);
    gfx_frame(16, 36, 208, 8, C_WIRE);
    gfx_vline(zero, 33, 14, C_GOLD);
    gfx_diamond(mark, 39, 3, d <= 0 ? C_GOOD : C_MARK);
    gfx_text(zero - 4, 46, "0", C_GOLD);
    for (i = 0; i < 3; i++) {
        int x = 8 + i * 78;
        int on = i == s_knob_i;
        gfx_panel(x, 60, 72, 70, on ? C_BOX_ON : C_BOX);
        if (on) {
            gfx_frame(x, 60, 72, 70, C_GOLD);
        }
        gfx_text(x + 8, 66, names[i], C_TITLE);
        gfx_fx(x + 8, 80, s_knob[i], C_DATA);
        if (on) {
            gfx_text(x + 4, 96, part[i], C_GOLD);
        }
    }
}

static void draw_tanh(void) {
    fx o = fx_tanh(s_tn);
    fx gate = FX_ONE - fx_mul(o, o);
    int i;
    int bar;
    gfx_text(6, 22, "O=TANH(N)", C_TITLE);
    gfx_text(88, 22, "N", C_INK);
    gfx_fx(104, 22, s_tn, C_GOLD);
    gfx_text(160, 22, "O", C_DATA);
    gfx_fx(176, 22, o, C_DATA);
    gfx_text(6, 34, "GATE", C_GATE);
    gfx_fx(48, 34, gate, C_GATE);
    gfx_text(112, 34, "WANT 0.50", s_tstage ? C_GOLD : C_MUTED);
    gfx_rect(16, 46, 208, 10, C_PANEL);
    bar = fx_to_int(fx_mul(gate, FX_FROM_INT(208)));
    if (bar < 0) {
        bar = 0;
    }
    if (bar > 208) {
        bar = 208;
    }
    gfx_rect(16, 46, bar, 10, C_GATE);
    gfx_frame(16, 46, 208, 10, C_WIRE);
    {
        int half = 16 + 104;
        gfx_vline(half, 44, 14, C_GOLD);
    }
    gfx_rect(16, 64, 208, 66, C_NAVY);
    gfx_frame(16, 64, 208, 66, C_WIRE);
    gfx_hline(16, 128, 208, C_PANEL);
    for (i = 0; i <= 206; i++) {
        fx nx = -FX_FROM_INT(4) + fx_div(FX_FROM_INT(i) * 8, FX_FROM_INT(206));
        fx oy = fx_tanh(nx);
        fx gy = FX_ONE - fx_mul(oy, oy);
        int sy = 128 - fx_to_int(fx_mul(oy + FX_ONE, FX_FROM_INT(30)));
        int gyx = 128 - fx_to_int(fx_mul(gy, FX_FROM_INT(60)));
        gfx_plot(17 + i, sy, C_PLOT);
        gfx_plot(17 + i, sy - 1, C_PLOT);
        gfx_plot(17 + i, gyx, C_GATE);
    }
    {
        int sx = 17 + fx_to_int(fx_div(s_tn + FX_FROM_INT(4), FX_FROM_INT(8)) * 206);
        int sy = 128 - fx_to_int(fx_mul(o + FX_ONE, FX_FROM_INT(30)));
        if (sx < 17) {
            sx = 17;
        }
        if (sx > 222) {
            sx = 222;
        }
        gfx_vline(sx, 66, 60, C_GOLD_DIM);
        gfx_diamond(sx, sy, 3, C_MARK);
    }
}

static int fit_x(fx v) {
    fx t = fx_div(v + (FX_FROM_INT(1) + FX_HALF), FX_FROM_INT(3));
    int x = 108 + fx_to_int(fx_mul(t, FX_FROM_INT(120)));
    if (x < 108) {
        x = 108;
    }
    if (x > 228) {
        x = 228;
    }
    return x;
}

static void draw_train(void) {
    const char *beats[4] = { "FWD", "ZERO", "BACK", "STEP" };
    int hot = 3;
    int i;
    char num[8];
    int p = 0;
    int nsteps = s_steps;
    if (s_piled || s_need_zero) {
        hot = 1;
    }
    if (s_beat_t > 0 && !s_piled) {
        int u = 28 - s_beat_t;
        hot = u < 10 ? 0 : (u < 18 ? 2 : 3);
    }
    gfx_text(4, 22, "LOSS", C_GRAD);
    gfx_fx(40, 22, s_loss, s_piled ? C_BAD : C_GRAD);
    gfx_text(104, 22, "ETA", C_GOLD);
    gfx_fx(132, 22, s_eta, C_GOLD);
    if (nsteps == 0) {
        num[p++] = '0';
    } else {
        char tmp[8];
        int t = 0;
        while (nsteps && t < 6) {
            tmp[t++] = (char)('0' + (nsteps % 10));
            nsteps /= 10;
        }
        while (t) {
            num[p++] = tmp[--t];
        }
    }
    num[p] = 0;
    gfx_text(188, 22, "#", C_MUTED);
    gfx_text(200, 22, num, C_INK);
    for (i = 0; i < 4; i++) {
        int x = 4 + i * 58;
        int on = i == hot;
        u8 face = C_BOX;
        if (on && i == 1 && (s_piled || s_need_zero)) {
            face = C_BAD;
        } else if (on) {
            face = C_BOX_ON;
        }
        gfx_panel(x, 34, 54, 14, face);
        gfx_text(x + (i == 0 ? 15 : 11), 37, beats[i], on ? C_WHITE : C_MUTED);
    }
    gfx_text(4, 52, "W1", C_INK);
    gfx_fx(24, 52, s_w1, C_DATA);
    gfx_text(80, 52, "W2", C_INK);
    gfx_fx(100, 52, s_w2, C_DATA);
    gfx_text(156, 52, "B", C_INK);
    gfx_fx(172, 52, s_b, C_DATA);
    if (s_piled) {
        gfx_text(4, 62, "GRADS STILL STACKED", C_BAD);
    }
    for (i = 0; i < 4; i++) {
        int y = 74 + i * 10;
        int xt = fit_x(k_ys[i]);
        int xp = fit_x(s_pred[i]);
        gfx_fx(2, y, k_xs[i][0], C_MUTED);
        gfx_fx(46, y, k_xs[i][1], C_MUTED);
        gfx_hline(108, y + 4, 120, C_PANEL);
        gfx_vline(xt, y + 1, 7, C_GOLD);
        gfx_diamond(xp, y + 4, 2, C_DATA);
    }
    gfx_rect(8, 116, 224, 16, C_PANEL);
    gfx_frame(8, 116, 224, 16, C_WIRE);
    if (s_hist_n > 0) {
        fx peak = FX_ONE;
        int i2;
        for (i2 = 0; i2 < s_hist_n; i2++) {
            if (s_hist[i2] > peak) {
                peak = s_hist[i2];
            }
        }
        for (i2 = 1; i2 < s_hist_n; i2++) {
            int x0 = 12 + (i2 - 1) * 210 / (s_hist_n > 1 ? s_hist_n : 1);
            int x1 = 12 + i2 * 210 / (s_hist_n > 1 ? s_hist_n : 1);
            int y0 = 130 - fx_to_int(fx_mul(fx_div(s_hist[i2 - 1], peak), FX_FROM_INT(12)));
            int y1 = 130 - fx_to_int(fx_mul(fx_div(s_hist[i2], peak), FX_FROM_INT(12)));
            gfx_line(x0, y0, x1, y1, s_piled ? C_BAD : C_GRAD);
        }
        if (s_hist_n == 1) {
            int y = 130 - fx_to_int(fx_mul(fx_div(s_hist[0], peak), FX_FROM_INT(12)));
            gfx_diamond(16, y, 2, C_GRAD);
        }
    }
}

static void draw_play(void) {
    draw_hud();
    switch (k_levels[s_level].mode) {
    case MD_PLOT:
        draw_plot();
        break;
    case MD_KNOBS:
        draw_knobs();
        break;
    case MD_TANH:
        draw_tanh();
        break;
    case MD_GRAPH:
        draw_wires();
        {
            int i;
            for (i = 0; i < s_g.count; i++) {
                draw_node(i);
            }
        }
        if (s_phase == PH_BACK && s_g.n[s_cursor].op != OP_LEAF) {
            draw_factor_tags(s_cursor, C_GOLD);
        }
        if (s_spark_t > 0) {
            draw_factor_tags(s_spark_i, C_WHITE);
        }
        break;
    case MD_TRAIN:
        draw_train();
        break;
    default:
        break;
    }
    if (s_help) {
        const Level *lv = &k_levels[s_level];
        int i;
        gfx_panel(10, 22, 220, 112, C_NAVY);
        gfx_frame(10, 22, 220, 112, C_GOLD);
        gfx_center(28, "WHY THIS LAB", C_MUTED);
        gfx_center(40, lv->why, C_GOLD);
        for (i = 0; i < 4; i++) {
            gfx_center(56 + i * 12, lv->line[i], C_INK);
        }
        gfx_center(116, "A CLOSES", C_MUTED);
    }
}

static void draw_title(void) {
    int xs[3] = { 86, 120, 154 };
    const char *glyph = "+*L";
    int y = 90;
    int i;
    char one[2];
    gfx_center(22, "MICROGRAD", C_TITLE);
    gfx_center(38, "ZERO TO HERO", C_GOLD);
    gfx_center(54, "NUDGE. FIRE. TRAIN.", C_INK);
    gfx_center(68, "A LAB FOR BACKPROP", C_MUTED);
    for (i = 0; i < 2; i++) {
        gfx_line(xs[i] + 18, y + 7, xs[i + 1], y + 7, C_WIRE);
    }
    one[1] = 0;
    for (i = 0; i < 3; i++) {
        one[0] = glyph[i];
        gfx_panel(xs[i], y, 20, 16, i == 2 ? C_BOX_ON : C_FACE);
        gfx_frame(xs[i], y, 20, 16, i == 2 && ((s_frame >> 3) & 1) ? C_ORANGE : C_GOLD);
        gfx_text(xs[i] + 6, y + 4, one, C_INK);
    }
    {
        int span = xs[2] - xs[0];
        int p = (s_frame * 2) % (span + 12);
        int sx = xs[2] + 6 - p;
        if (sx >= xs[0] && sx <= xs[2] + 8) {
            gfx_diamond(sx, y + 7, 2, C_GRAD);
        }
    }
    gfx_center(114, "PRESS START", (s_frame & 32) ? C_WHITE : C_MUTED);
    gfx_center(132, "IN A LAB, ST OPENS THE NOTE", C_MUTED);
}

static void draw_select(void) {
    int i;
    gfx_text(8, 2, "LABS", C_TITLE);
    for (i = 0; i < LV_COUNT; i++) {
        int y = 14 + i * 10;
        int on = i == s_sel;
        u8 col = on ? C_GOLD : (unlocked(i) ? C_INK : C_MUTED);
        if (on) {
            gfx_rect(4, y - 1, 232, 10, C_PANEL);
            gfx_rect(4, y - 1, 3, 10, unlocked(i) ? C_GOLD : C_MUTED);
        }
        gfx_text(12, y, k_levels[i].name, col);
        if (!unlocked(i)) {
            gfx_text(196, y, "LOCK", C_MUTED);
        }
        if (s_cleared & (1u << i)) {
            gfx_text(216, y, "*", C_GOOD);
        }
    }
    gfx_hline(12, 138, 216, C_GOLD_DIM);
    gfx_center(146, k_levels[s_sel].why, C_GOLD);
}

static void draw_brief(void) {
    const Level *lv = &k_levels[s_level];
    int i;
    gfx_center(10, lv->name, C_TITLE);
    gfx_center(24, lv->why, C_GOLD);
    for (i = 0; i < 4; i++) {
        gfx_center(42 + i * 12, lv->line[i], C_INK);
    }
    if (lv->mode == MD_GRAPH) {
        gfx_text(20, 92, "VALUE", C_DATA);
        gfx_text(80, 92, "GRAD", C_GRAD);
        gfx_text(128, 92, "ORANGE = FIRE", C_ORANGE);
    }
    gfx_center(108, "GOAL", C_MUTED);
    gfx_center(120, lv->goal, C_DATA);
    gfx_center(140, "A GO   ST NOTE IN LAB", C_GOLD);
}

static void draw_clear(void) {
    int i;
    for (i = 0; i < 8; i++) {
        int x = 18 + i * 28 + ((s_frame / 2 + i * 5) & 7);
        gfx_diamond(x, 12, 2, (i & 1) ? C_GOLD : C_DATA);
    }
    gfx_center(28, "MODULE STABLE", C_GOOD);
    gfx_center(46, k_levels[s_level].name, C_TITLE);
    gfx_center(64, k_levels[s_level].win, C_GOLD);
    gfx_center(84, k_levels[s_level].payoff, C_INK);
    gfx_center(104, k_levels[s_level].why, C_MUTED);
    gfx_center(128, "PRESS A", (s_frame & 16) ? C_WHITE : C_GOLD);
}

static void draw_end(void) {
    gfx_center(24, "THAT IS ALL OF IT", C_TITLE);
    gfx_center(48, "A NET IS AN EXPRESSION.", C_INK);
    gfx_center(62, "TRAINING IS NUDGING", C_INK);
    gfx_center(76, "WEIGHTS AGAINST THE GRAD.", C_INK);
    gfx_center(100, "EVERYTHING ELSE", C_MUTED);
    gfx_center(114, "IS EFFICIENCY.", C_MUTED);
    gfx_center(138, "PRESS START", C_GOLD);
}

void game_init(void) {
    gfx_init_pal();
    s_screen = SC_TITLE;
    s_level = 0;
    s_sel = 0;
    s_unlocked = 1;
    s_cleared = 0;
    s_frame = 0;
}

void game_update(u16 keys, u16 prev) {
    s_frame++;
    if (s_toast_t > 0) {
        s_toast_t--;
    }
    if (s_flash_t > 0) {
        s_flash_t--;
    }
    if (s_spark_t > 0) {
        s_spark_t--;
    }
    if (s_beat_t > 0) {
        s_beat_t--;
    }
    if ((keys & (KEY_LEFT | KEY_RIGHT | KEY_UP | KEY_DOWN)) == 0) {
        s_repeat = 0;
    } else {
        s_repeat++;
    }

    if (s_screen == SC_TITLE) {
        if (hit(keys, prev, KEY_START) || hit(keys, prev, KEY_A)) {
            s_screen = SC_SELECT;
            plat_sfx(SFX_OK);
        }
        if ((keys & (KEY_L | KEY_R | KEY_SELECT)) == (KEY_L | KEY_R | KEY_SELECT)) {
            s_unlocked = 0xFFFF;
            toast("ALL LABS OPEN");
        }
        return;
    }
    if (s_screen == SC_SELECT) {
        if (hit(keys, prev, KEY_UP) && s_sel > 0) {
            s_sel--;
            plat_sfx(SFX_BLIP);
        }
        if (hit(keys, prev, KEY_DOWN) && s_sel < LV_COUNT - 1) {
            s_sel++;
            plat_sfx(SFX_BLIP);
        }
        if (hit(keys, prev, KEY_B)) {
            s_screen = SC_TITLE;
        }
        if (hit(keys, prev, KEY_A) || hit(keys, prev, KEY_START)) {
            if (unlocked(s_sel)) {
                load_level(s_sel);
                s_screen = SC_BRIEF;
                plat_sfx(SFX_OK);
            } else {
                plat_sfx(SFX_BAD);
                toast("CLEAR THE LAST LAB FIRST");
            }
        }
        return;
    }
    if (s_screen == SC_BRIEF) {
        if (hit(keys, prev, KEY_A) || hit(keys, prev, KEY_START)) {
            s_screen = SC_PLAY;
        }
        if (hit(keys, prev, KEY_B)) {
            s_screen = SC_SELECT;
        }
        return;
    }
    if (s_screen == SC_CLEAR) {
        if (hit(keys, prev, KEY_A) || hit(keys, prev, KEY_START)) {
            if (s_level == LV_TRAIN) {
                s_screen = SC_END;
            } else {
                s_sel = s_level + 1;
                if (s_sel >= LV_COUNT) {
                    s_sel = LV_COUNT - 1;
                }
                s_screen = SC_SELECT;
            }
        }
        return;
    }
    if (s_screen == SC_END) {
        if (hit(keys, prev, KEY_START) || hit(keys, prev, KEY_A)) {
            s_screen = SC_TITLE;
        }
        return;
    }
    if (s_screen == SC_PLAY) {
        update_play(keys, prev);
    }
}

void game_draw(void) {
    gfx_sky();
    if (s_screen == SC_PLAY && !s_help) {
        gfx_grid(8, 24, 224, 108);
    }
    switch (s_screen) {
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
        draw_play();
        break;
    case SC_CLEAR:
        draw_clear();
        break;
    case SC_END:
        draw_end();
        break;
    default:
        break;
    }
}

#ifdef HOST
int game_screen(void) { return s_screen; }
void game_unlock_all(void) { s_unlocked = 0xFFFF; }
void game_goto_level(int id) {
    load_level(id);
    s_screen = SC_PLAY;
}
int game_level_cleared(int id) { return (s_cleared & (1u << id)) != 0; }

static int approx(fx a, fx b, fx tol) { return fx_abs(a - b) <= tol; }

int game_host_test(void) {
    int fails = 0;
    Graph g;
    u8 a, b, c, e, d, f, l;
    g.count = 0;
    /* We test through the public graph API with a local graph. */
    {
        /* rebuild famous on s_g via load */
        load_level(LV_CHAIN);
        graph_forward_all(&s_g);
        if (!approx(s_g.n[s_g.out].data, -FX_FROM_INT(8), FX_ONE / 8)) {
            fails++;
        }
        graph_backward_all(&s_g);
        /* leaves: a=0,b=1,c=3,f=5 typically but we search by label */
        {
            int i;
            fx ag = 0, bg = 0, cg = 0, fg = 0;
            for (i = 0; i < s_g.count; i++) {
                if (s_g.n[i].label[0] == 'A' && s_g.n[i].label[1] == 0) {
                    ag = s_g.n[i].grad;
                }
                if (s_g.n[i].label[0] == 'B' && s_g.n[i].label[1] == 0) {
                    bg = s_g.n[i].grad;
                }
                if (s_g.n[i].label[0] == 'C' && s_g.n[i].label[1] == 0) {
                    cg = s_g.n[i].grad;
                }
                if (s_g.n[i].label[0] == 'F' && s_g.n[i].label[1] == 0) {
                    fg = s_g.n[i].grad;
                }
            }
            if (!approx(ag, FX_FROM_INT(6), FX_ONE / 4)) {
                fails++;
            }
            if (!approx(bg, FX_FROM_INT(-4), FX_ONE / 4)) {
                fails++;
            }
            if (!approx(cg, FX_FROM_INT(-2), FX_ONE / 4)) {
                fails++;
            }
            if (!approx(fg, FX_FROM_INT(4), FX_ONE / 4)) {
                fails++;
            }
        }
    }
    load_level(LV_TWICE);
    graph_backward_all(&s_g);
    if (!approx(s_g.n[0].grad, FX_FROM_INT(2), FX_ONE / 8)) {
        fails++;
    }
    load_level(LV_NEURON);
    graph_backward_all(&s_g);
    {
        int i;
        fx w2g = FX_ONE, w1g = 0, bgv = 0;
        for (i = 0; i < s_g.count; i++) {
            if (s_g.n[i].label[0] == 'W' && s_g.n[i].label[1] == '2') {
                w2g = s_g.n[i].grad;
            }
            if (s_g.n[i].label[0] == 'W' && s_g.n[i].label[1] == '1') {
                w1g = s_g.n[i].grad;
            }
            if (s_g.n[i].label[0] == 'B' && s_g.n[i].label[1] == 0) {
                bgv = s_g.n[i].grad;
            }
        }
        if (!approx(w2g, 0, FX_ONE / 5)) {
            fails++;
        }
        if (!approx(w1g, FX_ONE, FX_ONE / 3)) {
            fails++;
        }
        if (!approx(bgv, FX_HALF, FX_ONE / 4)) {
            fails++;
        }
    }
    (void)a;
    (void)b;
    (void)c;
    (void)e;
    (void)d;
    (void)f;
    (void)l;
    (void)g;
    return fails;
}
#endif
