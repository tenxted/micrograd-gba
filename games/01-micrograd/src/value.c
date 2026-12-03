#include "value.h"
#include "fx.h"
#include "tanh_lut.h"

static fx lut_pick(const s32 *lut, fx x) {
    fx span;
    fx t;
    s32 idx_fx;
    int i;
    fx frac;
    fx a;
    fx b;
    if (x <= TANH_LUT_LO) {
        return lut[0];
    }
    if (x >= TANH_LUT_HI) {
        return lut[TANH_LUT_N - 1];
    }
    span = TANH_LUT_HI - TANH_LUT_LO;
    t = fx_div(x - TANH_LUT_LO, span);
    if (t < 0) {
        t = 0;
    }
    if (t > FX_ONE) {
        t = FX_ONE;
    }
    idx_fx = t * (TANH_LUT_N - 1);
    i = (int)(idx_fx >> FX_SHIFT);
    if (i >= TANH_LUT_N - 1) {
        return lut[TANH_LUT_N - 1];
    }
    frac = idx_fx & (FX_ONE - 1);
    a = lut[i];
    b = lut[i + 1];
    return a + fx_mul(b - a, frac);
}

fx fx_tanh(fx x) { return lut_pick(tanh_lut, x); }

fx fx_dtanh(fx x) { return lut_pick(dtanh_lut, x); }

void net_clear(Net *g) {
    int i;
    g->count = 0;
    g->norder = 0;
    g->ns = 0;
    g->in0 = g->in1 = g->tgt = g->pred = g->loss = NET_NONE;
    g->zero_grad = 1;
    g->two_d = 0;
    g->lr = FX_ONE / 10;
    g->loss_now = 0;
    g->hist_n = 0;
    g->epoch = 0;
    g->boom = 0;
    for (i = 0; i < MAX_NODES; i++) {
        g->order[i] = 0;
        g->back[i] = 0;
    }
}

int net_add(Net *g, u8 op, fx data, int locked, int x, int y, const char *name) {
    Node *n;
    int i;
    int id;
    if (g->count >= MAX_NODES) {
        return -1;
    }
    id = g->count++;
    n = &g->n[id];
    n->data = data;
    n->grad = 0;
    n->preset_n = 1;
    n->preset_i = 0;
    n->preset[0] = data;
    n->parent[0] = n->parent[1] = -1;
    n->nparent = 0;
    n->op = op;
    n->accum = 1;
    n->locked = locked ? 1 : 0;
    n->faults = 0;
    n->patch = PATCH_NONE;
    n->x = (u8)x;
    n->y = (u8)y;
    for (i = 0; i < 3; i++) {
        n->name[i] = name[i] ? name[i] : 0;
        if (!name[i]) {
            break;
        }
    }
    n->name[3] = 0;
    return id;
}

void net_parents(Net *g, int id, int p0, int p1) {
    Node *n = &g->n[id];
    n->parent[0] = (s8)p0;
    n->parent[1] = (s8)p1;
    n->nparent = p1 < 0 ? 1 : 2;
}

void net_presets(Net *g, int id, const fx *v, int n, int which) {
    Node *nd = &g->n[id];
    int i;
    if (n > 4) {
        n = 4;
    }
    nd->preset_n = (u8)n;
    for (i = 0; i < n; i++) {
        nd->preset[i] = v[i];
    }
    if (which < 0) {
        which = 0;
    }
    if (which >= n) {
        which = n - 1;
    }
    nd->preset_i = (u8)which;
    nd->data = v[which];
    nd->patch = (u8)(nd->patch | PATCH_PRESET);
}

void net_sample(Net *g, fx x0, fx x1, fx y) {
    Sample *s;
    if (g->ns >= MAX_SAMPLES) {
        return;
    }
    s = &g->sample[g->ns++];
    s->x0 = x0;
    s->x1 = x1;
    s->y = y;
}

void net_mark_io(Net *g, int in0, int in1, int tgt, int pred, int loss) {
    g->in0 = (u8)in0;
    g->in1 = (u8)in1;
    g->tgt = (u8)tgt;
    g->pred = (u8)pred;
    g->loss = (u8)loss;
    g->two_d = in1 != NET_NONE;
}

static int indeg_of(const Net *g, int id) {
    const Node *n = &g->n[id];
    int c = 0;
    int i;
    for (i = 0; i < n->nparent; i++) {
        if (n->parent[i] >= 0) {
            c++;
        }
    }
    return c;
}

void net_build_order(Net *g) {
    u8 indeg[MAX_NODES];
    u8 queue[MAX_NODES];
    int qh = 0;
    int qt = 0;
    int i;
    int k;
    for (i = 0; i < g->count; i++) {
        indeg[i] = (u8)indeg_of(g, i);
        if (indeg[i] == 0) {
            queue[qt++] = (u8)i;
        }
    }
    g->norder = 0;
    while (qh < qt && g->norder < g->count) {
        int u = queue[qh++];
        g->order[g->norder++] = (u8)u;
        for (i = 0; i < g->count; i++) {
            Node *n = &g->n[i];
            for (k = 0; k < n->nparent; k++) {
                if (n->parent[k] == u) {
                    if (indeg[i] > 0) {
                        indeg[i]--;
                    }
                    if (indeg[i] == 0) {
                        queue[qt++] = (u8)i;
                    }
                }
            }
        }
    }
    for (i = 0; i < g->norder; i++) {
        g->back[i] = g->order[g->norder - 1 - i];
    }
}

static void load_sample(Net *g, const Sample *s) {
    if (g->in0 != NET_NONE) {
        g->n[g->in0].data = s->x0;
    }
    if (g->in1 != NET_NONE) {
        g->n[g->in1].data = s->x1;
    }
    if (g->tgt != NET_NONE) {
        g->n[g->tgt].data = s->y;
    }
}

static void forward_node(Net *g, int id) {
    Node *n = &g->n[id];
    Node *a;
    Node *b;
    fx d;
    if (n->nparent == 0) {
        return;
    }
    a = &g->n[n->parent[0]];
    b = n->nparent > 1 ? &g->n[n->parent[1]] : 0;
    switch (n->op) {
    case OP_ADD:
        n->data = a->data + b->data;
        break;
    case OP_SUB:
        n->data = a->data - (b ? b->data : 0);
        break;
    case OP_MUL:
        n->data = fx_mul(a->data, b ? b->data : 0);
        break;
    case OP_TANH:
        n->data = fx_tanh(a->data);
        break;
    case OP_RELU:
        n->data = a->data > 0 ? a->data : 0;
        break;
    case OP_MSE:
        d = a->data - (b ? b->data : 0);
        n->data = fx_mul(d, d);
        break;
    default:
        break;
    }
}

static void forward_all(Net *g) {
    int i;
    for (i = 0; i < g->norder; i++) {
        forward_node(g, g->order[i]);
    }
}

static void add_grad(Node *p, fx delta) {
    if (p->accum) {
        p->grad += delta;
    } else {
        p->grad = delta;
    }
}

static void backward_node(Net *g, int id) {
    Node *n = &g->n[id];
    Node *a;
    Node *b;
    fx local0 = 0;
    fx local1 = 0;
    if (n->nparent == 0 || n->grad == 0) {
        return;
    }
    a = &g->n[n->parent[0]];
    b = n->nparent > 1 ? &g->n[n->parent[1]] : 0;
    switch (n->op) {
    case OP_ADD:
        local0 = FX_ONE;
        local1 = FX_ONE;
        break;
    case OP_SUB:
        local0 = FX_ONE;
        local1 = -FX_ONE;
        break;
    case OP_MUL:
        local0 = b ? b->data : 0;
        local1 = a->data;
        break;
    case OP_TANH:
        local0 = fx_dtanh(a->data);
        break;
    case OP_RELU:
        local0 = a->data > 0 ? FX_ONE : 0;
        break;
    case OP_MSE:
        local0 = fx_mul(FX_FROM_INT(2), a->data - (b ? b->data : 0));
        local1 = -local0;
        break;
    default:
        break;
    }
    add_grad(a, fx_mul(n->grad, local0));
    if (b) {
        add_grad(b, fx_mul(n->grad, local1));
    }
}

static void backward_all(Net *g) {
    int i;
    g->n[g->loss].grad = FX_ONE;
    for (i = 0; i < g->norder; i++) {
        backward_node(g, g->back[i]);
    }
}

static int fan_in(const Net *g, int id) {
    int i;
    int k;
    int c = 0;
    for (i = 0; i < g->count; i++) {
        const Node *n = &g->n[i];
        for (k = 0; k < n->nparent; k++) {
            if (n->parent[k] == id) {
                c++;
            }
        }
    }
    return c;
}

void net_faults(Net *g) {
    int i;
    g->boom = 0;
    for (i = 0; i < g->count; i++) {
        Node *n = &g->n[i];
        n->faults = 0;
        if (n->op == OP_TANH && fx_abs(n->data) > (FX_ONE - FX_ONE / 12)) {
            n->faults = (u8)(n->faults | FAULT_SAT);
        }
        if (n->op == OP_RELU && n->nparent && g->n[n->parent[0]].data <= 0) {
            n->faults = (u8)(n->faults | FAULT_DEAD);
        }
        if (n->op == OP_MUL && n->nparent > 1 && g->n[n->parent[1]].data == 0 &&
            g->n[n->parent[1]].op == OP_CONST) {
            n->faults = (u8)(n->faults | FAULT_DEAD);
        }
        if (!n->accum && fan_in(g, i) >= 2) {
            n->faults = (u8)(n->faults | FAULT_DROP);
        }
        if (n->op == OP_PARAM && (fx_abs(n->data) > FX_FROM_INT(8) || fx_abs(n->grad) > FX_FROM_INT(12))) {
            n->faults = (u8)(n->faults | FAULT_BOOM);
            g->boom = 1;
        }
        if (n->op == OP_PARAM && n->grad == 0 && g->loss_now > FX_ONE / 10 && g->epoch > 2) {
            n->faults = (u8)(n->faults | FAULT_STALE);
        }
    }
}

void net_epoch(Net *g) {
    int s;
    int i;
    fx sum = 0;
    fx carried[MAX_NODES];
    if (g->ns == 0 || g->loss == NET_NONE) {
        return;
    }
    /* Each sample gets a fresh backward so the chain rule sees that sample's
       activations. Parameter grads are what carry across the batch, and across
       epochs when zero_grad is off. */
    for (i = 0; i < g->count; i++) {
        carried[i] = (!g->zero_grad && g->n[i].op == OP_PARAM) ? g->n[i].grad : 0;
    }
    for (s = 0; s < g->ns; s++) {
        for (i = 0; i < g->count; i++) {
            g->n[i].grad = 0;
        }
        load_sample(g, &g->sample[s]);
        forward_all(g);
        sum += g->n[g->loss].data;
        backward_all(g);
        for (i = 0; i < g->count; i++) {
            if (g->n[i].op == OP_PARAM) {
                carried[i] += g->n[i].grad;
            }
        }
    }
    g->loss_now = fx_div(sum, FX_FROM_INT(g->ns));
    for (i = 0; i < g->count; i++) {
        Node *n = &g->n[i];
        if (n->op == OP_PARAM) {
            n->grad = carried[i];
            n->data -= fx_mul(g->lr, n->grad);
            if (n->data > FX_FROM_INT(12)) {
                n->data = FX_FROM_INT(12);
            }
            if (n->data < -FX_FROM_INT(12)) {
                n->data = -FX_FROM_INT(12);
            }
        }
    }
    if (g->hist_n < MAX_HIST) {
        g->hist[g->hist_n++] = g->loss_now;
    } else {
        for (i = 1; i < MAX_HIST; i++) {
            g->hist[i - 1] = g->hist[i];
        }
        g->hist[MAX_HIST - 1] = g->loss_now;
    }
    g->epoch++;
    net_faults(g);
}

fx net_peek(Net *g, fx x0, fx x1) {
    fx saved[MAX_NODES];
    int i;
    fx out;
    Sample s;
    for (i = 0; i < g->count; i++) {
        saved[i] = g->n[i].data;
    }
    s.x0 = x0;
    s.x1 = x1;
    s.y = 0;
    load_sample(g, &s);
    forward_all(g);
    out = g->pred != NET_NONE ? g->n[g->pred].data : 0;
    for (i = 0; i < g->count; i++) {
        g->n[i].data = saved[i];
    }
    return out;
}

int net_back_ok(const Net *g) {
    int seen[MAX_NODES];
    int i;
    int k;
    for (i = 0; i < g->count; i++) {
        seen[i] = 0;
    }
    for (i = 0; i < g->norder; i++) {
        int id = g->back[i];
        const Node *n = &g->n[id];
        seen[id] = 1;
        for (k = 0; k < g->count; k++) {
            const Node *c = &g->n[k];
            int p;
            if (seen[k]) {
                continue;
            }
            for (p = 0; p < c->nparent; p++) {
                if (c->parent[p] == id) {
                    return 0;
                }
            }
        }
        (void)n;
    }
    return 1;
}
