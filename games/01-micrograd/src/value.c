#include "value.h"
#include "fx.h"
#include "tanh_lut.h"

fx fx_tanh(fx x) {
    if (x <= TANH_LUT_LO) {
        return -FX_ONE;
    }
    if (x >= TANH_LUT_HI) {
        return FX_ONE;
    }
    fx span = TANH_LUT_HI - TANH_LUT_LO;
    fx t = fx_div(x - TANH_LUT_LO, span);
    if (t < 0) {
        t = 0;
    }
    if (t > FX_ONE) {
        t = FX_ONE;
    }
    s32 idx_fx = t * (TANH_LUT_N - 1);
    int i = (int)(idx_fx >> FX_SHIFT);
    if (i >= TANH_LUT_N - 1) {
        return tanh_lut[TANH_LUT_N - 1];
    }
    fx frac = idx_fx & (FX_ONE - 1);
    fx a = tanh_lut[i];
    fx b = tanh_lut[i + 1];
    return a + fx_mul(b - a, frac);
}

static void eval_op(Graph *g, Node *n) {
    Node *a = &g->n[n->child[0]];
    Node *b = n->nchild > 1 ? &g->n[n->child[1]] : 0;
    switch (n->op) {
    case OP_LEAF:
        break;
    case OP_ADD:
        n->data = a->data + b->data;
        break;
    case OP_MUL:
        n->data = fx_mul(a->data, b->data);
        break;
    case OP_TANH:
        n->data = fx_tanh(a->data);
        break;
    }
}

void graph_reset_runtime(Graph *g) {
    u8 i;
    for (i = 0; i < g->count; i++) {
        Node *n = &g->n[i];
        n->grad = 0;
        n->fired = 0;
        n->armed = 0;
        if (n->op == OP_LEAF) {
            n->ready = 1;
        } else {
            n->ready = 0;
            n->data = 0;
        }
    }
}

void graph_forward_all(Graph *g) {
    u8 i;
    for (i = 0; i < g->count; i++) {
        Node *n = &g->n[i];
        if (n->op == OP_LEAF) {
            n->ready = 1;
            continue;
        }
        eval_op(g, n);
        n->ready = 1;
    }
}

int graph_can_eval(const Graph *g, u8 i) {
    const Node *n;
    u8 c;
    if (i >= g->count) {
        return 0;
    }
    n = &g->n[i];
    if (n->op == OP_LEAF || n->ready) {
        return 0;
    }
    for (c = 0; c < n->nchild; c++) {
        if (!g->n[n->child[c]].ready) {
            return 0;
        }
    }
    return 1;
}

int graph_eval(Graph *g, u8 i) {
    if (!graph_can_eval(g, i)) {
        return 0;
    }
    eval_op(g, &g->n[i]);
    g->n[i].ready = 1;
    return 1;
}

int graph_can_fire(const Graph *g, u8 i) {
    const Node *n;
    if (i >= g->count) {
        return 0;
    }
    n = &g->n[i];
    if (n->op == OP_LEAF || n->fired || !n->armed) {
        return 0;
    }
    return 1;
}

static void push_grad(Graph *g, u8 i, fx amt) {
    Node *n = &g->n[i];
    n->grad += amt;
    n->armed = 1;
}

int graph_fire(Graph *g, u8 i) {
    Node *n;
    Node *a;
    Node *b;
    fx gout;
    if (!graph_can_fire(g, i)) {
        return 0;
    }
    n = &g->n[i];
    gout = n->grad;
    a = &g->n[n->child[0]];
    b = n->nchild > 1 ? &g->n[n->child[1]] : 0;
    switch (n->op) {
    case OP_ADD:
        push_grad(g, n->child[0], gout);
        push_grad(g, n->child[1], gout);
        break;
    case OP_MUL:
        push_grad(g, n->child[0], fx_mul(gout, b->data));
        push_grad(g, n->child[1], fx_mul(gout, a->data));
        break;
    case OP_TANH: {
        fx t2 = fx_mul(n->data, n->data);
        push_grad(g, n->child[0], fx_mul(gout, FX_ONE - t2));
        break;
    }
    case OP_LEAF:
        break;
    }
    n->fired = 1;
    return 1;
}

void graph_zero_grad(Graph *g) {
    u8 i;
    for (i = 0; i < g->count; i++) {
        g->n[i].grad = 0;
        g->n[i].fired = 0;
        g->n[i].armed = 0;
    }
}

void graph_backward_all(Graph *g) {
    int i;
    graph_zero_grad(g);
    g->n[g->out].grad = FX_ONE;
    g->n[g->out].armed = 1;
    for (i = (int)g->count - 1; i >= 0; i--) {
        if (g->n[i].op != OP_LEAF) {
            graph_fire(g, (u8)i);
        }
    }
}

fx graph_numeric_grad(Graph *g, u8 leaf, fx h) {
    fx saved;
    fx l1;
    fx l2;
    graph_forward_all(g);
    l1 = g->n[g->out].data;
    saved = g->n[leaf].data;
    g->n[leaf].data = saved + h;
    graph_forward_all(g);
    l2 = g->n[g->out].data;
    g->n[leaf].data = saved;
    graph_forward_all(g);
    return fx_div(l2 - l1, h);
}
