#ifndef MICROGRAD_VALUE_H
#define MICROGRAD_VALUE_H

#include "types.h"

#define MAX_NODES 20

typedef enum {
    OP_LEAF = 0,
    OP_ADD,
    OP_MUL,
    OP_TANH
} Op;

typedef struct {
    char label[8];
    Op op;
    s16 x, y;
    fx data;
    fx grad;
    u8 child[2];
    u8 nchild;
    u8 leaf;
    u8 weight;   /* can be nudged during training */
    u8 frozen;   /* data leaf, not a weight */
    u8 ready;    /* forward value computed */
    u8 armed;    /* backward: incoming grad is known */
    u8 fired;    /* backward local rule applied */
} Node;

typedef struct {
    Node n[MAX_NODES];
    u8 count;
    u8 out;
} Graph;

fx fx_tanh(fx x);

void graph_reset_runtime(Graph *g);
void graph_forward_all(Graph *g);
int  graph_can_eval(const Graph *g, u8 i);
int  graph_eval(Graph *g, u8 i);
int  graph_can_fire(const Graph *g, u8 i);
int  graph_fire(Graph *g, u8 i);
void graph_backward_all(Graph *g);
void graph_zero_grad(Graph *g);
fx   graph_numeric_grad(Graph *g, u8 leaf, fx h);

#endif
