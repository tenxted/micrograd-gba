#ifndef MICROGRAD_VALUE_H
#define MICROGRAD_VALUE_H

#include "types.h"

#define MAX_NODES 32
#define MAX_SAMPLES 16
#define MAX_HIST 96
#define NET_NONE 255

enum {
    OP_CONST = 0,
    OP_PARAM,
    OP_INPUT,
    OP_ADD,
    OP_SUB,
    OP_MUL,
    OP_TANH,
    OP_RELU,
    OP_MSE
};

enum {
    FAULT_SAT = 1,
    FAULT_DEAD = 2,
    FAULT_STALE = 4,
    FAULT_BOOM = 8,
    FAULT_DROP = 16
};

enum {
    PATCH_NONE = 0,
    PATCH_OP = 1,
    PATCH_ACCUM = 2,
    PATCH_PRESET = 4
};

typedef struct {
    fx data;
    fx grad;
    fx preset[4];
    u8 preset_n;
    u8 preset_i;
    s8 parent[2];
    u8 nparent;
    u8 op;
    u8 accum; /* 1 = +=, 0 = overwrite */
    u8 locked;
    u8 faults;
    u8 patch;
    u8 x, y;
    char name[4];
} Node;

typedef struct {
    fx x0, x1, y;
} Sample;

typedef struct {
    Node n[MAX_NODES];
    u8 count;
    u8 order[MAX_NODES];
    u8 back[MAX_NODES];
    u8 norder;
    Sample sample[MAX_SAMPLES];
    u8 ns;
    u8 in0, in1, tgt, pred, loss;
    u8 zero_grad;
    u8 two_d;
    fx lr;
    fx loss_now;
    fx hist[MAX_HIST];
    u8 hist_n;
    int epoch;
    u8 boom;
} Net;

fx fx_tanh(fx x);
fx fx_dtanh(fx x);

void net_clear(Net *g);
int net_add(Net *g, u8 op, fx data, int locked, int x, int y, const char *name);
void net_parents(Net *g, int id, int p0, int p1);
void net_presets(Net *g, int id, const fx *v, int n, int which);
void net_sample(Net *g, fx x0, fx x1, fx y);
void net_mark_io(Net *g, int in0, int in1, int tgt, int pred, int loss);
void net_build_order(Net *g);
void net_epoch(Net *g);
fx net_peek(Net *g, fx x0, fx x1);
int net_back_ok(const Net *g);
void net_faults(Net *g);

#endif
