#ifndef ACTIVATIONS_NET_H
#define ACTIVATIONS_NET_H

#include "types.h"

#define ACT_VOCAB 27
#define ACT_BLOCK 3
#define ACT_EMB   4
#define ACT_IN    (ACT_BLOCK * ACT_EMB)
#define ACT_W     8
#define ACT_H     3
#define ACT_L     4
#define ACT_B     16
#define ACT_HIST  16
#define ACT_NAMES 4
#define ACT_NLEN  8
#define ACT_CURVE 48

enum { ACT_TANH = 0, ACT_RELU = 1 };
enum { INIT_UNIT = 0, INIT_KAIMING = 1, INIT_SMALL = 2 };

typedef struct {
    u8 n_hid;
    u8 act;
    u8 init_h;
    u8 init_out;
    u8 use_bias;
    u8 bn;
    u8 mom_i;
    u8 gain_i;
    u8 lr_i;
} ActCfg;

typedef struct {
    ActCfg cfg;
    u32 rng;
    int epoch;
    int cursor;
    int n_ex;
    fx trn;
    fx evl;
    fx lr;
    u8 hist[ACT_L][ACT_HIST];
    u8 ehist[ACT_L][ACT_HIST];
    u8 ghist[ACT_L][ACT_HIST];
    u8 sat[ACT_L];
    u8 esat[ACT_L];
    s8 ratio10[ACT_L];
    fx dbias[ACT_L];
    char say[ACT_NAMES][ACT_NLEN + 1];
    u8 say_stop[ACT_NAMES];
    fx curve_t[ACT_CURVE];
    fx curve_e[ACT_CURVE];
    int curve_n;
    fx emb[ACT_VOCAB * ACT_EMB];
    fx W[ACT_L][ACT_VOCAB * ACT_W];
    fx b[ACT_L][ACT_VOCAB];
    fx gamma[ACT_H][ACT_W];
    fx beta[ACT_H][ACT_W];
    fx rmean[ACT_H][ACT_W];
    fx rvar[ACT_H][ACT_W];
    fx hin[ACT_L][ACT_B * ACT_W];
    fx lin[ACT_L][ACT_B * ACT_VOCAB];
    fx xhat[ACT_H][ACT_B * ACT_W];
    fx hav[ACT_H][ACT_B * ACT_W];
    fx bmean[ACT_H][ACT_W];
    fx binv[ACT_H][ACT_W];
    fx dbg_dw;
    u8 yb[ACT_B];
    u8 ctxb[ACT_B][ACT_BLOCK];
} ActNet;

void act_default(ActCfg *c);
void act_reset(ActNet *n);
int act_train_steps(ActNet *n, int batches);
int act_nex(void);

fx act_ln(fx x);
fx act_exp(fx x);
fx act_tanh(fx x);
fx act_rsqrt(fx x);
fx act_log10(fx x);

/* Finite-difference check of one weight. 1 when the backward matches. */
int act_grad_ok(ActNet *n);

#endif
