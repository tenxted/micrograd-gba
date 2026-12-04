#ifndef WAVENET_WN_H
#define WAVENET_WN_H

#include "types.h"

#define WN_V    27
#define WN_BLK  8
#define WN_E    4
#define WN_H    8
#define WN_B    8
#define WN_NODES 15
#define WN_NAMES 4
#define WN_NLEN  8
#define WN_CURVE 48

enum { PATCH_OK = 0, PATCH_SIGN = 1, PATCH_NO_ACCUM = 2, PATCH_SKIP_SQ = 3, PATCH_BAD_SCALE = 4, PATCH_DROP_DX = 5 };

typedef struct {
    u8 tree;
    u8 tanh_bw;
    u8 emb_bw;
    u8 loss_bw;
    u8 lin_bw;
    u8 lr_i;
} WnCfg;

typedef struct {
    WnCfg cfg;
    u32 rng;
    int epoch;
    int cursor;
    int n_ex;
    int epoch_seen;
    fx epoch_sum;
    fx nll;
    fx lr;
    fx curve[WN_CURVE];
    int curve_n;
    u8 show_ctx[WN_BLK];
    u8 mag[WN_NODES];
    u8 gmag[WN_NODES];
    char say[WN_NAMES][WN_NLEN + 1];
    u8 say_stop[WN_NAMES];
    fx dbg_dw;
    fx C[WN_V * WN_E];
    fx W1[WN_E * 2 * WN_H];
    fx b1[WN_H];
    fx W2[WN_H * 2 * WN_H];
    fx b2[WN_H];
    fx W3[WN_H * 2 * WN_H];
    fx b3[WN_H];
    fx Wo[WN_H * WN_V];
    fx bo[WN_V];
    fx Wf[(WN_BLK * WN_E) * WN_H];
    fx bf[WN_H];
    fx eact[WN_B * WN_BLK * WN_E];
    fx h1[WN_B * 4 * WN_H];
    fx h2[WN_B * 2 * WN_H];
    fx h3[WN_B * WN_H];
    fx hf[WN_B * WN_H];
    fx logits[WN_B * WN_V];
    u8 yb[WN_B];
    u8 ctxb[WN_B * WN_BLK];
} WnNet;

void wn_default(WnCfg *c);
void wn_reset(WnNet *n);
int wn_train_steps(WnNet *n, int batches);
int wn_nex(void);
int wn_grad_ok(WnNet *n);

fx wn_ln(fx x);
fx wn_exp(fx x);
fx wn_tanh(fx x);

#endif
