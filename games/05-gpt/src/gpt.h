#ifndef GPT_ATTN_H
#define GPT_ATTN_H

#include "types.h"

#define GPT_V 27
#define GPT_T 8
#define GPT_C 8
#define GPT_HD 4
#define GPT_HMAX 2
#define GPT_LMAX 2
#define GPT_MLP 16
#define GPT_B 4
#define GPT_NAMES 4
#define GPT_NLEN 8
#define GPT_CURVE 48

typedef struct {
    u8 pos;
    u8 causal;
    u8 scale;
    u8 resid;
    u8 ln;
    u8 n_heads;
    u8 n_layers;
    u8 lr_i;
} GptCfg;

typedef struct {
    GptCfg cfg;
    u32 rng;
    int epoch;
    int cursor;
    int n_ex;
    int epoch_seen;
    fx epoch_sum;
    fx nll;
    fx lr;
    fx curve[GPT_CURVE];
    int curve_n;
    u8 show_tok[GPT_T];
    u8 att[GPT_HMAX][GPT_T * GPT_T];
    u8 leak_pct;
    u8 spike_pct;
    char say[GPT_NAMES][GPT_NLEN + 1];
    u8 say_stop[GPT_NAMES];
    fx dbg_dw;
    fx tok_e[GPT_V * GPT_C];
    fx pos_e[GPT_T * GPT_C];
    fx Wq[GPT_LMAX * GPT_C * GPT_C];
    fx Wk[GPT_LMAX * GPT_C * GPT_C];
    fx Wv[GPT_LMAX * GPT_C * GPT_C];
    fx Wo[GPT_LMAX * GPT_C * GPT_C];
    fx W1[GPT_LMAX * GPT_C * GPT_MLP];
    fx b1[GPT_LMAX * GPT_MLP];
    fx W2[GPT_LMAX * GPT_MLP * GPT_C];
    fx b2[GPT_LMAX * GPT_C];
    fx g1[GPT_LMAX * GPT_C];
    fx d1[GPT_LMAX * GPT_C];
    fx g2[GPT_LMAX * GPT_C];
    fx d2[GPT_LMAX * GPT_C];
    fx Wout[GPT_C * GPT_V];
    fx bout[GPT_V];
    u8 xb[GPT_B * GPT_T];
    u8 yb[GPT_B * GPT_T];
} GptNet;

void gpt_default(GptCfg *c);
void gpt_reset(GptNet *n);
int gpt_train_steps(GptNet *n, int batches);
int gpt_nex(void);
int gpt_grad_ok(GptNet *n);

fx gpt_ln(fx x);
fx gpt_exp(fx x);
fx gpt_tanh(fx x);

#endif
