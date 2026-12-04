#ifndef MAKEMORE_LM_H
#define MAKEMORE_LM_H

#include "types.h"

#define VOCAB 27
#define MAX_BLOCK 3
#define MAX_EMB 4
#define MAX_HID 16
#define MAX_NAME 8
#define LM_SAMPLES 6
#define LM_HIST 96

enum {
    MODE_COUNT = 0,
    MODE_GRAD = 1,
    MODE_MLP = 2
};

typedef struct {
    u8 mode;
    u8 dot_at;     /* 0 = '.', 1 = collided with 'a' */
    u8 normalize;  /* 1 = row / sum */
    u8 smooth;     /* 1 = add-one */
    u8 shift;      /* 1 = predict next char */
    u8 neg_log;    /* 1 = train -log p, 0 = train +log p */
    u8 argmax;     /* 1 = greedy sample */
    u8 block;      /* 1..3 */
    u8 emb_dim;
    u8 hidden;
    u8 init_i;     /* index into the init-scale table */
    u8 lr_i;
    u8 eval_rare;  /* 1 = score the held-out name only */
    fx lr;
    fx init_scale;
} LMCfg;

typedef struct {
    LMCfg cfg;
    u16 count[VOCAB * VOCAB];
    fx W[VOCAB * VOCAB];
    fx emb[VOCAB * MAX_EMB];
    fx W1[MAX_BLOCK * MAX_EMB * MAX_HID];
    fx b1[MAX_HID];
    fx W2[MAX_HID * VOCAB];
    fx b2[VOCAB];
    fx nll;
    fx hist[LM_HIST];
    u8 hist_n;
    int epoch;
    int ex_name;
    int ex_pos;
    u32 rng;
    char samples[LM_SAMPLES][MAX_NAME + 1];
    u8 sample_stop[LM_SAMPLES];
} LM;

void lm_default(LMCfg *c);
void lm_init(LM *m, const LMCfg *c);
void lm_reset_run(LM *m);
void lm_rebuild_counts(LM *m);
fx lm_eval(LM *m);
/* Train up to `steps` examples. Returns 1 when a full epoch finishes. */
int lm_train_steps(LM *m, int steps);
void lm_epoch(LM *m);
void lm_sample(LM *m, int n);
void lm_row_probs(const LM *m, int row, fx *out);
int lm_stops(const LM *m);
int lm_unique_samples(const LM *m);
fx lm_bigram_ref(void);

fx lm_ln(fx x);
fx lm_exp(fx x);
fx lm_tanh(fx x);

#endif
