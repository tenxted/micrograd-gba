#include "lm.h"
#include "fx.h"
#include "lm_lut.h"

#define NLL_CAP FX_FROM_INT(8)
#define EPS (FX_ONE / 1024)

static const char *const k_train[] = {
    "anna", "lana", "nana", "emma", "ella", "leah",
    "noah", "liam", "milo", "otto", "theo", "nina",
    "lena", "leo",  "mia",  "eva"
};
#define N_TRAIN ((int)(sizeof(k_train) / sizeof(k_train[0])))
#define N_REPEAT 3
#define N_PASS (N_TRAIN * N_REPEAT)

static const char *const k_rare[] = { "quin" };
#define N_RARE 1

static const fx k_init_tab[] = { FX_FROM_INT(6), FX_ONE / 5, FX_ONE / 12 };
#define N_INIT 3

void lm_default(LMCfg *c) {
    c->mode = MODE_COUNT;
    c->dot_at = 0;
    c->normalize = 1;
    c->smooth = 0;
    c->shift = 1;
    c->neg_log = 1;
    c->argmax = 0;
    c->block = 1;
    c->emb_dim = 4;
    c->hidden = 16;
    c->init_i = 2;
    c->lr_i = 0;
    c->eval_rare = 0;
    c->lr = FX_ONE / 4;
    c->init_scale = k_init_tab[2];
}

static u32 rng_next(u32 *s) {
    u32 x = *s;
    if (x == 0) {
        x = 0xA341316Cu;
    }
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static int tok_of(const LMCfg *c, char ch) {
    if (ch == '.') {
        return c->dot_at ? 1 : 0;
    }
    if (ch < 'a' || ch > 'z') {
        return 0;
    }
    return (ch - 'a') + 1;
}

static char char_of(int t) {
    if (t <= 0 || t >= VOCAB) {
        return '.';
    }
    return (char)('A' + (t - 1));
}

static fx lerp_lut(const s32 *lut, int n, int i, fx frac) {
    fx a;
    fx b;
    if (i < 0) {
        i = 0;
    }
    if (i >= n - 1) {
        return lut[n - 1];
    }
    a = lut[i];
    b = lut[i + 1];
    return a + fx_mul(b - a, frac);
}

fx lm_ln(fx x) {
    s64 pos;
    int i;
    if (x >= FX_ONE) {
        return 0;
    }
    if (x <= 0) {
        return -NLL_CAP;
    }
    pos = (s64)x * (LM_LN_N - 1);
    i = (int)(pos >> FX_SHIFT);
    return lerp_lut(lm_ln_lut, LM_LN_N, i, (fx)(pos & (FX_ONE - 1)));
}

fx lm_exp(fx x) {
    fx t;
    fx idx;
    int i;
    if (x >= 0) {
        return FX_ONE;
    }
    if (x <= -FX_FROM_INT(8)) {
        return 0;
    }
    t = fx_div(x + FX_FROM_INT(8), FX_FROM_INT(8));
    idx = fx_mul(t, FX_FROM_INT(LM_EXP_N - 1));
    i = (int)(idx >> FX_SHIFT);
    return lerp_lut(lm_exp_lut, LM_EXP_N, i, idx & (FX_ONE - 1));
}

fx lm_tanh(fx x) {
    fx t;
    fx idx;
    int i;
    if (x >= FX_FROM_INT(4)) {
        return lm_tanh_lut[LM_TANH_N - 1];
    }
    if (x <= -FX_FROM_INT(4)) {
        return lm_tanh_lut[0];
    }
    t = fx_div(x + FX_FROM_INT(4), FX_FROM_INT(8));
    idx = fx_mul(t, FX_FROM_INT(LM_TANH_N - 1));
    i = (int)(idx >> FX_SHIFT);
    return lerp_lut(lm_tanh_lut, LM_TANH_N, i, idx & (FX_ONE - 1));
}

static void softmax(const fx *logits, fx *p) {
    fx m = logits[0];
    fx sum = 0;
    fx e[VOCAB];
    int i;
    for (i = 1; i < VOCAB; i++) {
        if (logits[i] > m) {
            m = logits[i];
        }
    }
    for (i = 0; i < VOCAB; i++) {
        e[i] = lm_exp(logits[i] - m);
        sum += e[i];
    }
    if (sum <= 0) {
        for (i = 0; i < VOCAB; i++) {
            p[i] = FX_ONE / VOCAB;
        }
        return;
    }
    for (i = 0; i < VOCAB; i++) {
        p[i] = fx_div(e[i], sum);
    }
}

static int pull(const LMCfg *c, const char *name, int which, u8 *ctx, u8 *y) {
    char seq[14];
    int n = 0;
    int i;
    int b;
    seq[n++] = '.';
    for (i = 0; name[i] && n < 12; i++) {
        seq[n++] = name[i];
    }
    seq[n++] = '.';
    if (which <= 0 || which >= n) {
        return 0;
    }
    b = c->mode == MODE_MLP ? (int)c->block : 1;
    if (b < 1) {
        b = 1;
    }
    if (b > MAX_BLOCK) {
        b = MAX_BLOCK;
    }
    for (i = 0; i < b; i++) {
        int si = which - b + i;
        ctx[i] = (u8)tok_of(c, si < 0 ? '.' : seq[si]);
    }
    for (; i < MAX_BLOCK; i++) {
        ctx[i] = 0;
    }
    *y = (u8)tok_of(c, c->shift ? seq[which] : seq[which - 1]);
    return 1;
}

static const char *const *eval_names(const LM *m, int *n) {
    if (m->cfg.eval_rare) {
        *n = N_RARE;
        return k_rare;
    }
    *n = N_TRAIN;
    return k_train;
}

void lm_rebuild_counts(LM *m) {
    int ni;
    int which;
    u8 ctx[MAX_BLOCK];
    u8 y;
    for (ni = 0; ni < VOCAB * VOCAB; ni++) {
        m->count[ni] = 0;
    }
    for (ni = 0; ni < N_PASS; ni++) {
        for (which = 1; pull(&m->cfg, k_train[ni % N_TRAIN], which, ctx, &y); which++) {
            int row = ctx[m->cfg.mode == MODE_MLP ? (m->cfg.block > 0 ? m->cfg.block - 1 : 0) : 0];
            if (m->cfg.mode != MODE_MLP) {
                row = ctx[0];
            }
            if (row < 0) {
                row = 0;
            }
            if (row >= VOCAB) {
                row = VOCAB - 1;
            }
            if (m->count[row * VOCAB + y] < 65535) {
                m->count[row * VOCAB + y]++;
            }
        }
    }
}

static void count_probs(const LM *m, int row, fx *p) {
    int s = m->cfg.smooth ? 1 : 0;
    int sum = s * VOCAB;
    int c;
    if (row < 0) {
        row = 0;
    }
    if (row >= VOCAB) {
        row = VOCAB - 1;
    }
    for (c = 0; c < VOCAB; c++) {
        sum += m->count[row * VOCAB + c];
    }
    for (c = 0; c < VOCAB; c++) {
        int raw = m->count[row * VOCAB + c] + s;
        if (m->cfg.normalize) {
            if (sum <= 0) {
                p[c] = FX_ONE / VOCAB;
            } else {
                p[c] = fx_div(FX_FROM_INT(raw), FX_FROM_INT(sum));
            }
        } else {
            /* Raw counts dressed up as probabilities. They do not sum to 1. */
            p[c] = fx_div(FX_FROM_INT(raw), FX_FROM_INT(256));
        }
    }
}

static void fill_x(const LM *m, const u8 *ctx, fx *x, int *b_out) {
    int b = m->cfg.block;
    int d;
    int i;
    int dim = m->cfg.emb_dim;
    if (b < 1) {
        b = 1;
    }
    if (b > MAX_BLOCK) {
        b = MAX_BLOCK;
    }
    if (dim < 1) {
        dim = 1;
    }
    if (dim > MAX_EMB) {
        dim = MAX_EMB;
    }
    for (i = 0; i < b; i++) {
        int t = ctx[i];
        if (t < 0 || t >= VOCAB) {
            t = 0;
        }
        for (d = 0; d < dim; d++) {
            x[i * dim + d] = m->emb[t * MAX_EMB + d];
        }
    }
    *b_out = b;
}

static void mlp_logits(const LM *m, const u8 *ctx, fx *logits, fx *h_out) {
    fx x[MAX_BLOCK * MAX_EMB];
    fx hpre;
    int b;
    int dim = m->cfg.emb_dim;
    int hid = m->cfg.hidden;
    int i;
    int h;
    int v;
    int n_in;
    if (dim < 1) {
        dim = 1;
    }
    if (dim > MAX_EMB) {
        dim = MAX_EMB;
    }
    if (hid < 1) {
        hid = 1;
    }
    if (hid > MAX_HID) {
        hid = MAX_HID;
    }
    fill_x(m, ctx, x, &b);
    n_in = b * dim;
    for (h = 0; h < hid; h++) {
        hpre = m->b1[h];
        for (i = 0; i < n_in; i++) {
            hpre += fx_mul(x[i], m->W1[i * MAX_HID + h]);
        }
        h_out[h] = lm_tanh(hpre);
    }
    for (; h < MAX_HID; h++) {
        h_out[h] = 0;
    }
    for (v = 0; v < VOCAB; v++) {
        fx z = m->b2[v];
        for (h = 0; h < hid; h++) {
            z += fx_mul(h_out[h], m->W2[h * VOCAB + v]);
        }
        logits[v] = z;
    }
}

static void model_probs(const LM *m, const u8 *ctx, fx *p) {
    fx logits[VOCAB];
    fx h[MAX_HID];
    int row;
    if (m->cfg.mode == MODE_COUNT) {
        row = ctx[0];
        count_probs(m, row, p);
        return;
    }
    if (m->cfg.mode == MODE_GRAD) {
        row = ctx[0];
        if (row < 0) {
            row = 0;
        }
        if (row >= VOCAB) {
            row = VOCAB - 1;
        }
        softmax(&m->W[row * VOCAB], p);
        return;
    }
    mlp_logits(m, ctx, logits, h);
    softmax(logits, p);
}

void lm_row_probs(const LM *m, int row, fx *out) {
    u8 ctx[MAX_BLOCK];
    int b = m->cfg.mode == MODE_MLP ? (int)m->cfg.block : 1;
    int i;
    if (b < 1) {
        b = 1;
    }
    if (b > MAX_BLOCK) {
        b = MAX_BLOCK;
    }
    if (row < 0) {
        row = 0;
    }
    if (row >= VOCAB) {
        row = VOCAB - 1;
    }
    for (i = 0; i < MAX_BLOCK; i++) {
        ctx[i] = 0;
    }
    ctx[b - 1] = (u8)row;
    model_probs(m, ctx, out);
}

static fx nll_term(fx pr) {
    fx term;
    if (pr < EPS) {
        pr = EPS;
    }
    if (pr > FX_ONE) {
        pr = FX_ONE;
    }
    term = -lm_ln(pr);
    if (term < 0) {
        term = 0;
    }
    if (term > NLL_CAP) {
        term = NLL_CAP;
    }
    return term;
}

fx lm_eval(LM *m) {
    int nnames;
    int ni;
    int which;
    int seen = 0;
    fx acc = 0;
    const char *const *names = eval_names(m, &nnames);
    LMCfg scored = m->cfg;
    u8 ctx[MAX_BLOCK];
    u8 y;
    fx p[VOCAB];
    /* The number on screen is always the real next-character loss. */
    scored.shift = 1;
    for (ni = 0; ni < nnames; ni++) {
        for (which = 1; pull(&scored, names[ni], which, ctx, &y); which++) {
            model_probs(m, ctx, p);
            acc += nll_term(p[y]);
            seen++;
        }
    }
    if (seen <= 0) {
        m->nll = NLL_CAP;
    } else {
        m->nll = fx_div(acc, FX_FROM_INT(seen));
    }
    if (m->hist_n < LM_HIST) {
        m->hist[m->hist_n++] = m->nll;
    } else {
        int i;
        for (i = 1; i < LM_HIST; i++) {
            m->hist[i - 1] = m->hist[i];
        }
        m->hist[LM_HIST - 1] = m->nll;
    }
    return m->nll;
}

static void sgd_grad(LM *m, const u8 *ctx, u8 y) {
    fx p[VOCAB];
    fx logits[VOCAB];
    fx h[MAX_HID];
    fx x[MAX_BLOCK * MAX_EMB];
    fx dlogit[VOCAB];
    fx dh[MAX_HID];
    fx dx[MAX_BLOCK * MAX_EMB];
    int row = ctx[0];
    int v;
    int hi;
    int i;
    int b;
    int dim;
    int hid;
    int n_in;
    fx lr = m->cfg.lr;
    model_probs(m, ctx, p);
    for (v = 0; v < VOCAB; v++) {
        dlogit[v] = p[v];
    }
    if (y < VOCAB) {
        dlogit[y] -= FX_ONE;
    }
    if (!m->cfg.neg_log) {
        for (v = 0; v < VOCAB; v++) {
            dlogit[v] = -dlogit[v];
        }
    }
    if (m->cfg.mode == MODE_GRAD) {
        if (row < 0) {
            row = 0;
        }
        if (row >= VOCAB) {
            row = VOCAB - 1;
        }
        for (v = 0; v < VOCAB; v++) {
            fx w = m->W[row * VOCAB + v] - fx_mul(lr, dlogit[v]);
            if (w > FX_FROM_INT(8)) {
                w = FX_FROM_INT(8);
            }
            if (w < -FX_FROM_INT(8)) {
                w = -FX_FROM_INT(8);
            }
            m->W[row * VOCAB + v] = w;
        }
        return;
    }
    dim = m->cfg.emb_dim;
    hid = m->cfg.hidden;
    if (dim < 1) {
        dim = 1;
    }
    if (dim > MAX_EMB) {
        dim = MAX_EMB;
    }
    if (hid < 1) {
        hid = 1;
    }
    if (hid > MAX_HID) {
        hid = MAX_HID;
    }
    mlp_logits(m, ctx, logits, h);
    fill_x(m, ctx, x, &b);
    n_in = b * dim;
    for (hi = 0; hi < hid; hi++) {
        fx acc = 0;
        fx one_m = FX_ONE - fx_mul(h[hi], h[hi]);
        for (v = 0; v < VOCAB; v++) {
            acc += fx_mul(m->W2[hi * VOCAB + v], dlogit[v]);
        }
        dh[hi] = fx_mul(acc, one_m);
    }
    for (i = 0; i < n_in; i++) {
        fx acc = 0;
        for (hi = 0; hi < hid; hi++) {
            acc += fx_mul(m->W1[i * MAX_HID + hi], dh[hi]);
        }
        dx[i] = acc;
    }
    for (v = 0; v < VOCAB; v++) {
        m->b2[v] -= fx_mul(lr, dlogit[v]);
    }
    for (hi = 0; hi < hid; hi++) {
        m->b1[hi] -= fx_mul(lr, dh[hi]);
        for (v = 0; v < VOCAB; v++) {
            m->W2[hi * VOCAB + v] -= fx_mul(lr, fx_mul(h[hi], dlogit[v]));
        }
    }
    for (i = 0; i < n_in; i++) {
        for (hi = 0; hi < hid; hi++) {
            m->W1[i * MAX_HID + hi] -= fx_mul(lr, fx_mul(x[i], dh[hi]));
        }
    }
    for (i = 0; i < b; i++) {
        int t = ctx[i];
        int d;
        if (t >= VOCAB) {
            t = 0;
        }
        for (d = 0; d < dim; d++) {
            m->emb[t * MAX_EMB + d] -= fx_mul(lr, dx[i * dim + d]);
        }
    }
}

static void init_params(LM *m) {
    int i;
    int n_w1 = MAX_BLOCK * MAX_EMB * MAX_HID;
    int n_emb = VOCAB * MAX_EMB;
    int n_w2 = MAX_HID * VOCAB;
    fx scale = m->cfg.init_scale;
    m->rng = 0xC0FFEE01u;
    for (i = 0; i < VOCAB * VOCAB; i++) {
        m->W[i] = 0;
    }
    for (i = 0; i < MAX_HID; i++) {
        m->b1[i] = 0;
    }
    for (i = 0; i < VOCAB; i++) {
        m->b2[i] = 0;
    }
    for (i = 0; i < n_emb; i++) {
        int mag = (int)(rng_next(&m->rng) % 1024) - 512;
        m->emb[i] = (fx)(((s64)mag * scale) / 512);
    }
    for (i = 0; i < n_w1; i++) {
        int mag = (int)(rng_next(&m->rng) % 1024) - 512;
        m->W1[i] = (fx)(((s64)mag * scale) / 512);
    }
    for (i = 0; i < n_w2; i++) {
        int mag = (int)(rng_next(&m->rng) % 1024) - 512;
        m->W2[i] = (fx)(((s64)mag * scale) / 512);
    }
    if (m->cfg.init_i < N_INIT) {
        m->cfg.init_scale = k_init_tab[m->cfg.init_i];
    }
}

void lm_init(LM *m, const LMCfg *c) {
    int i;
    m->cfg = *c;
    if (m->cfg.init_i < N_INIT) {
        m->cfg.init_scale = k_init_tab[m->cfg.init_i];
    }
    m->nll = 0;
    m->hist_n = 0;
    m->epoch = 0;
    m->ex_name = 0;
    m->ex_pos = 1;
    for (i = 0; i < LM_SAMPLES; i++) {
        m->samples[i][0] = 0;
        m->sample_stop[i] = 0;
    }
    init_params(m);
    lm_rebuild_counts(m);
}

void lm_reset_run(LM *m) {
    LMCfg c = m->cfg;
    lm_init(m, &c);
    lm_eval(m);
    /* eval pushes a hist sample; keep it so the curve is not empty */
    m->epoch = 0;
    lm_sample(m, LM_SAMPLES);
}

static int advance(LM *m, u8 *ctx, u8 *y) {
    int guard = 0;
    for (;;) {
        if (m->ex_name >= N_PASS) {
            m->ex_name = 0;
            m->ex_pos = 1;
            return 1;
        }
        if (pull(&m->cfg, k_train[m->ex_name % N_TRAIN], m->ex_pos, ctx, y)) {
            m->ex_pos++;
            return 0;
        }
        m->ex_name++;
        m->ex_pos = 1;
        if (++guard > N_PASS + 2) {
            return 1;
        }
    }
}

int lm_train_steps(LM *m, int steps) {
    int s;
    if (m->cfg.mode == MODE_COUNT) {
        lm_rebuild_counts(m);
        lm_eval(m);
        m->epoch++;
        lm_sample(m, LM_SAMPLES);
        return 1;
    }
    if (steps < 1) {
        steps = 1;
    }
    for (s = 0; s < steps; s++) {
        u8 ctx[MAX_BLOCK];
        u8 y = 0;
        int wrapped = advance(m, ctx, &y);
        if (wrapped) {
            lm_eval(m);
            m->epoch++;
            lm_sample(m, LM_SAMPLES);
            return 1;
        }
        sgd_grad(m, ctx, y);
    }
    return 0;
}

void lm_epoch(LM *m) {
    int guard = 0;
    while (!lm_train_steps(m, 256) && guard < 8) {
        guard++;
    }
}

static int pick(LM *m, const fx *p) {
    int i;
    int best = 0;
    fx bestv;
    fx c;
    fx r;
    if (m->cfg.argmax) {
        bestv = p[0];
        for (i = 1; i < VOCAB; i++) {
            if (p[i] > bestv) {
                bestv = p[i];
                best = i;
            }
        }
        return best;
    }
    r = (fx)(rng_next(&m->rng) >> 16);
    c = 0;
    for (i = 0; i < VOCAB; i++) {
        c += p[i];
        if (c > r) {
            return i;
        }
    }
    return VOCAB - 1;
}

void lm_sample(LM *m, int n) {
    int s;
    if (n > LM_SAMPLES) {
        n = LM_SAMPLES;
    }
    for (s = 0; s < n; s++) {
        u8 ctx[MAX_BLOCK];
        int b = m->cfg.mode == MODE_MLP ? (int)m->cfg.block : 1;
        int len = 0;
        int step;
        int i;
        if (b < 1) {
            b = 1;
        }
        if (b > MAX_BLOCK) {
            b = MAX_BLOCK;
        }
        for (i = 0; i < MAX_BLOCK; i++) {
            ctx[i] = (u8)tok_of(&m->cfg, '.');
        }
        m->sample_stop[s] = 0;
        for (step = 0; step < MAX_NAME; step++) {
            fx p[VOCAB];
            int tok;
            u8 use[MAX_BLOCK];
            for (i = 0; i < b; i++) {
                use[i] = ctx[MAX_BLOCK - b + i];
            }
            model_probs(m, use, p);
            tok = pick(m, p);
            if (tok == 0 && m->cfg.dot_at == 0) {
                m->sample_stop[s] = 1;
                break;
            }
            if (len < MAX_NAME) {
                m->samples[s][len++] = char_of(tok);
            }
            for (i = 0; i < MAX_BLOCK - 1; i++) {
                ctx[i] = ctx[i + 1];
            }
            ctx[MAX_BLOCK - 1] = (u8)tok;
        }
        m->samples[s][len] = 0;
        if (len == 0) {
            m->samples[s][0] = '.';
            m->samples[s][1] = 0;
        }
    }
}

int lm_stops(const LM *m) {
    int i;
    int n = 0;
    for (i = 0; i < LM_SAMPLES; i++) {
        n += m->sample_stop[i] ? 1 : 0;
    }
    return n;
}

int lm_unique_samples(const LM *m) {
    int i;
    int j;
    int n = 0;
    for (i = 0; i < LM_SAMPLES; i++) {
        int seen = 0;
        for (j = 0; j < i; j++) {
            const char *a = m->samples[i];
            const char *b = m->samples[j];
            int k = 0;
            while (a[k] && a[k] == b[k]) {
                k++;
            }
            if (a[k] == b[k]) {
                seen = 1;
                break;
            }
        }
        if (!seen) {
            n++;
        }
    }
    return n;
}

fx lm_bigram_ref(void) {
    static LM m;
    LMCfg c;
    lm_default(&c);
    c.mode = MODE_COUNT;
    c.smooth = 0;
    c.normalize = 1;
    c.shift = 1;
    c.dot_at = 0;
    c.eval_rare = 0;
    lm_init(&m, &c);
    return lm_eval(&m);
}
