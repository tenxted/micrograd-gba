#include "gpt.h"
#include "fx.h"
#include "act_lut.h"

#define LN2 45426
#define SQRT3 113512
#define SQRT2 92682
#define RSQRT2 46341
#define INV_SQRT8 23170
#define W_CLAMP FX_FROM_INT(4)
#define LOSS_CAP FX_FROM_INT(12)
#define STEP_DIV GPT_B

static const fx k_lr[5] = {
    FX_ONE / 2, FX_ONE / 5, FX_ONE / 10, FX_ONE / 20, FX_ONE / 50
};

static const char *const k_names[] = {
    "anna", "lana", "nana", "emma", "ella", "leah",
    "noah", "liam", "milo", "otto", "theo", "nina",
    "lena", "leo",  "mia",  "eva"
};
#define N_NAMES 16

static u8 s_in[160][GPT_T];
static u8 s_y[160][GPT_T];
static int s_nex;

static fx s_x[GPT_LMAX][GPT_T * GPT_C];
static fx s_h1[GPT_LMAX][GPT_T * GPT_C];
static fx s_att[GPT_LMAX][GPT_HMAX][GPT_T * GPT_T];
static fx s_x1[GPT_LMAX][GPT_T * GPT_C];
static fx s_h2[GPT_LMAX][GPT_T * GPT_C];
static fx s_hid[GPT_LMAX][GPT_T * GPT_MLP];
static fx s_mean1[GPT_LMAX][GPT_T];
static fx s_inv1[GPT_LMAX][GPT_T];
static fx s_mean2[GPT_LMAX][GPT_T];
static fx s_inv2[GPT_LMAX][GPT_T];
static fx s_final[GPT_T * GPT_C];
static fx s_logit[GPT_T * GPT_V];
static fx s_q[GPT_T * GPT_C];
static fx s_k[GPT_T * GPT_C];
static fx s_v[GPT_T * GPT_C];
static fx s_dlog[GPT_T * GPT_V];
static fx s_dmix[GPT_T * GPT_C];
static fx s_dpre[GPT_T * GPT_MLP];
static s64 s_dQ[GPT_T * GPT_C];
static s64 s_dK[GPT_T * GPT_C];
static s64 s_dV[GPT_T * GPT_C];
static fx s_qf[GPT_T * GPT_C];
static fx s_kf[GPT_T * GPT_C];
static fx s_vf[GPT_T * GPT_C];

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

fx gpt_ln(fx x) {
    int e;
    int i;
    fx m;
    fx half;
    fx frac;
    s64 pos;
    if (x <= 0) {
        return -FX_FROM_INT(16);
    }
    e = 31 - __builtin_clz((u32)x) - 16;
    if (e > 0) {
        m = x >> e;
    } else if (e < 0) {
        m = x << (-e);
    } else {
        m = x;
    }
    half = m >> 1;
    pos = ((s64)half << 10) - FX_ONE;
    if (pos < 0) {
        pos = 0;
    }
    i = (int)(pos >> 16);
    frac = (fx)(pos & (FX_ONE - 1));
    return lerp_lut(act_ln_lut, ACT_LN_N, i, frac) + (fx)(e + 1) * LN2;
}

fx gpt_exp(fx x) {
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
    idx = fx_mul(t, FX_FROM_INT(ACT_EXP_N - 1));
    i = (int)(idx >> FX_SHIFT);
    return lerp_lut(act_exp_lut, ACT_EXP_N, i, idx & (FX_ONE - 1));
}

fx gpt_tanh(fx x) {
    fx t;
    fx idx;
    int i;
    if (x >= FX_FROM_INT(4)) {
        return act_tanh_lut[ACT_TANH_N - 1];
    }
    if (x <= -FX_FROM_INT(4)) {
        return act_tanh_lut[0];
    }
    t = fx_div(x + FX_FROM_INT(4), FX_FROM_INT(8));
    idx = fx_mul(t, FX_FROM_INT(ACT_TANH_N - 1));
    i = (int)(idx >> FX_SHIFT);
    return lerp_lut(act_tanh_lut, ACT_TANH_N, i, idx & (FX_ONE - 1));
}

static fx gpt_rsqrt(fx x) {
    int e;
    int idx;
    int h;
    fx m;
    fx y;
    fx y2;
    fx c;
    if (x < (FX_ONE / 64)) {
        x = FX_ONE / 64;
    }
    e = 31 - __builtin_clz((u32)x) - 16;
    if (e > 0) {
        m = x >> e;
    } else if (e < 0) {
        m = x << (-e);
    } else {
        m = x;
    }
    idx = (int)((m - FX_ONE) >> 10);
    if (idx < 0) {
        idx = 0;
    }
    if (idx > ACT_RSQ_N - 1) {
        idx = ACT_RSQ_N - 1;
    }
    y = act_rsq_lut[idx];
    y2 = fx_mul(y, y);
    c = (FX_ONE + FX_HALF) - fx_mul(fx_mul(m, y2), FX_HALF);
    if (c < FX_HALF) {
        c = FX_HALF;
    }
    y = fx_mul(y, c);
    if (e >= 0) {
        h = e >> 1;
        if (h > 8) {
            h = 8;
        }
        y = y >> h;
        if (e & 1) {
            y = fx_mul(y, RSQRT2);
        }
    } else {
        h = (-e) >> 1;
        if (h > 6) {
            h = 6;
        }
        y = y << h;
        if ((-e) & 1) {
            y = fx_mul(y, SQRT2);
        }
    }
    return y;
}

static fx rand_sym(u32 *rng, fx amp) {
    fx u = (fx)((rng_next(rng) >> 8) & (FX_ONE - 1));
    fx s = (u << 1) - FX_ONE;
    return fx_mul(s, amp);
}

static void wipe(void *p, int n) {
    u8 *b = (u8 *)p;
    int i;
    for (i = 0; i < n; i++) {
        b[i] = 0;
    }
}

static int heads_of(const GptCfg *c) {
    return c->n_heads >= 2 ? 2 : 1;
}

static int layers_of(const GptCfg *c) {
    return c->n_layers >= 2 ? 2 : 1;
}

static fx scale_of(const GptCfg *c) {
    if (!c->scale) {
        return FX_ONE;
    }
    if (heads_of(c) >= 2) {
        return FX_HALF;
    }
    return INV_SQRT8;
}

static void build_examples(void) {
    int name;
    int count = 0;
    if (s_nex) {
        return;
    }
    for (name = 0; name < N_NAMES; name++) {
        u8 seq[24];
        int len = 0;
        int s;
        const char *ch = k_names[name];
        for (s = 0; s < GPT_T; s++) {
            seq[len++] = 0;
        }
        while (*ch && len < 20) {
            char c = *ch++;
            if (c >= 'a' && c <= 'z') {
                seq[len++] = (u8)(c - 'a' + 1);
            }
        }
        seq[len++] = 0;
        for (s = 0; s + GPT_T < len && count < 160; s++) {
            int k;
            for (k = 0; k < GPT_T; k++) {
                s_in[count][k] = seq[s + k];
                s_y[count][k] = seq[s + k + 1];
            }
            count++;
        }
    }
    while (count % GPT_B != 0 && count < 160) {
        int k;
        for (k = 0; k < GPT_T; k++) {
            s_in[count][k] = s_in[count - GPT_B][k];
            s_y[count][k] = s_y[count - GPT_B][k];
        }
        count++;
    }
    s_nex = count;
}

int gpt_nex(void) {
    build_examples();
    return s_nex;
}

void gpt_default(GptCfg *c) {
    c->pos = 1;
    c->causal = 1;
    c->scale = 1;
    c->resid = 1;
    c->ln = 1;
    c->n_heads = 2;
    c->n_layers = 1;
    c->lr_i = 0;
}

static void init_vec(u32 *rng, fx *w, int n, fx amp) {
    int i;
    for (i = 0; i < n; i++) {
        w[i] = rand_sym(rng, amp);
    }
}

static void init_params(GptNet *n) {
    int L;
    fx amp_q = fx_mul(FX_ONE / 3, SQRT3);
    fx amp_tok = FX_ONE / 2;
    int i;
    init_vec(&n->rng, n->tok_e, GPT_V * GPT_C, amp_tok);
    init_vec(&n->rng, n->pos_e, GPT_T * GPT_C, amp_tok);
    for (L = 0; L < GPT_LMAX; L++) {
        init_vec(&n->rng, n->Wq + L * GPT_C * GPT_C, GPT_C * GPT_C, FX_ONE);
        init_vec(&n->rng, n->Wk + L * GPT_C * GPT_C, GPT_C * GPT_C, FX_ONE);
        init_vec(&n->rng, n->Wv + L * GPT_C * GPT_C, GPT_C * GPT_C, amp_q);
        init_vec(&n->rng, n->Wo + L * GPT_C * GPT_C, GPT_C * GPT_C, amp_q / 4);
        init_vec(&n->rng, n->W1 + L * GPT_C * GPT_MLP, GPT_C * GPT_MLP, amp_q);
        init_vec(&n->rng, n->W2 + L * GPT_MLP * GPT_C, GPT_MLP * GPT_C, amp_q / 4);
        for (i = 0; i < GPT_MLP; i++) {
            n->b1[L * GPT_MLP + i] = 0;
        }
        for (i = 0; i < GPT_C; i++) {
            n->b2[L * GPT_C + i] = 0;
            n->g1[L * GPT_C + i] = FX_ONE;
            n->d1[L * GPT_C + i] = 0;
            n->g2[L * GPT_C + i] = FX_ONE;
            n->d2[L * GPT_C + i] = 0;
        }
    }
    init_vec(&n->rng, n->Wout, GPT_C * GPT_V, amp_q);
    for (i = 0; i < GPT_C * GPT_V; i++) {
        n->Wout[i] = n->Wout[i] / 8;
    }
    for (i = 0; i < GPT_V; i++) {
        n->bout[i] = 0;
    }
}

static void load_batch(GptNet *n) {
    int s;
    int k;
    for (s = 0; s < GPT_B; s++) {
        int ex = n->cursor + s;
        if (ex >= n->n_ex) {
            ex = 0;
        }
        for (k = 0; k < GPT_T; k++) {
            n->xb[s * GPT_T + k] = s_in[ex][k];
            n->yb[s * GPT_T + k] = s_y[ex][k];
        }
    }
    for (k = 0; k < GPT_T; k++) {
        n->show_tok[k] = n->xb[k];
    }
}

static void step_w(fx *w, fx dw, fx lr) {
    s64 v = (s64)(*w) - (fx_mul(lr, dw) / STEP_DIV);
    if (v > W_CLAMP) {
        v = W_CLAMP;
    }
    if (v < -W_CLAMP) {
        v = -W_CLAMP;
    }
    *w = (fx)v;
}

static void lin_fwd(const fx *W, const fx *b, const fx *x, int fi, int fo, fx *y) {
    int o;
    int i;
    for (o = 0; o < fo; o++) {
        s64 acc = b ? b[o] : 0;
        for (i = 0; i < fi; i++) {
            acc += ((s64)x[i] * (s64)W[o * fi + i]) >> FX_SHIFT;
        }
        y[o] = fx_sat64(acc);
    }
}

static void lin_bwd(GptNet *n, fx *W, const fx *x, const fx *dy, int fi, int fo, fx *dx) {
    int o;
    int i;
    s64 acc[24];
    if (fi > 24) {
        fi = 24;
    }
    for (i = 0; i < fi; i++) {
        acc[i] = 0;
    }
    for (o = 0; o < fo; o++) {
        for (i = 0; i < fi; i++) {
            acc[i] += ((s64)W[o * fi + i] * (s64)dy[o]) >> FX_SHIFT;
            if (W == n->Wout && o == 0 && i == 0) {
                n->dbg_dw += fx_mul(x[i], dy[o]);
            }
        }
    }
    for (i = 0; i < fi; i++) {
        dx[i] = fx_sat64(acc[i]);
    }
}

static void lin_step(fx *W, fx *b, const fx *x, const fx *dy, int fi, int fo, fx lr) {
    int o;
    int i;
    for (o = 0; o < fo; o++) {
        for (i = 0; i < fi; i++) {
            step_w(&W[o * fi + i], fx_mul(x[i], dy[o]), lr);
        }
        if (b) {
            step_w(&b[o], dy[o], lr);
        }
    }
}

static void ln_fwd(const fx *x, const fx *gamma, const fx *beta, fx *y, fx *mean, fx *inv, int on) {
    int c;
    s64 sum;
    s64 vv;
    fx m;
    fx var;
    fx iv;
    if (!on) {
        for (c = 0; c < GPT_C; c++) {
            y[c] = x[c];
        }
        *mean = 0;
        *inv = FX_ONE;
        return;
    }
    sum = 0;
    for (c = 0; c < GPT_C; c++) {
        sum += x[c];
    }
    m = (fx)(sum / GPT_C);
    vv = 0;
    for (c = 0; c < GPT_C; c++) {
        fx d = x[c] - m;
        vv += (s64)d * (s64)d;
    }
    var = (fx)((vv / GPT_C) >> FX_SHIFT);
    iv = gpt_rsqrt(var + (FX_ONE / 64));
    for (c = 0; c < GPT_C; c++) {
        fx xh = fx_mul(x[c] - m, iv);
        y[c] = fx_mul(xh, gamma[c]) + beta[c];
    }
    *mean = m;
    *inv = iv;
}

static void ln_bwd(const fx *x, const fx *gamma, fx mean, fx inv, const fx *dy, fx *dx, int on) {
    int c;
    fx xhat[GPT_C];
    fx dxhat[GPT_C];
    s64 s1;
    s64 s2;
    if (!on) {
        for (c = 0; c < GPT_C; c++) {
            dx[c] = dy[c];
        }
        return;
    }
    s1 = 0;
    s2 = 0;
    for (c = 0; c < GPT_C; c++) {
        fx xh = fx_mul(x[c] - mean, inv);
        fx dh = fx_mul(dy[c], gamma[c]);
        xhat[c] = xh;
        dxhat[c] = dh;
        s1 += dh;
        s2 += fx_mul(dh, xh);
    }
    for (c = 0; c < GPT_C; c++) {
        s64 acc = (s64)GPT_C * dxhat[c] - s1 - (((s64)xhat[c] * s2) >> FX_SHIFT);
        dx[c] = fx_mul(inv, (fx)(acc / GPT_C));
    }
}

static void ln_step(fx *gamma, fx *beta, const fx *x, fx mean, fx inv, const fx *dy, fx lr) {
    int c;
    for (c = 0; c < GPT_C; c++) {
        fx xh = fx_mul(x[c] - mean, inv);
        step_w(&gamma[c], fx_mul(dy[c], xh), lr);
        step_w(&beta[c], dy[c], lr);
    }
}

static void qkv(const fx *h, const fx *W, fx *y) {
    int t;
    for (t = 0; t < GPT_T; t++) {
        lin_fwd(W, 0, h + t * GPT_C, GPT_C, GPT_C, y + t * GPT_C);
    }
}

static void attend(GptNet *n, int layer, const fx *src) {
    int nh = heads_of(&n->cfg);
    int hd = GPT_C / nh;
    fx sc = scale_of(&n->cfg);
    int h;
    int i;
    int j;
    int d;
    qkv(src, n->Wq + layer * GPT_C * GPT_C, s_q);
    qkv(src, n->Wk + layer * GPT_C * GPT_C, s_k);
    qkv(src, n->Wv + layer * GPT_C * GPT_C, s_v);
    for (h = 0; h < nh; h++) {
        int off = h * hd;
        for (i = 0; i < GPT_T; i++) {
            fx score[GPT_T];
            fx m = 0;
            fx sum;
            int any = 0;
            for (j = 0; j < GPT_T; j++) {
                s64 dot = 0;
                if (n->cfg.causal && j > i) {
                    score[j] = 0;
                    continue;
                }
                for (d = 0; d < hd; d++) {
                    dot += ((s64)s_q[i * GPT_C + off + d] * (s64)s_k[j * GPT_C + off + d]) >> FX_SHIFT;
                }
                score[j] = fx_mul(fx_sat64(dot), sc);
                if (!any || score[j] > m) {
                    m = score[j];
                }
                any = 1;
            }
            sum = 0;
            for (j = 0; j < GPT_T; j++) {
                fx e;
                if (n->cfg.causal && j > i) {
                    s_att[layer][h][i * GPT_T + j] = 0;
                    continue;
                }
                e = gpt_exp(score[j] - m);
                s_att[layer][h][i * GPT_T + j] = e;
                sum += e;
            }
            if (sum < 1) {
                sum = 1;
            }
            for (j = 0; j < GPT_T; j++) {
                if (n->cfg.causal && j > i) {
                    continue;
                }
                s_att[layer][h][i * GPT_T + j] = fx_div(s_att[layer][h][i * GPT_T + j], sum);
            }
        }
    }
    for (h = nh; h < GPT_HMAX; h++) {
        for (i = 0; i < GPT_T * GPT_T; i++) {
            s_att[layer][h][i] = 0;
        }
    }
}

static void mix_heads(GptNet *n, int layer, fx *mix) {
    int nh = heads_of(&n->cfg);
    int hd = GPT_C / nh;
    int h;
    int i;
    int j;
    int d;
    for (i = 0; i < GPT_T * GPT_C; i++) {
        mix[i] = 0;
    }
    for (h = 0; h < nh; h++) {
        int off = h * hd;
        for (i = 0; i < GPT_T; i++) {
            for (d = 0; d < hd; d++) {
                s64 acc = 0;
                for (j = 0; j < GPT_T; j++) {
                    acc += ((s64)s_att[layer][h][i * GPT_T + j] * (s64)s_v[j * GPT_C + off + d]) >> FX_SHIFT;
                }
                mix[i * GPT_C + off + d] = fx_sat64(acc);
            }
        }
    }
}

static void block_fwd(GptNet *n, int layer, const fx *x, fx *y) {
    int t;
    fx mix[GPT_T * GPT_C];
    fx ay[GPT_C];
    fx pre[GPT_MLP];
    for (t = 0; t < GPT_T * GPT_C; t++) {
        s_x[layer][t] = x[t];
    }
    for (t = 0; t < GPT_T; t++) {
        ln_fwd(x + t * GPT_C, n->g1 + layer * GPT_C, n->d1 + layer * GPT_C,
               s_h1[layer] + t * GPT_C, &s_mean1[layer][t], &s_inv1[layer][t], n->cfg.ln);
    }
    attend(n, layer, s_h1[layer]);
    mix_heads(n, layer, mix);
    for (t = 0; t < GPT_T; t++) {
        lin_fwd(n->Wo + layer * GPT_C * GPT_C, 0, mix + t * GPT_C, GPT_C, GPT_C, ay);
        for (int c = 0; c < GPT_C; c++) {
            fx v = ay[c];
            if (n->cfg.resid) {
                v += x[t * GPT_C + c];
            }
            s_x1[layer][t * GPT_C + c] = v;
        }
        ln_fwd(s_x1[layer] + t * GPT_C, n->g2 + layer * GPT_C, n->d2 + layer * GPT_C,
               s_h2[layer] + t * GPT_C, &s_mean2[layer][t], &s_inv2[layer][t], n->cfg.ln);
        lin_fwd(n->W1 + layer * GPT_C * GPT_MLP, n->b1 + layer * GPT_MLP,
                s_h2[layer] + t * GPT_C, GPT_C, GPT_MLP, pre);
        for (int k = 0; k < GPT_MLP; k++) {
            s_hid[layer][t * GPT_MLP + k] = gpt_tanh(pre[k]);
        }
        lin_fwd(n->W2 + layer * GPT_MLP * GPT_C, n->b2 + layer * GPT_C,
                s_hid[layer] + t * GPT_MLP, GPT_MLP, GPT_C, ay);
        for (int c = 0; c < GPT_C; c++) {
            fx v = ay[c];
            if (n->cfg.resid) {
                v += s_x1[layer][t * GPT_C + c];
            }
            y[t * GPT_C + c] = v;
        }
    }
}

static void paint_att(GptNet *n) {
    int nh = heads_of(&n->cfg);
    int h;
    int i;
    int j;
    int rows = 0;
    int spikes = 0;
    s64 leak = 0;
    for (h = 0; h < GPT_HMAX; h++) {
        for (i = 0; i < GPT_T; i++) {
            for (j = 0; j < GPT_T; j++) {
                fx a = (h < nh) ? s_att[0][h][i * GPT_T + j] : 0;
                int p = (int)(((s64)a * 255) / FX_ONE);
                if (p < 0) {
                    p = 0;
                }
                if (p > 255) {
                    p = 255;
                }
                n->att[h][i * GPT_T + j] = (u8)p;
            }
        }
    }
    for (h = 0; h < nh; h++) {
        for (i = 0; i < GPT_T; i++) {
            fx mx = 0;
            int legal = n->cfg.causal ? (i + 1) : GPT_T;
            for (j = 0; j < GPT_T; j++) {
                fx a = s_att[0][h][i * GPT_T + j];
                if (a > mx) {
                    mx = a;
                }
                if (j > i) {
                    leak += a;
                }
            }
            if (legal >= 4) {
                rows++;
                if (mx >= (FX_ONE * 9) / 10) {
                    spikes++;
                }
            }
        }
    }
    if (rows < 1) {
        rows = 1;
    }
    n->leak_pct = (u8)((leak / (nh * GPT_T)) * 100 / FX_ONE);
    if (leak > 0 && n->leak_pct == 0) {
        n->leak_pct = 1;
    }
    if (n->leak_pct > 100) {
        n->leak_pct = 100;
    }
    n->spike_pct = (u8)(spikes * 100 / rows);
}

static void forward_one(GptNet *n, int s, int record) {
    int t;
    int c;
    int L;
    int nL = layers_of(&n->cfg);
    fx cur[GPT_T * GPT_C];
    fx nxt[GPT_T * GPT_C];
    for (t = 0; t < GPT_T; t++) {
        int tok = n->xb[s * GPT_T + t];
        if (tok < 0 || tok >= GPT_V) {
            tok = 0;
        }
        for (c = 0; c < GPT_C; c++) {
            fx v = n->tok_e[tok * GPT_C + c];
            if (n->cfg.pos) {
                v += n->pos_e[t * GPT_C + c];
            }
            cur[t * GPT_C + c] = v;
        }
    }
    for (L = 0; L < nL; L++) {
        block_fwd(n, L, cur, nxt);
        for (t = 0; t < GPT_T * GPT_C; t++) {
            cur[t] = nxt[t];
        }
    }
    for (t = 0; t < GPT_T * GPT_C; t++) {
        s_final[t] = cur[t];
    }
    for (t = 0; t < GPT_T; t++) {
        lin_fwd(n->Wout, n->bout, cur + t * GPT_C, GPT_C, GPT_V, s_logit + t * GPT_V);
    }
    if (record) {
        paint_att(n);
        for (t = 0; t < GPT_T; t++) {
            n->show_tok[t] = n->xb[s * GPT_T + t];
        }
    }
}

static int pos_live(const GptNet *n, int s, int t) {
    return n->xb[s * GPT_T + t] != 0 || n->yb[s * GPT_T + t] != 0;
}

static int nlive_of(const GptNet *n, int s) {
    int t;
    int nlive = 0;
    for (t = 0; t < GPT_T; t++) {
        nlive += pos_live(n, s, t);
    }
    return nlive;
}

static int show_index(const GptNet *n) {
    int s;
    int best = 0;
    int bestn = -1;
    for (s = 0; s < GPT_B; s++) {
        int live = nlive_of(n, s);
        if (live > bestn) {
            bestn = live;
            best = s;
        }
    }
    return best;
}

static fx loss_one(GptNet *n, int s) {
    fx total = 0;
    int t;
    int nlive = 0;
    for (t = 0; t < GPT_T; t++) {
        fx *row = s_logit + t * GPT_V;
        int y = n->yb[s * GPT_T + t];
        fx m = row[0];
        fx sum = 0;
        fx l;
        int i;
        if (!pos_live(n, s, t)) {
            continue;
        }
        if (y < 0 || y >= GPT_V) {
            y = 0;
        }
        for (i = 1; i < GPT_V; i++) {
            if (row[i] > m) {
                m = row[i];
            }
        }
        for (i = 0; i < GPT_V; i++) {
            fx d = row[i] - m;
            if (d > -FX_FROM_INT(8)) {
                sum += gpt_exp(d);
            }
        }
        if (sum < FX_ONE) {
            sum = FX_ONE;
        }
        l = m + gpt_ln(sum) - row[y];
        if (l < 0) {
            l = 0;
        }
        if (l > LOSS_CAP) {
            l = LOSS_CAP;
        }
        total += l;
        nlive++;
    }
    if (nlive < 1) {
        return 0;
    }
    return (fx)(total / nlive);
}

static void dlogits(GptNet *n, int s, int t, int nlive, fx *g) {
    fx *row = s_logit + t * GPT_V;
    int y = n->yb[s * GPT_T + t];
    fx m = row[0];
    fx sum = 0;
    int i;
    if (!pos_live(n, s, t) || nlive < 1) {
        for (i = 0; i < GPT_V; i++) {
            g[i] = 0;
        }
        return;
    }
    if (y < 0 || y >= GPT_V) {
        y = 0;
    }
    for (i = 1; i < GPT_V; i++) {
        if (row[i] > m) {
            m = row[i];
        }
    }
    for (i = 0; i < GPT_V; i++) {
        fx d = row[i] - m;
        g[i] = d > -FX_FROM_INT(8) ? gpt_exp(d) : 0;
        sum += g[i];
    }
    if (sum < 1) {
        sum = 1;
    }
    for (i = 0; i < GPT_V; i++) {
        fx p = fx_div(g[i], sum);
        g[i] = (fx)((p - (i == y ? FX_ONE : 0)) / nlive);
    }
}

static void tanh_bwd(const fx *h, const fx *dh, fx *dpre, int n) {
    int i;
    for (i = 0; i < n; i++) {
        fx f = FX_ONE - fx_mul(h[i], h[i]);
        dpre[i] = fx_mul(dh[i], f);
    }
}

static void attn_bwd(GptNet *n, int layer, const fx *dy, fx *dh, int apply) {
    int nh = heads_of(&n->cfg);
    int hd = GPT_C / nh;
    fx sc = scale_of(&n->cfg);
    int t;
    int c;
    fx mix[GPT_T * GPT_C];
    fx dxq[GPT_C];
    fx dxk[GPT_C];
    fx dxv[GPT_C];
    fx *Wq = n->Wq + layer * GPT_C * GPT_C;
    fx *Wk = n->Wk + layer * GPT_C * GPT_C;
    fx *Wv = n->Wv + layer * GPT_C * GPT_C;
    fx *Wo = n->Wo + layer * GPT_C * GPT_C;
    qkv(s_h1[layer], Wq, s_q);
    qkv(s_h1[layer], Wk, s_k);
    qkv(s_h1[layer], Wv, s_v);
    mix_heads(n, layer, mix);
    for (t = 0; t < GPT_T; t++) {
        lin_bwd(n, Wo, mix + t * GPT_C, dy + t * GPT_C, GPT_C, GPT_C, s_dmix + t * GPT_C);
    }
    if (apply) {
        for (t = 0; t < GPT_T; t++) {
            lin_step(Wo, 0, mix + t * GPT_C, dy + t * GPT_C, GPT_C, GPT_C, n->lr);
        }
    }
    for (c = 0; c < GPT_T * GPT_C; c++) {
        s_dQ[c] = 0;
        s_dK[c] = 0;
        s_dV[c] = 0;
    }
    for (t = 0; t < GPT_T; t++) {
        int h;
        fx *dm = s_dmix + t * GPT_C;
        for (h = 0; h < nh; h++) {
            int off = h * hd;
            int j;
            int d;
            fx datt[GPT_T];
            fx dotp = 0;
            for (j = 0; j < GPT_T; j++) {
                s64 acc = 0;
                fx a = s_att[layer][h][t * GPT_T + j];
                for (d = 0; d < hd; d++) {
                    acc += ((s64)dm[off + d] * (s64)s_v[j * GPT_C + off + d]) >> FX_SHIFT;
                    s_dV[j * GPT_C + off + d] += fx_mul(a, dm[off + d]);
                }
                datt[j] = fx_sat64(acc);
                dotp += fx_mul(a, datt[j]);
            }
            for (j = 0; j < GPT_T; j++) {
                fx a = s_att[layer][h][t * GPT_T + j];
                fx ds;
                if (a == 0) {
                    continue;
                }
                ds = fx_mul(a, datt[j] - dotp);
                ds = fx_mul(ds, sc);
                for (d = 0; d < hd; d++) {
                    s_dQ[t * GPT_C + off + d] += fx_mul(ds, s_k[j * GPT_C + off + d]);
                    s_dK[j * GPT_C + off + d] += fx_mul(ds, s_q[t * GPT_C + off + d]);
                }
            }
        }
    }
    for (t = 0; t < GPT_T; t++) {
        fx dq[GPT_C];
        fx dk[GPT_C];
        fx dv[GPT_C];
        for (c = 0; c < GPT_C; c++) {
            dq[c] = fx_sat64(s_dQ[t * GPT_C + c]);
            dk[c] = fx_sat64(s_dK[t * GPT_C + c]);
            dv[c] = fx_sat64(s_dV[t * GPT_C + c]);
            s_qf[t * GPT_C + c] = dq[c];
            s_kf[t * GPT_C + c] = dk[c];
            s_vf[t * GPT_C + c] = dv[c];
        }
        lin_bwd(n, Wq, s_h1[layer] + t * GPT_C, dq, GPT_C, GPT_C, dxq);
        lin_bwd(n, Wk, s_h1[layer] + t * GPT_C, dk, GPT_C, GPT_C, dxk);
        lin_bwd(n, Wv, s_h1[layer] + t * GPT_C, dv, GPT_C, GPT_C, dxv);
        for (c = 0; c < GPT_C; c++) {
            dh[t * GPT_C + c] = fx_sat64((s64)dxq[c] + dxk[c] + dxv[c]);
        }
    }
    if (!apply) {
        return;
    }
    for (t = 0; t < GPT_T; t++) {
        lin_step(Wq, 0, s_h1[layer] + t * GPT_C, s_qf + t * GPT_C, GPT_C, GPT_C, n->lr);
        lin_step(Wk, 0, s_h1[layer] + t * GPT_C, s_kf + t * GPT_C, GPT_C, GPT_C, n->lr);
        lin_step(Wv, 0, s_h1[layer] + t * GPT_C, s_vf + t * GPT_C, GPT_C, GPT_C, n->lr);
    }
}

static void mlp_bwd(GptNet *n, int layer, const fx *dy, fx *dh, int apply) {
    int t;
    int k;
    fx dhid[GPT_MLP];
    fx dx[GPT_C];
    fx *W1 = n->W1 + layer * GPT_C * GPT_MLP;
    fx *W2 = n->W2 + layer * GPT_MLP * GPT_C;
    for (t = 0; t < GPT_T; t++) {
        lin_bwd(n, W2, s_hid[layer] + t * GPT_MLP, dy + t * GPT_C, GPT_MLP, GPT_C, dhid);
        tanh_bwd(s_hid[layer] + t * GPT_MLP, dhid, s_dpre + t * GPT_MLP, GPT_MLP);
        lin_bwd(n, W1, s_h2[layer] + t * GPT_C, s_dpre + t * GPT_MLP, GPT_C, GPT_MLP, dx);
        for (k = 0; k < GPT_C; k++) {
            dh[t * GPT_C + k] = dx[k];
        }
    }
    if (!apply) {
        return;
    }
    for (t = 0; t < GPT_T; t++) {
        lin_step(W2, n->b2 + layer * GPT_C, s_hid[layer] + t * GPT_MLP, dy + t * GPT_C, GPT_MLP, GPT_C, n->lr);
        lin_step(W1, n->b1 + layer * GPT_MLP, s_h2[layer] + t * GPT_C, s_dpre + t * GPT_MLP, GPT_C, GPT_MLP, n->lr);
    }
}

static void block_bwd(GptNet *n, int layer, fx *dx, int apply) {
    fx dmid[GPT_T * GPT_C];
    fx dh[GPT_T * GPT_C];
    fx dskip[GPT_T * GPT_C];
    fx row[GPT_C];
    int t;
    int c;
    mlp_bwd(n, layer, dx, dmid, apply);
    for (t = 0; t < GPT_T * GPT_C; t++) {
        dskip[t] = n->cfg.resid ? dx[t] : 0;
    }
    for (t = 0; t < GPT_T; t++) {
        ln_bwd(s_x1[layer] + t * GPT_C, n->g2 + layer * GPT_C,
               s_mean2[layer][t], s_inv2[layer][t], dmid + t * GPT_C, row, n->cfg.ln);
        for (c = 0; c < GPT_C; c++) {
            dh[t * GPT_C + c] = fx_sat64((s64)row[c] + dskip[t * GPT_C + c]);
        }
    }
    if (apply && n->cfg.ln) {
        for (t = 0; t < GPT_T; t++) {
            ln_step(n->g2 + layer * GPT_C, n->d2 + layer * GPT_C, s_x1[layer] + t * GPT_C,
                    s_mean2[layer][t], s_inv2[layer][t], dmid + t * GPT_C, n->lr);
        }
    }
    attn_bwd(n, layer, dh, dmid, apply);
    for (t = 0; t < GPT_T * GPT_C; t++) {
        dskip[t] = n->cfg.resid ? dh[t] : 0;
    }
    for (t = 0; t < GPT_T; t++) {
        ln_bwd(s_x[layer] + t * GPT_C, n->g1 + layer * GPT_C,
               s_mean1[layer][t], s_inv1[layer][t], dmid + t * GPT_C, row, n->cfg.ln);
        for (c = 0; c < GPT_C; c++) {
            dx[t * GPT_C + c] = fx_sat64((s64)row[c] + dskip[t * GPT_C + c]);
        }
    }
    if (apply && n->cfg.ln) {
        for (t = 0; t < GPT_T; t++) {
            ln_step(n->g1 + layer * GPT_C, n->d1 + layer * GPT_C, s_x[layer] + t * GPT_C,
                    s_mean1[layer][t], s_inv1[layer][t], dmid + t * GPT_C, n->lr);
        }
    }
}

static void backward_one(GptNet *n, int s, int apply) {
    fx dx[GPT_T * GPT_C];
    int t;
    int c;
    int L;
    int nL = layers_of(&n->cfg);
    int nlive = nlive_of(n, s);
    for (t = 0; t < GPT_T; t++) {
        fx row[GPT_C];
        dlogits(n, s, t, nlive, s_dlog + t * GPT_V);
        lin_bwd(n, n->Wout, s_final + t * GPT_C, s_dlog + t * GPT_V, GPT_C, GPT_V, row);
        for (c = 0; c < GPT_C; c++) {
            dx[t * GPT_C + c] = row[c];
        }
    }
    if (apply) {
        for (t = 0; t < GPT_T; t++) {
            lin_step(n->Wout, n->bout, s_final + t * GPT_C, s_dlog + t * GPT_V, GPT_C, GPT_V, n->lr);
        }
    }
    for (L = nL - 1; L >= 0; L--) {
        block_bwd(n, L, dx, apply);
    }
    if (!apply) {
        return;
    }
    for (t = 0; t < GPT_T; t++) {
        int tok = n->xb[s * GPT_T + t];
        if (tok < 0 || tok >= GPT_V) {
            tok = 0;
        }
        for (c = 0; c < GPT_C; c++) {
            step_w(&n->tok_e[(u32)tok * GPT_C + c], dx[t * GPT_C + c], n->lr);
            if (n->cfg.pos) {
                step_w(&n->pos_e[t * GPT_C + c], dx[t * GPT_C + c], n->lr);
            }
        }
    }
}

static int sample_tok(GptNet *n, const fx *logit) {
    fx m = logit[0];
    fx sum = 0;
    fx pick;
    fx acc = 0;
    int i;
    fx e[GPT_V];
    for (i = 1; i < GPT_V; i++) {
        if (logit[i] > m) {
            m = logit[i];
        }
    }
    for (i = 0; i < GPT_V; i++) {
        fx d = logit[i] - m;
        e[i] = d > -FX_FROM_INT(8) ? gpt_exp(d) : 0;
        sum += e[i];
    }
    if (sum < 1) {
        sum = 1;
    }
    pick = (fx)((rng_next(&n->rng) >> 8) & (FX_ONE - 1));
    pick = fx_mul(pick, sum);
    for (i = 0; i < GPT_V; i++) {
        acc += e[i];
        if (acc > pick) {
            return i;
        }
    }
    return GPT_V - 1;
}

static void forward_tokens(GptNet *n, const u8 *tok) {
    int t;
    for (t = 0; t < GPT_T; t++) {
        n->xb[t] = tok[t];
    }
    forward_one(n, 0, 0);
}

void gpt_reset(GptNet *n);

static void gpt_sample(GptNet *n) {
    int name;
    u8 saved[GPT_B * GPT_T];
    int t;
    for (t = 0; t < GPT_B * GPT_T; t++) {
        saved[t] = n->xb[t];
    }
    for (name = 0; name < GPT_NAMES; name++) {
        u8 tok[GPT_T];
        int step;
        int len = 0;
        int k;
        for (t = 0; t < GPT_T; t++) {
            tok[t] = 0;
        }
        n->say[name][0] = 0;
        n->say_stop[name] = 0;
        for (step = 0; step < GPT_NLEN; step++) {
            int next;
            forward_tokens(n, tok);
            next = sample_tok(n, s_logit + (GPT_T - 1) * GPT_V);
            if (next == 0) {
                if (len == 0) {
                    n->say[name][0] = '.';
                    n->say[name][1] = 0;
                }
                n->say_stop[name] = 1;
                break;
            }
            if (len < GPT_NLEN) {
                n->say[name][len++] = (char)('A' + next - 1);
                n->say[name][len] = 0;
            }
            for (k = 0; k < GPT_T - 1; k++) {
                tok[k] = tok[k + 1];
            }
            tok[GPT_T - 1] = (u8)next;
        }
    }
    for (t = 0; t < GPT_B * GPT_T; t++) {
        n->xb[t] = saved[t];
    }
}

static void push_curve(GptNet *n) {
    int i;
    if (n->curve_n < GPT_CURVE) {
        n->curve[n->curve_n++] = n->nll;
        return;
    }
    for (i = 0; i < GPT_CURVE - 1; i++) {
        n->curve[i] = n->curve[i + 1];
    }
    n->curve[GPT_CURVE - 1] = n->nll;
}

void gpt_reset(GptNet *n) {
    GptCfg cfg = n->cfg;
    build_examples();
    wipe(n, (int)sizeof(*n));
    n->cfg = cfg;
    n->rng = 0xC0FFEE01u;
    n->n_ex = s_nex;
    n->lr = k_lr[cfg.lr_i < 5 ? cfg.lr_i : 2];
    init_params(n);
    n->cursor = 0;
    load_batch(n);
    forward_one(n, show_index(n), 1);
    n->nll = loss_one(n, show_index(n));
    n->epoch = 0;
    gpt_sample(n);
    forward_one(n, show_index(n), 1);
}

int gpt_train_steps(GptNet *n, int batches) {
    int wrapped = 0;
    if (batches < 1) {
        batches = 1;
    }
    while (batches > 0) {
        int s;
        int show;
        load_batch(n);
        show = show_index(n);
        for (s = 0; s < GPT_B; s++) {
            fx batch;
            forward_one(n, s, s == show);
            batch = loss_one(n, s);
            n->epoch_sum += batch;
            n->epoch_seen++;
            n->nll = (fx)(n->epoch_sum / n->epoch_seen);
            backward_one(n, s, 1);
        }
        n->cursor += GPT_B;
        if (n->cursor >= n->n_ex) {
            n->cursor = 0;
            wrapped = 1;
            break;
        }
        batches--;
    }
    if (!wrapped) {
        return 0;
    }
    n->epoch_sum = 0;
    n->epoch_seen = 0;
    n->epoch++;
    push_curve(n);
    load_batch(n);
    forward_one(n, show_index(n), 1);
    gpt_sample(n);
    forward_one(n, show_index(n), 1);
    return 1;
}

int gpt_grad_ok(GptNet *n) {
    fx eps = FX_ONE / 16;
    fx w;
    fx l0 = 0;
    fx l1 = 0;
    fx num;
    int s;
    GptCfg cfg;
    gpt_default(&cfg);
    n->cfg = cfg;
    gpt_reset(n);
    load_batch(n);
    n->dbg_dw = 0;
    for (s = 0; s < GPT_B; s++) {
        forward_one(n, s, 0);
        l0 += loss_one(n, s);
        backward_one(n, s, 0);
    }
    l0 = (fx)(l0 / GPT_B);
    w = n->Wout[0];
    n->Wout[0] = w + eps;
    for (s = 0; s < GPT_B; s++) {
        forward_one(n, s, 0);
        l1 += loss_one(n, s);
    }
    l1 = (fx)(l1 / GPT_B);
    n->Wout[0] = w;
    num = fx_div(l1 - l0, eps);
    /* dbg_dw sums one slot over every position. The loss is the mean. */
    if (n->dbg_dw == 0) {
        return 0;
    }
    if (fx_abs(num - n->dbg_dw / STEP_DIV) < (FX_ONE / 20) + fx_abs(num) / 4) {
        return 1;
    }
    return 0;
}
