#include "wn.h"
#include "fx.h"
#include "act_lut.h"

#define LN2 45426
#define SQRT3 113512
#define W_CLAMP FX_FROM_INT(6)
#define LOSS_CAP FX_FROM_INT(12)

static const fx k_lr[5] = {
    FX_ONE / 2, FX_ONE / 5, FX_ONE / 10, FX_ONE / 20, FX_ONE / 50
};

static const char *const k_names[] = {
    "anna", "lana", "nana", "emma", "ella", "leah",
    "noah", "liam", "milo", "otto", "theo", "nina",
    "lena", "leo",  "mia",  "eva"
};
#define N_NAMES 16

static u8 s_ctx[160][WN_BLK];
static u8 s_y[160];
static int s_nex;
static fx s_dc[WN_V * WN_E];
static fx s_dx[WN_BLK * WN_E];
static fx s_dh[WN_H * 2];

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

fx wn_ln(fx x) {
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

fx wn_exp(fx x) {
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

fx wn_tanh(fx x) {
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

static void build_examples(void) {
    int name;
    int count = 0;
    if (s_nex) {
        return;
    }
    for (name = 0; name < N_NAMES; name++) {
        u8 seq[20];
        int len = 0;
        int i;
        const char *s = k_names[name];
        seq[len++] = 0;
        while (*s && len < 16) {
            char ch = *s++;
            if (ch >= 'a' && ch <= 'z') {
                seq[len++] = (u8)(ch - 'a' + 1);
            }
        }
        seq[len++] = 0;
        for (i = 1; i < len && count < 160; i++) {
            int k;
            for (k = 0; k < WN_BLK; k++) {
                int src = i - WN_BLK + k;
                s_ctx[count][k] = src >= 0 ? seq[src] : 0;
            }
            s_y[count] = seq[i];
            count++;
        }
    }
    while (count % WN_B != 0 && count < 160) {
        int k;
        for (k = 0; k < WN_BLK; k++) {
            s_ctx[count][k] = s_ctx[count - WN_B][k];
        }
        s_y[count] = s_y[count - WN_B];
        count++;
    }
    s_nex = count;
}

int wn_nex(void) {
    build_examples();
    return s_nex;
}

void wn_default(WnCfg *c) {
    c->tree = 1;
    c->tanh_bw = PATCH_OK;
    c->emb_bw = PATCH_OK;
    c->loss_bw = PATCH_OK;
    c->lin_bw = PATCH_OK;
    c->lr_i = 0;
}

static void init_mat(u32 *rng, fx *w, int n, int fan) {
    int i;
    fx std;
    fx amp;
    if (fan < 1) {
        fan = 1;
    }
    if (fan <= 4) {
        std = FX_ONE / 2;
    } else if (fan <= 8) {
        std = FX_ONE / 3;
    } else if (fan <= 16) {
        std = FX_ONE / 4;
    } else {
        std = FX_ONE / 6;
    }
    amp = fx_mul(std, SQRT3);
    for (i = 0; i < n; i++) {
        w[i] = rand_sym(rng, amp);
    }
}

static void init_params(WnNet *n) {
    int i;
    init_mat(&n->rng, n->C, WN_V * WN_E, 4);
    init_mat(&n->rng, n->W1, WN_E * 2 * WN_H, WN_E * 2);
    init_mat(&n->rng, n->W2, WN_H * 2 * WN_H, WN_H * 2);
    init_mat(&n->rng, n->W3, WN_H * 2 * WN_H, WN_H * 2);
    init_mat(&n->rng, n->Wo, WN_H * WN_V, WN_H);
    init_mat(&n->rng, n->Wf, WN_BLK * WN_E * WN_H, WN_BLK * WN_E);
    for (i = 0; i < WN_H; i++) {
        n->b1[i] = 0;
        n->b2[i] = 0;
        n->b3[i] = 0;
        n->bf[i] = 0;
    }
    for (i = 0; i < WN_V; i++) {
        n->bo[i] = 0;
    }
    /* Keep the output small so the first loss sits near ln(27). */
    for (i = 0; i < WN_H * WN_V; i++) {
        n->Wo[i] = n->Wo[i] / 8;
    }
}

static void load_batch(WnNet *n) {
    int s;
    for (s = 0; s < WN_B; s++) {
        int ex = n->cursor + s;
        int k;
        if (ex >= n->n_ex) {
            ex = 0;
        }
        for (k = 0; k < WN_BLK; k++) {
            n->ctxb[s * WN_BLK + k] = s_ctx[ex][k];
        }
        n->yb[s] = s_y[ex];
    }
    for (s = 0; s < WN_BLK; s++) {
        n->show_ctx[s] = n->ctxb[s];
    }
}

static u8 mag_of(fx v) {
    fx a = fx_abs(v);
    int m = (int)(((s64)a * 15) / FX_ONE);
    if (m > 15) {
        m = 15;
    }
    if (m < 1 && a > 0) {
        m = 1;
    }
    return (u8)m;
}

static void embed_batch(WnNet *n) {
    int s;
    int i;
    for (s = 0; s < WN_B; s++) {
        for (i = 0; i < WN_BLK; i++) {
            unsigned tok = n->ctxb[s * WN_BLK + i];
            const fx *src;
            fx *dst;
            if (tok >= (unsigned)WN_V) {
                tok = 0;
            }
            src = n->C + tok * WN_E;
            dst = n->eact + (s * WN_BLK + i) * WN_E;
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = src[3];
        }
    }
}

static void lin_fwd(const fx *W, const fx *b, const fx *x, int fi, int fo, fx *pre) {
    int o;
    int i;
    for (o = 0; o < fo; o++) {
        s64 acc = b ? b[o] : 0;
        for (i = 0; i < fi; i++) {
            acc += ((s64)x[i] * (s64)W[o * fi + i]) >> FX_SHIFT;
        }
        pre[o] = fx_sat64(acc);
    }
}

static void tanh_n(const fx *pre, fx *h, int n) {
    int i;
    for (i = 0; i < n; i++) {
        h[i] = wn_tanh(pre[i]);
    }
}

static void forward(WnNet *n) {
    int s;
    int k;
    fx cat[WN_H * 2];
    fx pre[WN_H];
    embed_batch(n);
    if (!n->cfg.tree) {
        for (s = 0; s < WN_B; s++) {
            lin_fwd(n->Wf, n->bf, &n->eact[s * WN_BLK * WN_E], WN_BLK * WN_E, WN_H, pre);
            tanh_n(pre, &n->hf[s * WN_H], WN_H);
            lin_fwd(n->Wo, n->bo, &n->hf[s * WN_H], WN_H, WN_V, &n->logits[s * WN_V]);
        }
        return;
    }
    for (s = 0; s < WN_B; s++) {
        for (k = 0; k < 4; k++) {
            int d;
            for (d = 0; d < WN_E; d++) {
                cat[d] = n->eact[(s * WN_BLK + 2 * k) * WN_E + d];
                cat[WN_E + d] = n->eact[(s * WN_BLK + 2 * k + 1) * WN_E + d];
            }
            lin_fwd(n->W1, n->b1, cat, WN_E * 2, WN_H, pre);
            tanh_n(pre, &n->h1[(s * 4 + k) * WN_H], WN_H);
        }
        for (k = 0; k < 2; k++) {
            int d;
            for (d = 0; d < WN_H; d++) {
                cat[d] = n->h1[(s * 4 + 2 * k) * WN_H + d];
                cat[WN_H + d] = n->h1[(s * 4 + 2 * k + 1) * WN_H + d];
            }
            lin_fwd(n->W2, n->b2, cat, WN_H * 2, WN_H, pre);
            tanh_n(pre, &n->h2[(s * 2 + k) * WN_H], WN_H);
        }
        for (k = 0; k < WN_H; k++) {
            cat[k] = n->h2[(s * 2) * WN_H + k];
            cat[WN_H + k] = n->h2[(s * 2 + 1) * WN_H + k];
        }
        lin_fwd(n->W3, n->b3, cat, WN_H * 2, WN_H, pre);
        tanh_n(pre, &n->h3[s * WN_H], WN_H);
        lin_fwd(n->Wo, n->bo, &n->h3[s * WN_H], WN_H, WN_V, &n->logits[s * WN_V]);
    }
}

static fx loss_of(WnNet *n) {
    fx total = 0;
    int s;
    for (s = 0; s < WN_B; s++) {
        fx *row = &n->logits[s * WN_V];
        fx m = row[0];
        fx sum = 0;
        fx l;
        int i;
        for (i = 1; i < WN_V; i++) {
            if (row[i] > m) {
                m = row[i];
            }
        }
        for (i = 0; i < WN_V; i++) {
            fx d = row[i] - m;
            if (d > -FX_FROM_INT(8)) {
                sum += wn_exp(d);
            }
        }
        if (sum < FX_ONE) {
            sum = FX_ONE;
        }
        l = m + wn_ln(sum) - row[n->yb[s]];
        if (l < 0) {
            l = 0;
        }
        if (l > LOSS_CAP) {
            l = LOSS_CAP;
        }
        total += l;
    }
    return (fx)(total / WN_B);
}

static void dlogits(WnNet *n, int s, fx *g) {
    fx *row = &n->logits[s * WN_V];
    fx m = row[0];
    fx sum = 0;
    int i;
    int y = n->yb[s];
    for (i = 1; i < WN_V; i++) {
        if (row[i] > m) {
            m = row[i];
        }
    }
    for (i = 0; i < WN_V; i++) {
        fx d = row[i] - m;
        g[i] = d > -FX_FROM_INT(8) ? wn_exp(d) : 0;
        sum += g[i];
    }
    if (sum < 1) {
        sum = 1;
    }
    for (i = 0; i < WN_V; i++) {
        fx p = fx_div(g[i], sum);
        fx dl = p - (i == y ? FX_ONE : 0);
        if (n->cfg.loss_bw == PATCH_SIGN) {
            dl = -dl;
        }
        g[i] = dl;
    }
}

static void lin_bwd(WnNet *n, fx *W, fx *b, const fx *x, const fx *dpre, int fi, int fo, fx *dx, int apply) {
    int o;
    int i;
    int drop = n->cfg.lin_bw == PATCH_DROP_DX;
    s64 dxacc[32];
    if (fi > 32) {
        fi = 32;
    }
    for (i = 0; i < fi; i++) {
        dxacc[i] = 0;
    }
    for (o = 0; o < fo; o++) {
        fx db = dpre[o];
        for (i = 0; i < fi; i++) {
            fx dw = fx_mul(x[i], dpre[o]);
            s64 w;
            if (!drop) {
                dxacc[i] += ((s64)W[o * fi + i] * (s64)dpre[o]) >> FX_SHIFT;
            }
            if (o == 0 && i == 0 && W == n->Wo) {
                n->dbg_dw += dw;
            }
            if (!apply) {
                continue;
            }
            {
                fx step = fx_mul(n->lr, dw);
                if (n->cfg.loss_bw != PATCH_BAD_SCALE) {
                    step = (fx)(step / WN_B);
                }
                w = (s64)W[o * fi + i] - step;
            }
            if (w > W_CLAMP) {
                w = W_CLAMP;
            }
            if (w < -W_CLAMP) {
                w = -W_CLAMP;
            }
            W[o * fi + i] = (fx)w;
        }
        if (apply && b) {
            s64 nb = (s64)b[o] - (fx_mul(n->lr, db) / (n->cfg.loss_bw == PATCH_BAD_SCALE ? 1 : WN_B));
            if (nb > W_CLAMP) {
                nb = W_CLAMP;
            }
            if (nb < -W_CLAMP) {
                nb = -W_CLAMP;
            }
            b[o] = (fx)nb;
        }
    }
    for (i = 0; i < fi; i++) {
        dx[i] = fx_sat64(dxacc[i]);
    }
}

static void tanh_bwd(const fx *h, const fx *dh, fx *dpre, int n, int mode) {
    int i;
    for (i = 0; i < n; i++) {
        fx g = dh[i];
        if (mode != PATCH_SKIP_SQ) {
            fx f = FX_ONE - fx_mul(h[i], h[i]);
            g = fx_mul(g, f);
        }
        if (mode == PATCH_SIGN) {
            g = -g;
        }
        dpre[i] = g;
    }
}

static void add_emb(WnNet *n, int tok, const fx *dx, int apply) {
    int d;
    if (tok < 0 || tok >= WN_V) {
        tok = 0;
    }
    for (d = 0; d < WN_E; d++) {
        if (n->cfg.emb_bw == PATCH_NO_ACCUM) {
            s_dc[tok * WN_E + d] = dx[d];
        } else {
            s_dc[tok * WN_E + d] += dx[d];
        }
    }
    (void)apply;
}

static u8 mean_mag(const fx *v, int n) {
    s64 s = 0;
    int i;
    if (n < 1) {
        return 0;
    }
    for (i = 0; i < n; i++) {
        s += fx_abs(v[i]);
    }
    return mag_of(fx_sat64(s / n));
}

static void paint(WnNet *n) {
    int i;
    int s = 0;
    for (i = 0; i < WN_BLK; i++) {
        n->show_ctx[i] = n->ctxb[i];
    }
    if (!n->cfg.tree) {
        n->mag[0] = mean_mag(&n->hf[s * WN_H], WN_H);
        for (i = 1; i < WN_NODES; i++) {
            n->mag[i] = 0;
        }
        for (i = 0; i < WN_BLK; i++) {
            n->mag[7 + i] = mean_mag(&n->eact[i * WN_E], WN_E);
        }
        return;
    }
    n->mag[0] = mean_mag(&n->h3[s * WN_H], WN_H);
    n->mag[1] = mean_mag(&n->h2[(s * 2) * WN_H], WN_H);
    n->mag[2] = mean_mag(&n->h2[(s * 2 + 1) * WN_H], WN_H);
    for (i = 0; i < 4; i++) {
        n->mag[3 + i] = mean_mag(&n->h1[(s * 4 + i) * WN_H], WN_H);
    }
    for (i = 0; i < WN_BLK; i++) {
        n->mag[7 + i] = mean_mag(&n->eact[i * WN_E], WN_E);
    }
}

static void backward(WnNet *n, int apply) {
    int s;
    int i;
    fx g[WN_V];
    fx dh[WN_H];
    fx dpre[WN_H];
    fx cat[WN_H * 2];
    fx dxcat[WN_H * 2];
    wipe(s_dc, (int)sizeof(s_dc));
    n->dbg_dw = 0;
    for (i = 0; i < WN_NODES; i++) {
        n->gmag[i] = 0;
    }
    for (s = 0; s < WN_B; s++) {
        dlogits(n, s, g);
        if (!n->cfg.tree) {
            lin_bwd(n, n->Wo, n->bo, &n->hf[s * WN_H], g, WN_H, WN_V, dh, apply);
            tanh_bwd(&n->hf[s * WN_H], dh, dpre, WN_H, n->cfg.tanh_bw);
            lin_bwd(n, n->Wf, n->bf, &n->eact[s * WN_BLK * WN_E], dpre, WN_BLK * WN_E, WN_H, s_dx, apply);
            n->gmag[0] = mean_mag(dh, WN_H);
            for (i = 0; i < WN_BLK; i++) {
                add_emb(n, n->ctxb[s * WN_BLK + i], &s_dx[i * WN_E], apply);
                if (s == 0) {
                    n->gmag[7 + i] = mean_mag(&s_dx[i * WN_E], WN_E);
                }
            }
            continue;
        }
        lin_bwd(n, n->Wo, n->bo, &n->h3[s * WN_H], g, WN_H, WN_V, dh, apply);
        if (s == 0) {
            n->gmag[0] = mean_mag(dh, WN_H);
        }
        tanh_bwd(&n->h3[s * WN_H], dh, dpre, WN_H, n->cfg.tanh_bw);
        for (i = 0; i < WN_H; i++) {
            cat[i] = n->h2[(s * 2) * WN_H + i];
            cat[WN_H + i] = n->h2[(s * 2 + 1) * WN_H + i];
        }
        lin_bwd(n, n->W3, n->b3, cat, dpre, WN_H * 2, WN_H, dxcat, apply);
        if (s == 0) {
            n->gmag[1] = mean_mag(dxcat, WN_H);
            n->gmag[2] = mean_mag(dxcat + WN_H, WN_H);
        }
        tanh_bwd(&n->h2[(s * 2) * WN_H], dxcat, dpre, WN_H, n->cfg.tanh_bw);
        tanh_bwd(&n->h2[(s * 2 + 1) * WN_H], dxcat + WN_H, dh, WN_H, n->cfg.tanh_bw);
        /* dpre is left child, dh is right child of tier 2. Each splits into two h1 nodes. */
        {
            int child;
            fx *ups[2];
            ups[0] = dpre;
            ups[1] = dh;
            for (child = 0; child < 2; child++) {
                int left = child * 2;
                for (i = 0; i < WN_H; i++) {
                    cat[i] = n->h1[(s * 4 + left) * WN_H + i];
                    cat[WN_H + i] = n->h1[(s * 4 + left + 1) * WN_H + i];
                }
                lin_bwd(n, n->W2, n->b2, cat, ups[child], WN_H * 2, WN_H, dxcat, apply);
                if (s == 0) {
                    n->gmag[3 + left] = mean_mag(dxcat, WN_H);
                    n->gmag[3 + left + 1] = mean_mag(dxcat + WN_H, WN_H);
                }
                tanh_bwd(&n->h1[(s * 4 + left) * WN_H], dxcat, s_dh, WN_H, n->cfg.tanh_bw);
                tanh_bwd(&n->h1[(s * 4 + left + 1) * WN_H], dxcat + WN_H, s_dh + WN_H, WN_H, n->cfg.tanh_bw);
                {
                    int arm;
                    for (arm = 0; arm < 2; arm++) {
                        int leaf0 = (left + arm) * 2;
                        for (i = 0; i < WN_E; i++) {
                            cat[i] = n->eact[(s * WN_BLK + leaf0) * WN_E + i];
                            cat[WN_E + i] = n->eact[(s * WN_BLK + leaf0 + 1) * WN_E + i];
                        }
                        lin_bwd(n, n->W1, n->b1, cat, s_dh + arm * WN_H, WN_E * 2, WN_H, dxcat, apply);
                        add_emb(n, n->ctxb[s * WN_BLK + leaf0], dxcat, apply);
                        add_emb(n, n->ctxb[s * WN_BLK + leaf0 + 1], dxcat + WN_E, apply);
                        if (s == 0) {
                            n->gmag[7 + leaf0] = mean_mag(dxcat, WN_E);
                            n->gmag[7 + leaf0 + 1] = mean_mag(dxcat + WN_E, WN_E);
                        }
                    }
                }
            }
        }
    }
    if (apply) {
        for (i = 0; i < WN_V * WN_E; i++) {
            fx step = fx_mul(n->lr, s_dc[i]);
            s64 w;
            if (n->cfg.loss_bw != PATCH_BAD_SCALE) {
                step = (fx)(step / WN_B);
            }
            w = (s64)n->C[i] - step;
            if (w > W_CLAMP) {
                w = W_CLAMP;
            }
            if (w < -W_CLAMP) {
                w = -W_CLAMP;
            }
            n->C[i] = w;
        }
    }
}

static void push_curve(WnNet *n) {
    int i;
    if (n->curve_n < WN_CURVE) {
        n->curve[n->curve_n++] = n->nll;
        return;
    }
    for (i = 0; i < WN_CURVE - 1; i++) {
        n->curve[i] = n->curve[i + 1];
    }
    n->curve[WN_CURVE - 1] = n->nll;
}

static int sample_tok(WnNet *n, const fx *logit) {
    fx m = logit[0];
    fx sum = 0;
    fx pick;
    fx c = 0;
    int i;
    fx e[WN_V];
    for (i = 1; i < WN_V; i++) {
        if (logit[i] > m) {
            m = logit[i];
        }
    }
    for (i = 0; i < WN_V; i++) {
        fx d = logit[i] - m;
        e[i] = d > -FX_FROM_INT(8) ? wn_exp(d) : 0;
        sum += e[i];
    }
    if (sum < 1) {
        sum = 1;
    }
    pick = (fx)((rng_next(&n->rng) >> 8) & (FX_ONE - 1));
    pick = fx_mul(pick, sum);
    for (i = 0; i < WN_V; i++) {
        c += e[i];
        if (c > pick) {
            return i;
        }
    }
    return WN_V - 1;
}

static void forward_one(WnNet *n, const u8 *ctx, fx *logit) {
    int i;
    int saved_tree = n->cfg.tree;
    for (i = 0; i < WN_BLK; i++) {
        n->ctxb[i] = ctx[i];
    }
    /* Reuse batch slot 0 only. Other slots keep stale ctx; the one-row
       path writes logits[0]. */
    embed_batch(n);
    if (!saved_tree) {
        fx pre[WN_H];
        lin_fwd(n->Wf, n->bf, n->eact, WN_BLK * WN_E, WN_H, pre);
        tanh_n(pre, n->hf, WN_H);
        lin_fwd(n->Wo, n->bo, n->hf, WN_H, WN_V, logit);
        return;
    }
    {
        int k;
        fx cat[WN_H * 2];
        fx pre[WN_H];
        fx h1[4 * WN_H];
        fx h2[2 * WN_H];
        fx h3[WN_H];
        for (k = 0; k < 4; k++) {
            int d;
            for (d = 0; d < WN_E; d++) {
                cat[d] = n->eact[(2 * k) * WN_E + d];
                cat[WN_E + d] = n->eact[(2 * k + 1) * WN_E + d];
            }
            lin_fwd(n->W1, n->b1, cat, WN_E * 2, WN_H, pre);
            tanh_n(pre, &h1[k * WN_H], WN_H);
        }
        for (k = 0; k < 2; k++) {
            int d;
            for (d = 0; d < WN_H; d++) {
                cat[d] = h1[(2 * k) * WN_H + d];
                cat[WN_H + d] = h1[(2 * k + 1) * WN_H + d];
            }
            lin_fwd(n->W2, n->b2, cat, WN_H * 2, WN_H, pre);
            tanh_n(pre, &h2[k * WN_H], WN_H);
        }
        for (k = 0; k < WN_H; k++) {
            cat[k] = h2[k];
            cat[WN_H + k] = h2[WN_H + k];
        }
        lin_fwd(n->W3, n->b3, cat, WN_H * 2, WN_H, pre);
        tanh_n(pre, h3, WN_H);
        lin_fwd(n->Wo, n->bo, h3, WN_H, WN_V, logit);
    }
}

void wn_sample(WnNet *n) {
    int name;
    for (name = 0; name < WN_NAMES; name++) {
        u8 ctx[WN_BLK];
        int step;
        int len = 0;
        int k;
        fx logit[WN_V];
        for (k = 0; k < WN_BLK; k++) {
            ctx[k] = 0;
        }
        n->say[name][0] = 0;
        n->say_stop[name] = 0;
        for (step = 0; step < WN_NLEN; step++) {
            int tok;
            forward_one(n, ctx, logit);
            tok = sample_tok(n, logit);
            for (k = 0; k < WN_BLK - 1; k++) {
                ctx[k] = ctx[k + 1];
            }
            ctx[WN_BLK - 1] = (u8)tok;
            if (tok == 0) {
                if (len == 0) {
                    n->say[name][0] = '.';
                    n->say[name][1] = 0;
                }
                n->say_stop[name] = 1;
                break;
            }
            n->say[name][len++] = (char)('A' + tok - 1);
            n->say[name][len] = 0;
        }
    }
}

void wn_reset(WnNet *n) {
    WnCfg cfg = n->cfg;
    build_examples();
    wipe(n, (int)sizeof(*n));
    n->cfg = cfg;
    n->rng = 0xC0FFEE01u;
    n->n_ex = s_nex;
    n->lr = k_lr[cfg.lr_i < 5 ? cfg.lr_i : 2];
    init_params(n);
    n->cursor = 0;
    load_batch(n);
    forward(n);
    n->nll = loss_of(n);
    paint(n);
    n->epoch = 0;
    wn_sample(n);
}

int wn_train_steps(WnNet *n, int batches) {
    int wrapped = 0;
    if (batches < 1) {
        batches = 1;
    }
    while (batches > 0) {
        fx batch;
        load_batch(n);
        forward(n);
        batch = loss_of(n);
        n->epoch_sum += batch;
        n->epoch_seen++;
        n->nll = (fx)(n->epoch_sum / n->epoch_seen);
        backward(n, 1);
        paint(n);
        n->cursor += WN_B;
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
    paint(n);
    wn_sample(n);
    return 1;
}

int wn_grad_ok(WnNet *n) {
    fx eps = FX_ONE / 16;
    fx w;
    fx l0;
    fx l1;
    fx num;
    WnCfg cfg;
    wn_default(&cfg);
    n->cfg = cfg;
    wn_reset(n);
    load_batch(n);
    forward(n);
    l0 = loss_of(n);
    backward(n, 0);
    w = n->Wo[0];
    n->Wo[0] = w + eps;
    forward(n);
    l1 = loss_of(n);
    n->Wo[0] = w;
    num = fx_div(l1 - l0, eps);
    /* dbg_dw is the summed per-example gradient. The loss is the batch mean. */
    if (fx_abs(num - n->dbg_dw / WN_B) < (FX_ONE / 20) + fx_abs(num) / 4) {
        return 1;
    }
    return 0;
}
