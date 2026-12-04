#include "net.h"
#include "fx.h"
#include "act_lut.h"

#define LN2    45426
#define LN10   150902
#define SQRT2  92682
#define SQRT3  113512
#define RSQRT2 46341
#define GAIN53 109227
#define FAN12  227023
#define FAN8   185363
#define W_CLAMP FX_FROM_INT(8)
#define LOSS_CAP FX_FROM_INT(20)

static const fx k_lr[5] = {
    FX_ONE + FX_HALF,
    FX_ONE / 2,
    FX_ONE / 10,
    FX_ONE / 50,
    FX_ONE / 100
};
static const fx k_mom[3] = { 0, FX_ONE / 20, FX_ONE };
static const fx k_gain[4] = { FX_HALF, FX_ONE, GAIN53, FX_FROM_INT(3) };

static const char *const k_names[] = {
    "anna", "lana", "nana", "emma", "ella", "leah",
    "noah", "liam", "milo", "otto", "theo", "nina",
    "lena", "leo",  "mia",  "eva"
};
#define N_NAMES 16

static u8 s_seen[ACT_H][ACT_W];
static u8 s_ctx[160][ACT_BLOCK];
static u8 s_y[160];
static int s_nex;
static fx s_g0[ACT_B * ACT_VOCAB];
static fx s_g1[ACT_B * ACT_VOCAB];
static fx s_bn[ACT_B * ACT_W];
static fx s_dw[ACT_VOCAB * ACT_W];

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

fx act_ln(fx x) {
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

fx act_exp(fx x) {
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

fx act_tanh(fx x) {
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

fx act_rsqrt(fx x) {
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

fx act_log10(fx x) {
    if (x <= 0) {
        return -FX_FROM_INT(8);
    }
    return fx_div(act_ln(x), LN10);
}

static int fan_in(int li) {
    return li == 0 ? ACT_IN : ACT_W;
}

static int fan_out(const ActNet *n, int li) {
    return li == n->cfg.n_hid ? ACT_VOCAB : ACT_W;
}

static fx sqrt_fan(int fan) {
    return fan <= ACT_W ? FAN8 : FAN12;
}

static fx rand_sym(u32 *rng, fx amp) {
    fx u = (fx)((rng_next(rng) >> 8) & (FX_ONE - 1));
    fx s = (u << 1) - FX_ONE;
    return fx_mul(s, amp);
}

static void wipe_bytes(void *p, int n) {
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
        u8 seq[16];
        int len = 0;
        int i;
        const char *s = k_names[name];
        seq[len++] = 0;
        while (*s && len < 14) {
            char ch = *s++;
            if (ch >= 'a' && ch <= 'z') {
                seq[len++] = (u8)(ch - 'a' + 1);
            }
        }
        seq[len++] = 0;
        for (i = 1; i < len && count < 160; i++) {
            int k;
            for (k = 0; k < ACT_BLOCK; k++) {
                int src = i - ACT_BLOCK + k;
                s_ctx[count][k] = src >= 0 ? seq[src] : 0;
            }
            s_y[count] = seq[i];
            count++;
        }
    }
    while (count % ACT_B != 0 && count < 160) {
        int k;
        for (k = 0; k < ACT_BLOCK; k++) {
            s_ctx[count][k] = s_ctx[count - ACT_B][k];
        }
        s_y[count] = s_y[count - ACT_B];
        count++;
    }
    s_nex = count;
}

int act_nex(void) {
    build_examples();
    return s_nex;
}

void act_default(ActCfg *c) {
    c->n_hid = ACT_H;
    c->act = ACT_TANH;
    c->init_h = INIT_KAIMING;
    c->init_out = INIT_SMALL;
    c->use_bias = 1;
    c->bn = 0;
    c->mom_i = 1;
    c->gain_i = 1;
    c->lr_i = 2;
}

static fx layer_std(const ActNet *n, int li) {
    fx gain = k_gain[n->cfg.gain_i < 4 ? n->cfg.gain_i : 1];
    if (li == n->cfg.n_hid) {
        if (n->cfg.init_out == INIT_SMALL) {
            return FX_ONE / 10;
        }
        /* Narrow net: std 1 still looks almost uniform. std 4 makes the
           first loss obviously too sure of itself. */
        return FX_FROM_INT(4);
    }
    if (n->cfg.init_h == INIT_KAIMING) {
        fx base = n->cfg.act == ACT_RELU ? SQRT2 : GAIN53;
        return fx_div(fx_mul(base, gain), sqrt_fan(fan_in(li)));
    }
    return fx_mul(gain, FX_FROM_INT(2));
}

static void init_params(ActNet *n) {
    int li;
    int i;
    for (i = 0; i < ACT_VOCAB * ACT_EMB; i++) {
        n->emb[i] = rand_sym(&n->rng, FX_ONE / 2);
    }
    for (li = 0; li <= n->cfg.n_hid && li < ACT_L; li++) {
        int fi = fan_in(li);
        int fo = fan_out(n, li);
        int o;
        int k;
        fx std = layer_std(n, li);
        fx amp = fx_mul(std, SQRT3);
        for (o = 0; o < fo; o++) {
            for (k = 0; k < fi; k++) {
                n->W[li][o * fi + k] = rand_sym(&n->rng, amp);
            }
            if (li == n->cfg.n_hid && n->cfg.init_out != INIT_SMALL) {
                n->b[li][o] = rand_sym(&n->rng, FX_ONE);
            } else {
                n->b[li][o] = 0;
            }
        }
    }
    for (li = 0; li < n->cfg.n_hid && li < ACT_H; li++) {
        for (i = 0; i < ACT_W; i++) {
            n->gamma[li][i] = FX_ONE;
            n->beta[li][i] = 0;
            n->rmean[li][i] = 0;
            n->rvar[li][i] = FX_ONE;
        }
    }
}

static void fill_input(ActNet *n, int s) {
    int k;
    int d;
    for (k = 0; k < ACT_BLOCK; k++) {
        int tok = n->ctxb[s][k];
        if (tok < 0 || tok >= ACT_VOCAB) {
            tok = 0;
        }
        for (d = 0; d < ACT_EMB; d++) {
            n->hin[0][s * ACT_W + k * ACT_EMB + d] = n->emb[tok * ACT_EMB + d];
        }
    }
}

static void hist_of(u8 *hist, u8 *sat, int act, const fx *v, int n, int stride) {
    int bins[ACT_HIST];
    int i;
    int sat_n = 0;
    int count = 0;
    int peak = 1;
    fx edge = (fx)((97 * FX_ONE) / 100);
    for (i = 0; i < ACT_HIST; i++) {
        bins[i] = 0;
        hist[i] = 0;
    }
    for (i = 0; i < n; i++) {
        fx a = v[i * stride];
        int b;
        count++;
        if (act == ACT_RELU) {
            if (a <= 0) {
                sat_n++;
                bins[0]++;
                continue;
            }
            b = (int)(((s64)a * ACT_HIST) / (FX_FROM_INT(4)));
        } else {
            s64 t;
            if (a > edge || a < -edge) {
                sat_n++;
            }
            t = (s64)(a + FX_ONE) * ACT_HIST;
            b = (int)(t >> 17);
        }
        if (b < 0) {
            b = 0;
        }
        if (b >= ACT_HIST) {
            b = ACT_HIST - 1;
        }
        bins[b]++;
    }
    for (i = 0; i < ACT_HIST; i++) {
        if (bins[i] > peak) {
            peak = bins[i];
        }
    }
    for (i = 0; i < ACT_HIST; i++) {
        hist[i] = (u8)((bins[i] * 16) / peak);
    }
    *sat = count ? (u8)((sat_n * 100) / count) : 0;
}

static void hist_logits(u8 *hist, u8 *sat, const fx *v, int n) {
    int bins[ACT_HIST];
    int i;
    int sat_n = 0;
    int peak = 1;
    for (i = 0; i < ACT_HIST; i++) {
        bins[i] = 0;
        hist[i] = 0;
    }
    for (i = 0; i < n; i++) {
        int b;
        fx a = v[i];
        if (a > FX_FROM_INT(4) || a < -FX_FROM_INT(4)) {
            sat_n++;
        }
        b = (int)(((s64)(a + FX_FROM_INT(8)) * ACT_HIST) / FX_FROM_INT(16));
        if (b < 0) {
            b = 0;
        }
        if (b >= ACT_HIST) {
            b = ACT_HIST - 1;
        }
        bins[b]++;
    }
    for (i = 0; i < ACT_HIST; i++) {
        if (bins[i] > peak) {
            peak = bins[i];
        }
    }
    for (i = 0; i < ACT_HIST; i++) {
        hist[i] = (u8)((bins[i] * 16) / peak);
    }
    *sat = n ? (u8)((sat_n * 100) / n) : 0;
}

static void activate_layer(ActNet *n, int li, int ns, int train, int record, int to_eval) {
    int fo = fan_out(n, li);
    int s;
    int o;
    int bn = n->cfg.bn && li < n->cfg.n_hid;
    fx *dst = n->lin[li];
    if (bn) {
        for (o = 0; o < fo; o++) {
            fx mean;
            fx var = 0;
            fx inv;
            fx sum = 0;
            if (train) {
                for (s = 0; s < ns; s++) {
                    sum += dst[s * fo + o];
                }
                mean = (fx)(sum / ns);
                for (s = 0; s < ns; s++) {
                    fx d = dst[s * fo + o] - mean;
                    var += fx_mul(d, d);
                }
                var = (fx)(var / ns);
                n->bmean[li][o] = mean;
                {
                    fx m = k_mom[n->cfg.mom_i < 3 ? n->cfg.mom_i : 1];
                    if (m != 0) {
                        fx keep = FX_ONE - m;
                        n->rmean[li][o] = fx_mul(keep, n->rmean[li][o]) + fx_mul(m, mean);
                        n->rvar[li][o] = fx_mul(keep, n->rvar[li][o]) + fx_mul(m, var);
                    }
                }
            } else {
                mean = n->rmean[li][o];
                var = n->rvar[li][o];
            }
            inv = act_rsqrt(var + (FX_ONE / 64));
            n->binv[li][o] = inv;
            for (s = 0; s < ns; s++) {
                fx xh = fx_mul(dst[s * fo + o] - mean, inv);
                n->xhat[li][s * ACT_W + o] = xh;
                dst[s * fo + o] = fx_mul(n->gamma[li][o], xh) + n->beta[li][o];
            }
        }
    }
    if (li < n->cfg.n_hid) {
        for (s = 0; s < ns; s++) {
            for (o = 0; o < fo; o++) {
                fx pre = dst[s * fo + o];
                fx h = n->cfg.act == ACT_RELU ? (pre > 0 ? pre : 0) : act_tanh(pre);
                n->hav[li][s * ACT_W + o] = h;
                if (li + 1 <= n->cfg.n_hid) {
                    n->hin[li + 1][s * ACT_W + o] = h;
                }
            }
        }
        if (record) {
            u8 *hh = to_eval ? n->ehist[li] : n->hist[li];
            u8 *ss = to_eval ? &n->esat[li] : &n->sat[li];
            hist_of(hh, ss, n->cfg.act, n->hav[li], ns * fo, 1);
            if (n->cfg.act == ACT_RELU) {
                int dead = 0;
                for (o = 0; o < fo; o++) {
                    int alive = 0;
                    for (s = 0; s < ns; s++) {
                        if (n->hav[li][s * ACT_W + o] > 0) {
                            alive = 1;
                        }
                    }
                    if (!alive) {
                        dead++;
                    }
                }
                *ss = (u8)((dead * 100) / fo);
            }
            if (to_eval && n->cfg.act == ACT_RELU) {
                for (o = 0; o < fo; o++) {
                    for (s = 0; s < ns; s++) {
                        if (n->hav[li][s * ACT_W + o] > 0) {
                            s_seen[li][o] = 1;
                        }
                    }
                }
            }
        }
    } else if (record) {
        if (to_eval) {
            hist_logits(n->ehist[li], &n->esat[li], dst, ns * fo);
        } else {
            hist_logits(n->hist[li], &n->sat[li], dst, ns * fo);
        }
    }
}

static void forward(ActNet *n, int ns, int train, int record, int to_eval) {
    int li;
    int s;
    for (s = 0; s < ns; s++) {
        fill_input(n, s);
    }
    for (li = 0; li <= n->cfg.n_hid; li++) {
        int fi = fan_in(li);
        int fo = fan_out(n, li);
        int bias_on = (li == n->cfg.n_hid) || n->cfg.use_bias;
        for (s = 0; s < ns; s++) {
            int o;
            for (o = 0; o < fo; o++) {
                fx acc = bias_on ? n->b[li][o] : 0;
                int i;
                for (i = 0; i < fi; i++) {
                    acc += fx_mul(n->hin[li][s * ACT_W + i], n->W[li][o * fi + i]);
                }
                n->lin[li][s * fo + o] = acc;
            }
        }
        activate_layer(n, li, ns, train, record, to_eval);
    }
}

static fx loss_of(ActNet *n, int ns) {
    int fo = ACT_VOCAB;
    int li = n->cfg.n_hid;
    fx total = 0;
    int s;
    for (s = 0; s < ns; s++) {
        fx *row = &n->lin[li][s * fo];
        fx m = row[0];
        fx sum = 0;
        fx l;
        int i;
        for (i = 1; i < fo; i++) {
            if (row[i] > m) {
                m = row[i];
            }
        }
        for (i = 0; i < fo; i++) {
            fx d = row[i] - m;
            if (d > -FX_FROM_INT(8)) {
                sum += act_exp(d);
            }
        }
        if (sum < FX_ONE) {
            sum = FX_ONE;
        }
        l = m + act_ln(sum) - row[n->yb[s]];
        if (l < 0) {
            l = 0;
        }
        if (l > LOSS_CAP) {
            l = LOSS_CAP;
        }
        total += l;
    }
    return (fx)(total / ns);
}

static void grads_of(ActNet *n, int ns) {
    int fo = ACT_VOCAB;
    int li = n->cfg.n_hid;
    int s;
    int i;
    for (s = 0; s < ns; s++) {
        fx *row = &n->lin[li][s * fo];
        fx m = row[0];
        fx sum = 0;
        int y = n->yb[s];
        for (i = 1; i < fo; i++) {
            if (row[i] > m) {
                m = row[i];
            }
        }
        for (i = 0; i < fo; i++) {
            fx d = row[i] - m;
            s_g0[s * fo + i] = d > -FX_FROM_INT(8) ? act_exp(d) : 0;
            sum += s_g0[s * fo + i];
        }
        if (sum < 1) {
            sum = 1;
        }
        for (i = 0; i < fo; i++) {
            fx p = fx_div(s_g0[s * fo + i], sum);
            fx g = p - (i == y ? FX_ONE : 0);
            s_g0[s * fo + i] = (fx)(g / ns);
        }
    }
}

static void bn_backward(ActNet *n, int li, int ns, const fx *dy, fx *dz, int apply) {
    int o;
    int s;
    fx lr = n->lr;
    for (o = 0; o < ACT_W; o++) {
        fx dgamma = 0;
        fx dbeta = 0;
        fx sum_dxh = 0;
        fx sum_dxh_xh = 0;
        fx inv = n->binv[li][o];
        fx gamma = n->gamma[li][o];
        for (s = 0; s < ns; s++) {
            fx xh = n->xhat[li][s * ACT_W + o];
            fx dys = dy[s * ACT_W + o];
            fx dxh = fx_mul(dys, gamma);
            dgamma += fx_mul(dys, xh);
            dbeta += dys;
            sum_dxh += dxh;
            sum_dxh_xh += fx_mul(dxh, xh);
            dz[s * ACT_W + o] = dxh;
        }
        for (s = 0; s < ns; s++) {
            fx xh = n->xhat[li][s * ACT_W + o];
            fx dxh = dz[s * ACT_W + o];
            fx term = (dxh * ns) - sum_dxh - fx_mul(xh, sum_dxh_xh);
            dz[s * ACT_W + o] = (fx)(fx_mul(inv, term) / ns);
        }
        if (apply) {
            n->gamma[li][o] -= fx_mul(lr, dgamma);
            n->beta[li][o] -= fx_mul(lr, dbeta);
            if (n->gamma[li][o] > W_CLAMP) {
                n->gamma[li][o] = W_CLAMP;
            }
            if (n->gamma[li][o] < -W_CLAMP) {
                n->gamma[li][o] = -W_CLAMP;
            }
        }
    }
}

static void linear_step(ActNet *n, int li, int ns, const fx *dz, int fo, fx *dx, int apply) {
    int fi = fan_in(li);
    int o;
    int i;
    int s;
    fx lr = n->lr;
    fx abs_w = 0;
    fx abs_u = 0;
    fx db_max = 0;
    int bias_on = (li == n->cfg.n_hid) || n->cfg.use_bias;
    for (i = 0; i < fi * fo; i++) {
        s_dw[i] = 0;
    }
    for (s = 0; s < ns; s++) {
        for (i = 0; i < fi; i++) {
            dx[s * ACT_W + i] = 0;
        }
    }
    for (o = 0; o < fo; o++) {
        fx db = 0;
        for (s = 0; s < ns; s++) {
            fx g = dz[s * fo + o];
            db += g;
            for (i = 0; i < fi; i++) {
                fx x = n->hin[li][s * ACT_W + i];
                s_dw[o * fi + i] += fx_mul(x, g);
                dx[s * ACT_W + i] += fx_mul(n->W[li][o * fi + i], g);
            }
        }
        if (fx_abs(db) > db_max) {
            db_max = fx_abs(db);
        }
        if (apply && bias_on) {
            n->b[li][o] -= fx_mul(lr, db);
            if (n->b[li][o] > W_CLAMP) {
                n->b[li][o] = W_CLAMP;
            }
            if (n->b[li][o] < -W_CLAMP) {
                n->b[li][o] = -W_CLAMP;
            }
        }
    }
    n->dbias[li] = db_max;
    for (o = 0; o < fo; o++) {
        for (i = 0; i < fi; i++) {
            fx w = n->W[li][o * fi + i];
            fx upd = fx_mul(lr, s_dw[o * fi + i]);
            abs_w += fx_abs(w);
            abs_u += fx_abs(upd);
            if (li == n->cfg.n_hid && o == 0 && i == 0) {
                n->dbg_dw = s_dw[o * fi + i];
            }
            if (apply) {
                w -= upd;
                if (w > W_CLAMP) {
                    w = W_CLAMP;
                }
                if (w < -W_CLAMP) {
                    w = -W_CLAMP;
                }
                n->W[li][o * fi + i] = w;
            }
        }
    }
    if (abs_w > (FX_ONE / 32) && abs_u > 0) {
        int tenths = (int)(((s64)act_log10(fx_div(abs_u, abs_w)) * 10) >> 16);
        if (tenths < -80) {
            tenths = -80;
        }
        if (tenths > 40) {
            tenths = 40;
        }
        n->ratio10[li] = (s8)tenths;
    }
    if (apply && li == 0) {
        int t;
        for (t = 0; t < ACT_VOCAB * ACT_EMB; t++) {
            s_dw[t] = 0;
        }
        for (s = 0; s < ns; s++) {
            int k;
            for (k = 0; k < ACT_BLOCK; k++) {
                int tok = n->ctxb[s][k];
                int d;
                for (d = 0; d < ACT_EMB; d++) {
                    s_dw[tok * ACT_EMB + d] += dx[s * ACT_W + k * ACT_EMB + d];
                }
            }
        }
        for (t = 0; t < ACT_VOCAB * ACT_EMB; t++) {
            fx w = n->emb[t] - fx_mul(lr, s_dw[t]);
            if (w > W_CLAMP) {
                w = W_CLAMP;
            }
            if (w < -W_CLAMP) {
                w = -W_CLAMP;
            }
            n->emb[t] = w;
        }
    }
}

static void backward(ActNet *n, int ns, int apply) {
    int li;
    fx *src = s_g0;
    grads_of(n, ns);
    for (li = n->cfg.n_hid; li >= 0; li--) {
        int fo = fan_out(n, li);
        fx *dz = src;
        if (li < n->cfg.n_hid) {
            int s;
            int o;
            for (s = 0; s < ns; s++) {
                for (o = 0; o < fo; o++) {
                    fx h = n->hav[li][s * ACT_W + o];
                    fx g = src[s * ACT_W + o];
                    if (n->cfg.act == ACT_RELU) {
                        if (h <= 0) {
                            g = 0;
                        }
                    } else {
                        g = fx_mul(g, FX_ONE - fx_mul(h, h));
                    }
                    src[s * ACT_W + o] = g;
                }
            }
            if (n->cfg.bn) {
                bn_backward(n, li, ns, src, s_bn, apply);
                dz = s_bn;
            }
            {
                u8 junk = 0;
                hist_of(n->ghist[li], &junk, ACT_TANH, src, ns * fo, 1);
            }
        } else {
            u8 junk = 0;
            hist_of(n->ghist[li], &junk, ACT_TANH, src, ns * fo, 1);
        }
        {
            fx *dx = (dz == s_g0) ? s_g1 : s_g0;
            linear_step(n, li, ns, dz, fo, dx, apply);
            src = dx;
        }
    }
}

static void load_batch(ActNet *n) {
    int s;
    for (s = 0; s < ACT_B; s++) {
        int ex = n->cursor + s;
        int k;
        if (ex >= n->n_ex) {
            ex = 0;
        }
        for (k = 0; k < ACT_BLOCK; k++) {
            n->ctxb[s][k] = s_ctx[ex][k];
        }
        n->yb[s] = s_y[ex];
    }
}

static fx eval_pass(ActNet *n) {
    int ex = 0;
    fx sum = 0;
    int batches = 0;
    int saved = n->cursor;
    wipe_bytes(s_seen, (int)sizeof(s_seen));
    while (ex < n->n_ex) {
        int s;
        for (s = 0; s < ACT_B; s++) {
            int k;
            int id = ex + s;
            if (id >= n->n_ex) {
                id = n->n_ex - 1;
            }
            for (k = 0; k < ACT_BLOCK; k++) {
                n->ctxb[s][k] = s_ctx[id][k];
            }
            n->yb[s] = s_y[id];
        }
        forward(n, ACT_B, 0, 1, 1);
        sum += loss_of(n, ACT_B);
        batches++;
        ex += ACT_B;
    }
    n->cursor = saved;
    if (n->cfg.act == ACT_RELU) {
        int li;
        int o;
        for (li = 0; li < n->cfg.n_hid; li++) {
            int dead = 0;
            for (o = 0; o < ACT_W; o++) {
                if (!s_seen[li][o]) {
                    dead++;
                }
            }
            n->esat[li] = (u8)((dead * 100) / ACT_W);
        }
    }
    if (!batches) {
        return 0;
    }
    return (fx)(sum / batches);
}

static void push_curve(ActNet *n) {
    int i;
    if (n->curve_n < ACT_CURVE) {
        n->curve_t[n->curve_n] = n->trn;
        n->curve_e[n->curve_n] = n->evl;
        n->curve_n++;
        return;
    }
    for (i = 0; i < ACT_CURVE - 1; i++) {
        n->curve_t[i] = n->curve_t[i + 1];
        n->curve_e[i] = n->curve_e[i + 1];
    }
    n->curve_t[ACT_CURVE - 1] = n->trn;
    n->curve_e[ACT_CURVE - 1] = n->evl;
}

static int sample_tok(ActNet *n, const fx *logit) {
    fx m = logit[0];
    fx sum = 0;
    fx pick;
    fx c = 0;
    int i;
    for (i = 1; i < ACT_VOCAB; i++) {
        if (logit[i] > m) {
            m = logit[i];
        }
    }
    for (i = 0; i < ACT_VOCAB; i++) {
        fx d = logit[i] - m;
        s_g0[i] = d > -FX_FROM_INT(8) ? act_exp(d) : 0;
        sum += s_g0[i];
    }
    if (sum < 1) {
        sum = 1;
    }
    pick = (fx)((rng_next(&n->rng) >> 8) & (FX_ONE - 1));
    pick = fx_mul(pick, sum);
    for (i = 0; i < ACT_VOCAB; i++) {
        c += s_g0[i];
        if (c > pick) {
            return i;
        }
    }
    return ACT_VOCAB - 1;
}

void act_sample(ActNet *n) {
    int name;
    for (name = 0; name < ACT_NAMES; name++) {
        u8 ctx[ACT_BLOCK];
        int step;
        int len = 0;
        int k;
        for (k = 0; k < ACT_BLOCK; k++) {
            ctx[k] = 0;
        }
        n->say[name][0] = 0;
        n->say_stop[name] = 0;
        for (step = 0; step < ACT_NLEN; step++) {
            int tok;
            int d;
            for (k = 0; k < ACT_BLOCK; k++) {
                n->ctxb[0][k] = ctx[k];
            }
            n->yb[0] = 0;
            forward(n, 1, 0, 0, 0);
            tok = sample_tok(n, n->lin[n->cfg.n_hid]);
            for (k = 0; k < ACT_BLOCK - 1; k++) {
                ctx[k] = ctx[k + 1];
            }
            ctx[ACT_BLOCK - 1] = (u8)tok;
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
            (void)d;
        }
    }
}

void act_reset(ActNet *n) {
    ActCfg cfg = n->cfg;
    build_examples();
    wipe_bytes(n, (int)sizeof(*n));
    n->cfg = cfg;
    n->rng = 0xC0FFEE01u;
    n->n_ex = s_nex;
    n->lr = k_lr[cfg.lr_i < 5 ? cfg.lr_i : 2];
    init_params(n);
    n->evl = eval_pass(n);
    n->trn = n->evl;
    {
        int i;
        for (i = 0; i < ACT_L * ACT_HIST; i++) {
            ((u8 *)n->hist)[i] = ((u8 *)n->ehist)[i];
        }
        for (i = 0; i < ACT_L; i++) {
            n->sat[i] = n->esat[i];
        }
    }
    n->epoch = 0;
    n->cursor = 0;
    act_sample(n);
}

int act_train_steps(ActNet *n, int batches) {
    fx sum = 0;
    int seen = 0;
    int wrapped = 0;
    if (batches < 1) {
        batches = 1;
    }
    while (batches > 0) {
        int at_end;
        load_batch(n);
        forward(n, ACT_B, 1, 1, 0);
        sum += loss_of(n, ACT_B);
        seen++;
        backward(n, ACT_B, 1);
        n->cursor += ACT_B;
        at_end = n->cursor >= n->n_ex;
        if (at_end) {
            n->cursor = 0;
            wrapped = 1;
            break;
        }
        batches--;
    }
    if (!wrapped) {
        if (seen) {
            n->trn = (fx)(sum / seen);
        }
        return 0;
    }
    n->trn = seen ? (fx)(sum / seen) : n->trn;
    n->evl = eval_pass(n);
    n->epoch++;
    push_curve(n);
    act_sample(n);
    return 1;
}

int act_grad_ok(ActNet *n) {
    fx eps = FX_ONE / 32;
    fx w;
    fx l0;
    fx l1;
    fx num;
    fx den;
    ActCfg cfg = n->cfg;
    cfg.bn = 0;
    cfg.act = ACT_TANH;
    cfg.init_h = INIT_KAIMING;
    cfg.init_out = INIT_SMALL;
    cfg.use_bias = 1;
    cfg.lr_i = 2;
    cfg.gain_i = 1;
    n->cfg = cfg;
    act_reset(n);
    load_batch(n);
    forward(n, ACT_B, 1, 0, 0);
    l0 = loss_of(n, ACT_B);
    backward(n, ACT_B, 0);
    den = n->dbg_dw;
    w = n->W[n->cfg.n_hid][0];
    n->W[n->cfg.n_hid][0] = w + eps;
    forward(n, ACT_B, 1, 0, 0);
    l1 = loss_of(n, ACT_B);
    n->W[n->cfg.n_hid][0] = w;
    num = fx_div(l1 - l0, eps);
    if (fx_abs(num - den) < (FX_ONE / 20) + fx_abs(num) / 5) {
        return 1;
    }
    return 0;
}
