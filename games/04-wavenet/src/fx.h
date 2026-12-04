#ifndef MICROGRAD_FX_H
#define MICROGRAD_FX_H

#include "types.h"

static inline fx fx_sat64(s64 v) {
    if (v > 2147483647LL) {
        return 2147483647;
    }
    if (v < -2147483647LL) {
        return -2147483647;
    }
    return (fx)v;
}

static inline fx fx_mul(fx a, fx b) {
    return fx_sat64(((s64)a * (s64)b) >> FX_SHIFT);
}

static inline fx fx_div(fx a, fx b) {
    if (b == 0) {
        return a >= 0 ? FX_FROM_INT(99) : -FX_FROM_INT(99);
    }
    return fx_sat64(((s64)a * (s64)FX_ONE) / b);
}

static inline fx fx_abs(fx a) {
    if (a >= 0) {
        return a;
    }
    if (a < -2147483647) {
        return 2147483647;
    }
    return (fx)(-a);
}

static inline int fx_to_int(fx a) {
    if (a >= 0) {
        return (int)((a + FX_HALF) >> FX_SHIFT);
    }
    return (int)((a - FX_HALF) >> FX_SHIFT);
}

/* Two-decimal string, e.g. -7.29  (buf >= 12) */
static inline void fx_fmt(fx v, char *buf) {
    int neg = 0;
    if (v < 0) {
        neg = 1;
        v = -v;
    }
    int ip = (int)(v >> FX_SHIFT);
    int frac = (int)(((s64)(v & (FX_ONE - 1)) * 100 + FX_HALF) >> FX_SHIFT);
    if (frac >= 100) {
        frac -= 100;
        ip += 1;
    }
    char *p = buf;
    if (neg) {
        *p++ = '-';
    }
    if (ip == 0) {
        *p++ = '0';
    } else {
        char tmp[8];
        int n = 0;
        int x = ip;
        while (x && n < 8) {
            tmp[n++] = (char)('0' + (x % 10));
            x /= 10;
        }
        while (n) {
            *p++ = tmp[--n];
        }
    }
    *p++ = '.';
    *p++ = (char)('0' + (frac / 10));
    *p++ = (char)('0' + (frac % 10));
    *p = 0;
}

#endif
