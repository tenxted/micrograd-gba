#include "gfx.h"
#include "platform.h"
#include "fx.h"
#include "font.h"

#define RGB15(r, g, b) ((u16)((r) | ((g) << 5) | ((b) << 10)))

void gfx_init_pal(void) {
    plat_set_pal(0, RGB15(0, 0, 0));
    plat_set_pal(C_BG, RGB15(4, 5, 10));
    plat_set_pal(C_BG2, RGB15(6, 7, 14));
    plat_set_pal(C_PANEL, RGB15(8, 9, 16));
    plat_set_pal(C_INK, RGB15(28, 26, 20));
    plat_set_pal(C_MUTED, RGB15(16, 16, 20));
    plat_set_pal(C_DATA, RGB15(10, 26, 18));
    plat_set_pal(C_DATA_DIM, RGB15(6, 16, 12));
    plat_set_pal(C_GRAD, RGB15(28, 10, 8));
    plat_set_pal(C_GRAD_DIM, RGB15(16, 6, 6));
    plat_set_pal(C_GOLD, RGB15(30, 24, 8));
    plat_set_pal(C_GOLD_DIM, RGB15(18, 14, 4));
    plat_set_pal(C_WIRE, RGB15(12, 14, 20));
    plat_set_pal(C_WIRE_ON, RGB15(28, 22, 10));
    plat_set_pal(C_GOOD, RGB15(8, 24, 10));
    plat_set_pal(C_BAD, RGB15(26, 6, 6));
    plat_set_pal(C_WHITE, RGB15(31, 31, 29));
    plat_set_pal(C_SHADOW, RGB15(2, 2, 6));
    plat_set_pal(C_PLOT, RGB15(12, 20, 28));
    plat_set_pal(C_MARK, RGB15(31, 18, 6));
    plat_set_pal(C_TITLE, RGB15(31, 28, 18));
    plat_set_pal(C_ORANGE, RGB15(31, 16, 4));
    plat_set_pal(C_NAVY, RGB15(3, 4, 8));
    plat_set_pal(C_BOX, RGB15(10, 12, 20));
    plat_set_pal(C_BOX_ON, RGB15(16, 14, 8));
    plat_set_pal(C_GATE, RGB15(22, 12, 26));
    plat_set_pal(C_SKY0, RGB15(2, 3, 7));
    plat_set_pal(C_SKY1, RGB15(3, 4, 9));
    plat_set_pal(C_SKY2, RGB15(4, 5, 12));
    plat_set_pal(C_SKY3, RGB15(5, 7, 14));
    plat_set_pal(C_SKY4, RGB15(6, 9, 16));
    plat_set_pal(C_HI, RGB15(18, 20, 26));
    plat_set_pal(C_LO, RGB15(2, 2, 5));
    plat_set_pal(C_FACE, RGB15(9, 11, 20));
    plat_set_pal(C_LEAF_FACE, RGB15(8, 14, 16));
    plat_set_pal(C_FROZEN_FACE, RGB15(7, 8, 12));
    plat_set_pal(C_GRID, RGB15(7, 9, 15));
    plat_set_pal(C_PLOT_DIM, RGB15(6, 12, 18));
}

void gfx_hline(int x, int y, int w, u8 c) {
    int i;
    u8 *p;
    if (y < 0 || y >= SCREEN_H || w <= 0) {
        return;
    }
    if (x < 0) {
        w += x;
        x = 0;
    }
    if (x >= SCREEN_W) {
        return;
    }
    if (x + w > SCREEN_W) {
        w = SCREEN_W - x;
    }
    p = g_fb + y * SCREEN_W + x;
    for (i = 0; i < w; i++) {
        p[i] = c;
    }
}

void gfx_vline(int x, int y, int h, u8 c) {
    int i;
    if (x < 0 || x >= SCREEN_W || h <= 0) {
        return;
    }
    if (y < 0) {
        h += y;
        y = 0;
    }
    if (y >= SCREEN_H) {
        return;
    }
    if (y + h > SCREEN_H) {
        h = SCREEN_H - y;
    }
    for (i = 0; i < h; i++) {
        g_fb[(y + i) * SCREEN_W + x] = c;
    }
}

void gfx_plot(int x, int y, u8 c) {
    if ((unsigned)x >= SCREEN_W || (unsigned)y >= SCREEN_H) {
        return;
    }
    g_fb[y * SCREEN_W + x] = c;
}

void gfx_clear(u8 c) {
    int i;
    for (i = 0; i < SCREEN_W * SCREEN_H; i++) {
        g_fb[i] = c;
    }
}

void gfx_rect(int x, int y, int w, int h, u8 c) {
    int j;
    if (w <= 0 || h <= 0) {
        return;
    }
    for (j = 0; j < h; j++) {
        gfx_hline(x, y + j, w, c);
    }
}

void gfx_frame(int x, int y, int w, int h, u8 c) {
    if (w <= 0 || h <= 0) {
        return;
    }
    gfx_hline(x, y, w, c);
    gfx_hline(x, y + h - 1, w, c);
    gfx_vline(x, y, h, c);
    gfx_vline(x + w - 1, y, h, c);
}

void gfx_panel(int x, int y, int w, int h, u8 face) {
    gfx_rect(x + 2, y + 2, w, h, C_SHADOW);
    gfx_rect(x, y, w, h, face);
    gfx_hline(x, y, w, C_HI);
    gfx_vline(x, y, h, C_HI);
    gfx_hline(x, y + h - 1, w, C_LO);
    gfx_vline(x + w - 1, y, h, C_LO);
}

void gfx_sky(void) {
    gfx_clear(C_BG);
}

void gfx_grid(int x, int y, int w, int h) {
    int i, j;
    for (j = y; j < y + h; j += 8) {
        for (i = x; i < x + w; i += 8) {
            gfx_plot(i, j, C_GRID);
        }
    }
}

void gfx_diamond(int cx, int cy, int r, u8 c) {
    int dy;
    for (dy = -r; dy <= r; dy++) {
        int span = r - (dy < 0 ? -dy : dy);
        gfx_hline(cx - span, cy + dy, span * 2 + 1, c);
    }
}

void gfx_label(int x, int y, const char *s, u8 fg, u8 bg) {
    int w = gfx_text_w(s);
    gfx_rect(x - 1, y - 1, w + 2, 10, bg);
    gfx_text(x, y, s, fg);
}

void gfx_line(int x0, int y0, int x1, int y1, u8 c) {
    int dx = x1 - x0;
    int dy = y1 - y0;
    int sx = dx >= 0 ? 1 : -1;
    int sy = dy >= 0 ? 1 : -1;
    int ax = dx >= 0 ? dx : -dx;
    int ay = dy >= 0 ? dy : -dy;
    int err = (ax > ay ? ax : -ay) / 2;
    for (;;) {
        gfx_plot(x0, y0, c);
        if (x0 == x1 && y0 == y1) {
            break;
        }
        {
            int e2 = err;
            if (e2 > -ax) {
                err -= ay;
                x0 += sx;
            }
            if (e2 < ay) {
                err += ax;
                y0 += sy;
            }
        }
    }
}

void gfx_text_n(int x, int y, const char *s, int n, u8 c) {
    int i, row, col;
    for (i = 0; i < n && s[i]; i++) {
        unsigned ch = (unsigned char)s[i];
        if (ch > 127) {
            ch = '?';
        }
        for (row = 0; row < 8; row++) {
            u8 bits = font8[ch][row];
            for (col = 0; col < 8; col++) {
                if (bits & (0x80 >> col)) {
                    gfx_plot(x + i * 8 + col, y + row, c);
                }
            }
        }
    }
}

void gfx_text(int x, int y, const char *s, u8 c) {
    int n = 0;
    while (s[n]) {
        n++;
    }
    gfx_text_n(x, y, s, n, c);
}

int gfx_text_w(const char *s) {
    int n = 0;
    while (s[n]) {
        n++;
    }
    return n * 8;
}

void gfx_fx(int x, int y, fx v, u8 c) {
    char buf[16];
    fx_fmt(v, buf);
    gfx_text(x, y, buf, c);
}

void gfx_center(int y, const char *s, u8 c) {
    int w = gfx_text_w(s);
    int x = (SCREEN_W - w) / 2;
    if (x < 0) {
        x = 2;
    }
    gfx_text(x, y, s, c);
}
