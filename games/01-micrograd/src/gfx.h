#ifndef MICROGRAD_GFX_H
#define MICROGRAD_GFX_H

#include "types.h"

enum {
    C_BG = 1,
    C_BG2,
    C_PANEL,
    C_INK,
    C_MUTED,
    C_DATA,
    C_DATA_DIM,
    C_GRAD,
    C_GRAD_DIM,
    C_GOLD,
    C_GOLD_DIM,
    C_WIRE,
    C_WIRE_ON,
    C_GOOD,
    C_BAD,
    C_WHITE,
    C_SHADOW,
    C_PLOT,
    C_MARK,
    C_TITLE,
    C_ORANGE,
    C_NAVY,
    C_BOX,
    C_BOX_ON,
    C_GATE,
    C_SKY0,
    C_SKY1,
    C_SKY2,
    C_SKY3,
    C_SKY4,
    C_HI,
    C_LO,
    C_FACE,
    C_LEAF_FACE,
    C_FROZEN_FACE,
    C_GRID,
    C_PLOT_DIM
};

void gfx_init_pal(void);
void gfx_clear(u8 c);
void gfx_plot(int x, int y, u8 c);
void gfx_hline(int x, int y, int w, u8 c);
void gfx_vline(int x, int y, int h, u8 c);
void gfx_rect(int x, int y, int w, int h, u8 c);
void gfx_frame(int x, int y, int w, int h, u8 c);
void gfx_panel(int x, int y, int w, int h, u8 face);
void gfx_sky(void);
void gfx_grid(int x, int y, int w, int h);
void gfx_diamond(int cx, int cy, int r, u8 c);
void gfx_line(int x0, int y0, int x1, int y1, u8 c);
void gfx_label(int x, int y, const char *s, u8 fg, u8 bg);
void gfx_text(int x, int y, const char *s, u8 c);
void gfx_text_n(int x, int y, const char *s, int n, u8 c);
int  gfx_text_w(const char *s);
void gfx_fx(int x, int y, fx v, u8 c);
void gfx_center(int y, const char *s, u8 c);

#endif
