#include "platform.h"

#if defined(HOST) || defined(WASM)
u8 g_fb[SCREEN_W * SCREEN_H];
static u16 s_pal[256];
#else
u8 g_fb[SCREEN_W * SCREEN_H] __attribute__((section(".ewram")));
static u16 *const PAL = (u16 *)0x05000000;
static u16 s_page;
#endif

#if defined(WASM)
static u16 s_pal_wasm[256];
u32 g_wasm_keys;

__attribute__((export_name("fb_ptr")))
void *wasm_fb_ptr(void) { return g_fb; }

__attribute__((export_name("pal_ptr")))
void *wasm_pal_ptr(void) { return s_pal_wasm; }

__attribute__((export_name("set_keys")))
void wasm_set_keys(u32 k) { g_wasm_keys = k; }
#endif

void plat_set_pal(u16 index, u16 rgb15) {
#if defined(HOST)
    s_pal[index] = rgb15;
#elif defined(WASM)
    s_pal_wasm[index] = rgb15;
    s_pal[index] = rgb15;
#else
    PAL[index] = rgb15;
#endif
}

#if defined(HOST)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static u16 s_host_keys;
u16 g_host_forced_keys;
int g_host_use_forced;

void plat_host_set_keys(u16 k) {
    s_host_keys = k;
}

u16 *plat_host_pal(void) { return s_pal; }

void plat_init(void) {}
void plat_vsync(void) {}
void plat_flip(void) {}
u16  plat_keys(void) {
    if (g_host_use_forced) {
        return g_host_forced_keys;
    }
    return s_host_keys;
}
void plat_sfx(int id) { (void)id; }

void plat_dump_ppm(const char *path) {
    FILE *f = fopen(path, "wb");
    int i;
    if (!f) {
        return;
    }
    fprintf(f, "P6\n%d %d\n255\n", SCREEN_W, SCREEN_H);
    for (i = 0; i < SCREEN_W * SCREEN_H; i++) {
        u16 p = s_pal[g_fb[i]];
        int r = (p & 31) * 255 / 31;
        int g = ((p >> 5) & 31) * 255 / 31;
        int b = ((p >> 10) & 31) * 255 / 31;
        fputc(r, f);
        fputc(g, f);
        fputc(b, f);
    }
    fclose(f);
}

#elif defined(WASM)

static u32 s_sfx_seq;
static u32 s_sfx_id;

void plat_init(void) {}
void plat_vsync(void) {}
void plat_flip(void) {}
u16  plat_keys(void) { return (u16)g_wasm_keys; }
void plat_sfx(int id) {
    s_sfx_seq++;
    s_sfx_id = (u32)id;
}

__attribute__((export_name("sfx_seq")))
u32 wasm_sfx_seq(void) { return s_sfx_seq; }

__attribute__((export_name("sfx_id")))
u32 wasm_sfx_id(void) { return s_sfx_id; }

#else /* GBA */

#define REG_DISPCNT *(volatile u16 *)0x04000000
#define REG_VCOUNT  *(volatile u16 *)0x04000006
#define REG_KEYINPUT *(volatile u16 *)0x04000130
#define REG_SOUNDCNT_L *(volatile u16 *)0x04000080
#define REG_SOUNDCNT_H *(volatile u16 *)0x04000082
#define REG_SOUNDCNT_X *(volatile u16 *)0x04000084
#define REG_SND1_SWEEP *(volatile u16 *)0x04000060
#define REG_SND1_DUTY  *(volatile u16 *)0x04000062
#define REG_SND1_FREQ  *(volatile u16 *)0x04000064
#define REG_SND4_DUTY  *(volatile u16 *)0x04000078
#define REG_SND4_FREQ  *(volatile u16 *)0x0400007C
#define MODE4 0x0004
#define BG2   0x0400
#define BACKBUF 0x0010

void plat_init(void) {
    s_page = 0;
    REG_DISPCNT = MODE4 | BG2;
    REG_SOUNDCNT_X = 0x80;
    REG_SOUNDCNT_L = 0xFF77;
    REG_SOUNDCNT_H = 0x0202;
}

void plat_vsync(void) {
    while (REG_VCOUNT >= 160) {
    }
    while (REG_VCOUNT < 160) {
    }
}

void plat_flip(void) {
    u16 *dst = s_page ? (u16 *)0x06000000 : (u16 *)0x0600A000;
    u8 *src = g_fb;
    int i;
    for (i = 0; i < SCREEN_W * SCREEN_H; i += 2) {
        dst[i >> 1] = (u16)src[i] | ((u16)src[i + 1] << 8);
    }
    if (s_page) {
        REG_DISPCNT = MODE4 | BG2;
        s_page = 0;
    } else {
        REG_DISPCNT = MODE4 | BG2 | BACKBUF;
        s_page = 1;
    }
}

u16 plat_keys(void) {
    return (u16)(~REG_KEYINPUT) & 0x03FF;
}

void plat_sfx(int id) {
    switch (id) {
    case SFX_BLIP:
        REG_SND1_SWEEP = 0x0000;
        REG_SND1_DUTY = 0xF180;
        REG_SND1_FREQ = 0x8400 | 0x600;
        break;
    case SFX_OK:
        REG_SND1_SWEEP = 0x0056;
        REG_SND1_DUTY = 0xF280;
        REG_SND1_FREQ = 0x8400 | 0x740;
        break;
    case SFX_BAD:
        REG_SND4_DUTY = 0xF200;
        REG_SND4_FREQ = 0x8000 | 0x20;
        break;
    case SFX_FLOW:
        REG_SND1_SWEEP = 0x0074;
        REG_SND1_DUTY = 0xF140;
        REG_SND1_FREQ = 0x8400 | 0x500;
        break;
    case SFX_WIN:
        REG_SND1_SWEEP = 0x0076;
        REG_SND1_DUTY = 0xF680;
        REG_SND1_FREQ = 0x8400 | 0x7A0;
        break;
    case SFX_STEP:
        REG_SND1_SWEEP = 0x0014;
        REG_SND1_DUTY = 0xF180;
        REG_SND1_FREQ = 0x8400 | 0x400;
        break;
    default:
        break;
    }
}

#endif
