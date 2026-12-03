#ifndef MICROGRAD_PLATFORM_H
#define MICROGRAD_PLATFORM_H

#include "types.h"

#define KEY_A      0x0001
#define KEY_B      0x0002
#define KEY_SELECT 0x0004
#define KEY_START  0x0008
#define KEY_RIGHT  0x0010
#define KEY_LEFT   0x0020
#define KEY_UP     0x0040
#define KEY_DOWN   0x0080
#define KEY_R      0x0100
#define KEY_L      0x0200

#define SFX_BLIP   0
#define SFX_OK     1
#define SFX_BAD    2
#define SFX_FLOW   3
#define SFX_WIN    4
#define SFX_STEP   5

void plat_init(void);
void plat_vsync(void);
void plat_flip(void);
u16  plat_keys(void);
void plat_set_pal(u16 index, u16 rgb15);
void plat_sfx(int id);

extern u8 g_fb[SCREEN_W * SCREEN_H];

#endif
