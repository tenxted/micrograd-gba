#ifndef MICROGRAD_TYPES_H
#define MICROGRAD_TYPES_H

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef signed char s8;
typedef signed short s16;
typedef signed int s32;
typedef signed long long s64;

#ifndef NULL
#define NULL ((void *)0)
#endif

#define SCREEN_W 240
#define SCREEN_H 160

typedef s32 fx;
#define FX_SHIFT 16
#define FX_ONE ((fx)1 << FX_SHIFT)
#define FX_FROM_INT(i) ((fx)((s32)(i) * (s32)FX_ONE))
#define FX_HALF (FX_ONE / 2)

#endif
