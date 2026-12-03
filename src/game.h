#ifndef MICROGRAD_GAME_H
#define MICROGRAD_GAME_H

#include "types.h"

void game_init(void);
void game_update(u16 keys, u16 prev);
void game_draw(void);

#ifdef HOST
int  game_host_test(void);
void game_goto_level(int id);
void game_unlock_all(void);
int  game_level_cleared(int id);
int  game_screen(void);
#endif

#endif
