#include "platform.h"
#include "game.h"

#ifdef WASM
__attribute__((export_name("game_init")))
void wasm_game_init(void) {
    plat_init();
    game_init();
}

__attribute__((export_name("game_tick")))
void wasm_game_tick(u32 keys) {
    static u16 prev;
    u16 k = (u16)keys;
    game_update(k, prev);
    game_draw();
    plat_flip();
    prev = k;
}
#endif

int main(void) {
    u16 prev = 0;
    plat_init();
    game_init();
    for (;;) {
        plat_vsync();
        {
            u16 k = plat_keys();
            game_update(k, prev);
            game_draw();
            plat_flip();
            prev = k;
        }
    }
}
