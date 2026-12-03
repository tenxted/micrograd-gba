#ifdef HOST
#include "game.h"
#include "platform.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void plat_dump_ppm(const char *path);
extern u16 g_host_forced_keys;
extern int g_host_use_forced;

static u16 s_prev;

static void pump(u16 keys, int frames) {
    int i;
    g_host_use_forced = 1;
    g_host_forced_keys = keys;
    for (i = 0; i < frames; i++) {
        u16 k = keys;
        game_update(k, s_prev);
        game_draw();
        s_prev = k;
        keys = 0;
    }
}

static void shot(const char *path) {
    game_draw();
    plat_dump_ppm(path);
    printf("wrote %s\n", path);
}

static u16 key_of(const char *s) {
    if (strcmp(s, "a") == 0) {
        return KEY_A;
    }
    if (strcmp(s, "b") == 0) {
        return KEY_B;
    }
    if (strcmp(s, "start") == 0) {
        return KEY_START;
    }
    if (strcmp(s, "select") == 0) {
        return KEY_SELECT;
    }
    if (strcmp(s, "left") == 0) {
        return KEY_LEFT;
    }
    if (strcmp(s, "right") == 0) {
        return KEY_RIGHT;
    }
    if (strcmp(s, "up") == 0) {
        return KEY_UP;
    }
    if (strcmp(s, "down") == 0) {
        return KEY_DOWN;
    }
    if (strcmp(s, "l") == 0) {
        return KEY_L;
    }
    if (strcmp(s, "r") == 0) {
        return KEY_R;
    }
    return 0;
}

int main(int argc, char **argv) {
    int i;
    plat_init();
    game_init();
    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--test") == 0) {
            int fails = game_host_test();
            if (fails) {
                printf("FAIL %d\n", fails);
                return 1;
            }
            printf("OK\n");
            return 0;
        }
        if (strcmp(argv[i], "--boot") == 0 && i + 1 < argc) {
            game_boot_level(argv[++i][0] - '0');
            s_prev = 0;
            continue;
        }
        if (strcmp(argv[i], "--fix") == 0) {
            game_host_fix();
            continue;
        }
        if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) {
            game_host_epochs(atoi(argv[++i]));
            continue;
        }
        if (strcmp(argv[i], "--press") == 0 && i + 1 < argc) {
            pump(key_of(argv[++i]), 2);
            continue;
        }
        if (strcmp(argv[i], "--wait") == 0 && i + 1 < argc) {
            pump(0, atoi(argv[++i]));
            continue;
        }
        if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            shot(argv[++i]);
        }
    }
    return 0;
}
#endif
