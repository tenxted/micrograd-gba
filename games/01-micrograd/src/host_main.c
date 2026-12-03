#ifdef HOST
#include "game.h"
#include "platform.h"
#include "gfx.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

extern void plat_dump_ppm(const char *path);
extern void plat_host_set_keys(u16 k);
extern u16 g_host_forced_keys;
extern int g_host_use_forced;

static void pump(u16 keys, int frames) {
    static u16 prev;
    int i;
    g_host_use_forced = 1;
    g_host_forced_keys = keys;
    for (i = 0; i < frames; i++) {
        u16 k = keys;
        game_update(k, prev);
        game_draw();
        prev = k;
        keys = 0;
    }
}

static void shot(const char *path) {
    game_draw();
    plat_dump_ppm(path);
    printf("wrote %s\n", path);
}

int main(int argc, char **argv) {
    int i;
    const char *dump = 0;
    int level = -1;
    plat_init();
    game_init();
    game_draw();

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--test") == 0) {
            int fails = game_host_test();
            if (fails) {
                printf("FAIL %d\n", fails);
                return 1;
            }
            printf("OK\n");
            return 0;
        } else if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump = argv[++i];
        } else if (strcmp(argv[i], "--level") == 0 && i + 1 < argc) {
            level = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--playtest") == 0) {
            int n;
            game_unlock_all();
            game_goto_level(0);
            pump(KEY_A, 2);
            pump(0, 1);
            for (n = 0; n < 30; n++) {
                pump(KEY_RIGHT, 2);
                pump(0, 1);
            }
            if (!game_level_cleared(0)) {
                printf("FAIL level 0 not cleared\n");
                return 1;
            }
            game_goto_level(2);
            for (n = 0; n < 8; n++) {
                pump(KEY_A, 2);
                pump(0, 1);
            }
            if (!game_level_cleared(2)) {
                printf("FAIL level 2 not cleared\n");
                return 1;
            }
            game_goto_level(3);
            /* A -> E -> D -> L, evaluating each op on the way down */
            pump(KEY_DOWN, 2);
            pump(0, 1);
            pump(KEY_A, 2);
            pump(0, 1);
            pump(KEY_DOWN, 2);
            pump(0, 1);
            pump(KEY_A, 2);
            pump(0, 1);
            pump(KEY_DOWN, 2);
            pump(0, 1);
            pump(KEY_A, 2);
            pump(0, 1);
            if (!game_level_cleared(3)) {
                printf("FAIL level 3 not cleared (screen=%d)\n", game_screen());
                return 1;
            }
            game_goto_level(1);
            pump(KEY_A, 2);
            pump(0, 1);
            for (n = 0; n < 20; n++) {
                pump(KEY_LEFT, 2);
                pump(0, 1);
            }
            if (!game_level_cleared(1)) {
                printf("FAIL level 1 not cleared\n");
                return 1;
            }
            game_goto_level(4);
            pump(KEY_A, 2);
            pump(0, 1);
            if (!game_level_cleared(4)) {
                printf("FAIL level 4 not cleared\n");
                return 1;
            }
            game_goto_level(5);
            pump(KEY_A, 2);
            pump(0, 1);
            if (!game_level_cleared(5)) {
                printf("FAIL level 5 not cleared\n");
                return 1;
            }
            game_goto_level(7);
            pump(KEY_A, 2);
            pump(0, 1);
            pump(KEY_A, 2);
            pump(0, 1);
            if (!game_level_cleared(7)) {
                printf("FAIL level 7 not cleared\n");
                return 1;
            }
            game_goto_level(8);
            for (n = 0; n < 30; n++) {
                pump(KEY_RIGHT, 2);
                pump(0, 1);
            }
            for (n = 0; n < 50; n++) {
                pump(KEY_LEFT, 2);
                pump(0, 1);
            }
            if (!game_level_cleared(8)) {
                printf("FAIL level 8 not cleared\n");
                return 1;
            }
            game_goto_level(10);
            pump(KEY_A, 2);
            pump(0, 1);
            if (!game_level_cleared(10)) {
                printf("FAIL level 10 not cleared\n");
                return 1;
            }
            game_goto_level(11);
            for (n = 0; n < 24; n++) {
                pump(KEY_SELECT, 2);
                pump(0, 1);
                pump(KEY_A, 2);
                pump(0, 1);
            }
            if (!game_level_cleared(11)) {
                printf("FAIL level 11 not cleared\n");
                return 1;
            }
            printf("PLAYTEST OK\n");
            return 0;
        } else if (strcmp(argv[i], "--shots") == 0 && i + 1 < argc) {
            const char *dir = argv[++i];
            char path[256];
            snprintf(path, sizeof(path), "%s/title.ppm", dir);
            shot(path);

            game_unlock_all();
            pump(KEY_START, 2);
            pump(0, 2);
            snprintf(path, sizeof(path), "%s/labs.ppm", dir);
            shot(path);

            pump(KEY_A, 2);
            pump(0, 2);
            snprintf(path, sizeof(path), "%s/brief.ppm", dir);
            shot(path);

            pump(KEY_A, 2);
            pump(0, 2);
            snprintf(path, sizeof(path), "%s/play.ppm", dir);
            shot(path);

            pump(KEY_START, 2);
            pump(0, 2);
            snprintf(path, sizeof(path), "%s/note.ppm", dir);
            shot(path);

            pump(KEY_A, 2);
            pump(0, 2);
            pump(KEY_A, 2);
            pump(0, 2);
            snprintf(path, sizeof(path), "%s/probed.ppm", dir);
            shot(path);
            pump(0, 100);
            snprintf(path, sizeof(path), "%s/slope.ppm", dir);
            shot(path);

            game_goto_level(1);
            pump(KEY_A, 2);
            pump(0, 4);
            snprintf(path, sizeof(path), "%s/valley.ppm", dir);
            shot(path);

            game_goto_level(6);
            snprintf(path, sizeof(path), "%s/chain.ppm", dir);
            shot(path);
            pump(KEY_START, 2);
            pump(0, 2);
            snprintf(path, sizeof(path), "%s/chain-note.ppm", dir);
            shot(path);
            return 0;
        }
    }

    if (level >= 0) {
        game_unlock_all();
        pump(KEY_START, 2);
        pump(0, 2);
        {
            int n;
            for (n = 0; n < level; n++) {
                pump(KEY_DOWN, 2);
                pump(0, 1);
            }
        }
        pump(KEY_A, 2);
        pump(0, 2);
        pump(KEY_A, 2);
        pump(0, 2);
    }

    if (dump) {
        game_draw();
        plat_dump_ppm(dump);
        printf("wrote %s\n", dump);
    }
    return 0;
}
#endif
