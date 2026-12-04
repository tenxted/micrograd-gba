# Part 2. Run from this directory, or from the repo root with `make`.
PREFIX   := arm-none-eabi-
CC       := $(PREFIX)gcc
OBJCOPY  := $(PREFIX)objcopy
HOSTCC   := gcc
CLANG    := clang

GBA_CFLAGS := -mthumb -mthumb-interwork -mcpu=arm7tdmi -mtune=arm7tdmi \
	-O2 -ffreestanding -fomit-frame-pointer -ffunction-sections -fdata-sections \
	-fno-exceptions -fno-unwind-tables -fno-asynchronous-unwind-tables \
	-Wall -Wextra -Isrc
GBA_ASFLAGS := -mcpu=arm7tdmi -mthumb-interwork
HOST_CFLAGS := -DHOST -O2 -Wall -Wextra -Isrc
WASM_CFLAGS := --target=wasm32 -nostdlib -O2 -DWASM -Isrc -ffreestanding \
	-Wl,--no-entry -Wl,--export-memory -Wl,--initial-memory=262144 \
	-Wl,-z,stack-size=16384 -Wl,--allow-undefined

SRCS := src/game.c src/lm.c src/gfx.c src/platform.c src/main.c
HOST_SRCS := src/game.c src/lm.c src/gfx.c src/platform.c src/host_main.c

.PHONY: all gba host wasm tables test clean

all: tables gba host wasm

tables: src/lm_lut.h

src/lm_lut.h: tools/gen_lm_lut.py
	python3 tools/gen_lm_lut.py

gba: dist/makemore.gba

dist/makemore.elf: tables src/crt0.S src/gba.ld $(SRCS)
	@mkdir -p dist
	$(CC) $(GBA_ASFLAGS) -marm -c src/crt0.S -o dist/crt0.o
	$(CC) $(GBA_CFLAGS) -c src/game.c -o dist/game.o
	$(CC) $(GBA_CFLAGS) -c src/lm.c -o dist/lm.o
	$(CC) $(GBA_CFLAGS) -c src/gfx.c -o dist/gfx.o
	$(CC) $(GBA_CFLAGS) -c src/platform.c -o dist/platform.o
	$(CC) $(GBA_CFLAGS) -c src/main.c -o dist/main.o
	$(CC) -nostdlib -T src/gba.ld -Wl,--gc-sections -o $@ \
		dist/crt0.o dist/game.o dist/lm.o dist/gfx.o dist/platform.o dist/main.o -lgcc

dist/makemore.gba: dist/makemore.elf tools/gbafix.py
	$(OBJCOPY) -O binary dist/makemore.elf dist/makemore.gba
	python3 tools/gbafix.py dist/makemore.gba MAKEMORE MKMR
	cp dist/makemore.gba web/public/makemore.gba

host: dist/makemore-host

dist/makemore-host: tables $(HOST_SRCS)
	@mkdir -p dist
	$(HOSTCC) $(HOST_CFLAGS) -o $@ $(HOST_SRCS)

wasm: web/public/makemore.wasm

web/public/makemore.wasm: tables $(SRCS)
	@mkdir -p web/public
	$(CLANG) $(WASM_CFLAGS) \
		-o $@ src/game.c src/lm.c src/gfx.c src/platform.c src/main.c

test: host
	dist/makemore-host --test

clean:
	rm -rf dist
	rm -f web/public/makemore.wasm web/public/makemore.gba
