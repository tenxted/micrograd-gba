# Part 1. Run from this directory, or from the repo root with `make`.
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
	-Wl,--no-entry -Wl,--export-memory -Wl,--initial-memory=131072 \
	-Wl,-z,stack-size=16384 -Wl,--allow-undefined

SRCS := src/game.c src/value.c src/gfx.c src/platform.c src/main.c
HOST_SRCS := src/game.c src/value.c src/gfx.c src/platform.c src/host_main.c

.PHONY: all gba host wasm tables test clean

all: tables gba host wasm

tables: src/font.h src/tanh_lut.h

src/font.h: tools/gen_font.py
	python3 tools/gen_font.py

src/tanh_lut.h: tools/gen_tanh.py
	python3 tools/gen_tanh.py

gba: dist/micrograd.gba

dist/micrograd.elf: tables src/crt0.S src/gba.ld $(SRCS)
	@mkdir -p dist
	$(CC) $(GBA_ASFLAGS) -marm -c src/crt0.S -o dist/crt0.o
	$(CC) $(GBA_CFLAGS) -c src/game.c -o dist/game.o
	$(CC) $(GBA_CFLAGS) -c src/value.c -o dist/value.o
	$(CC) $(GBA_CFLAGS) -c src/gfx.c -o dist/gfx.o
	$(CC) $(GBA_CFLAGS) -c src/platform.c -o dist/platform.o
	$(CC) $(GBA_CFLAGS) -c src/main.c -o dist/main.o
	$(CC) -nostdlib -T src/gba.ld -Wl,--gc-sections -o $@ \
		dist/crt0.o dist/game.o dist/value.o dist/gfx.o dist/platform.o dist/main.o -lgcc

dist/micrograd.gba: dist/micrograd.elf tools/gbafix.py
	$(OBJCOPY) -O binary dist/micrograd.elf dist/micrograd.gba
	python3 tools/gbafix.py dist/micrograd.gba MICROGRAD MGVE
	cp dist/micrograd.gba web/public/micrograd.gba

host: dist/micrograd-host

dist/micrograd-host: tables $(HOST_SRCS)
	@mkdir -p dist
	$(HOSTCC) $(HOST_CFLAGS) -o $@ $(HOST_SRCS)

wasm: web/public/micrograd.wasm

web/public/micrograd.wasm: tables $(SRCS)
	@mkdir -p web/public
	$(CLANG) $(WASM_CFLAGS) \
		-o $@ src/game.c src/value.c src/gfx.c src/platform.c src/main.c

test: host
	dist/micrograd-host --test

clean:
	rm -rf dist
	rm -f web/public/micrograd.wasm web/public/micrograd.gba
