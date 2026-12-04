# Part 3. Run from this directory, or from the repo root with `make`.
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

SRCS := src/game.c src/net.c src/gfx.c src/platform.c src/main.c
HOST_SRCS := src/game.c src/net.c src/gfx.c src/platform.c src/host_main.c

.PHONY: all gba host wasm tables test clean

all: tables gba host wasm

tables: src/act_lut.h

src/act_lut.h: tools/gen_act_lut.py
	python3 tools/gen_act_lut.py

gba: dist/batchnorm.gba

dist/batchnorm.elf: tables src/crt0.S src/gba.ld $(SRCS)
	@mkdir -p dist
	$(CC) $(GBA_ASFLAGS) -marm -c src/crt0.S -o dist/crt0.o
	$(CC) $(GBA_CFLAGS) -c src/game.c -o dist/game.o
	$(CC) $(GBA_CFLAGS) -c src/net.c -o dist/net.o
	$(CC) $(GBA_CFLAGS) -c src/gfx.c -o dist/gfx.o
	$(CC) $(GBA_CFLAGS) -c src/platform.c -o dist/platform.o
	$(CC) $(GBA_CFLAGS) -c src/main.c -o dist/main.o
	$(CC) -nostdlib -T src/gba.ld -Wl,--gc-sections -o $@ \
		dist/crt0.o dist/game.o dist/net.o dist/gfx.o dist/platform.o dist/main.o -lgcc

dist/batchnorm.gba: dist/batchnorm.elf tools/gbafix.py
	$(OBJCOPY) -O binary dist/batchnorm.elf dist/batchnorm.gba
	python3 tools/gbafix.py dist/batchnorm.gba BATCHNORM ABNM
	cp dist/batchnorm.gba web/public/batchnorm.gba

host: dist/batchnorm-host

dist/batchnorm-host: tables $(HOST_SRCS)
	@mkdir -p dist
	$(HOSTCC) $(HOST_CFLAGS) -o $@ $(HOST_SRCS)

wasm: web/public/batchnorm.wasm

web/public/batchnorm.wasm: tables $(SRCS)
	@mkdir -p web/public
	$(CLANG) $(WASM_CFLAGS) \
		-o $@ src/game.c src/net.c src/gfx.c src/platform.c src/main.c

test: host
	dist/batchnorm-host --test

clean:
	rm -rf dist
	rm -f web/public/batchnorm.wasm web/public/batchnorm.gba
