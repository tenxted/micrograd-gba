# Zero to Hero

A Game Boy Advance game for each part of Andrej Karpathy’s [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html). You play the lecture. Each part ships as a `.gba` and in the browser.

![MICROGRAD title screen](games/01-micrograd/docs/title.png)

## Syllabus

| Part | Lecture | Game |
| --- | --- | --- |
| 1 | Building micrograd | [01-micrograd](games/01-micrograd/README.md) |
| 2 | Building makemore | [02-makemore](games/02-makemore/README.md) |
| 3 | Activations, gradients, BatchNorm | [03-activations](games/03-activations/README.md) |
| 4 | WaveNet and explicit backprop | [04-wavenet](games/04-wavenet/README.md) |
| 5 | Let's build GPT | [05-gpt](games/05-gpt/README.md) |
| 6 | WaveNet, included in part 4 | — |
| 7 | Makemore: MLP | — |
| 8 | The GPT tokenizer | — |

## Build

You need `arm-none-eabi-gcc` for the ROMs, ordinary `gcc` for the host testers, and `clang` with wasm32 for the browser builds.

```bash
make                          # every game: ROM, host, wasm
make test                     # each game's checks
make gba                      # dist/*.gba, one ROM per game
make -C games/01-micrograd    # just part 1
make -C games/02-makemore     # just part 2
make -C games/03-activations  # just part 3
make -C games/04-wavenet     # just part 4
make -C games/05-gpt          # just part 5
```

Play a ROM in [mGBA](https://mgba.io/) or on hardware. Browser builds are in each part's readme.

Push a `v*` tag, such as `v0.1.0`, and the Release workflow builds every game and attaches each `.gba` to that GitHub Release. The same workflow can be started from the Actions tab; it asks for the tag.

## Adding a game

Add `games/<order>-<name>/` with its own Makefile. It needs the targets `all`, `gba`, `host`, `wasm`, `test`, and `clean`, and it needs to write `dist/<name>.gba`. Append the directory name to `GAMES` in the root Makefile. `make gba` copies every ROM into `dist/`, and that directory is what the release publishes.
