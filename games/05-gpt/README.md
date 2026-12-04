# SABOTAGED // GPT

Part 5 of the [Zero to Hero](../../README.md) games. It is Karpathy’s *Let's build GPT* lecture from the [Zero to Hero](https://karpathy.ai/zero-to-hero.html) syllabus: a character-level decoder that adds a token embedding to a position embedding, then runs causal self-attention. The mask, the scale, the positions, the residual adds, and the layer norm have been sabotaged. You patch them on an 8×8 grid and watch the next-character loss fall.

The grid is query by key, `t0` through `t7`. A lit cell above the diagonal means position `i` can see a future character. With the causal mask on, that triangle is empty. The row under the grid is the block: `POS`, `MSK`, `QK`, `+R`, `LN`. A red label is the broken one. The plot on the right is the training NLL. The gold line is the goal, 1.45. A sampled name stays red until it draws the stop token.

The same engine runs on the GBA and in the browser. The ROM is a real `.gba`. Weights and activations are Q16.16. `ln`, `exp`, `tanh`, and `rsqrt` come from lookup tables.

![Title screen. SABOTAGED GPT. Patch the mask, the scale, the skip.](docs/title.png)

## Cases

Eight cases, all unlocked. A rank is S, A, or B from how many patches you used and how many epochs it took to hold NLL at or under 1.45 for two epochs in a row. S is the clean fix inside 28 epochs.

1. **Leak** — the causal mask is off, so the upper triangle of the 8×8 grid is filled. A position can see the character it is supposed to predict. Turn the mask on and that triangle goes empty.
2. **Pos** — the position embedding is not added, so an `a` at index 0 is the same vector as an `a` at index 5. Add it back.
3. **Scale** — the attention scores are the raw dots. Divide by `sqrt(head dim)` before the softmax. With two heads that factor is `1/2`.
4. **Resid** — each sublayer overwrites the stream (`x = sublayer(x)`) instead of adding to it. Loss sits near 2 and the sampled names run on without a stop. Restore `+=`.
5. **Norm** — pre-norm layernorm is bypassed. Turn it on. The goal is still 1.45 after the run resets.
6. **Heads** — the block has one head. It does not hold 1.45. Two heads do.
7. **Both** — the future is visible and the dots are unscaled. Both have to be patched.
8. **Melt** — two blocks, with positions off, the mask off, and the residual assign. Clear all three. The loss stays near 2 until the highway is back.

![The case list. Leak is selected.](docs/cases.png)

![Leak. The upper triangle of the 8×8 grid is filled, MSK is red, and the knob says CAUSAL MASK OFF.](docs/leak.png)

![Scale. The mask is on, so the upper triangle is empty, and QK is red because the dots are not divided.](docs/scale.png)

![Resid, eight epochs in. NLL is still 2.03, +R is red, and the names in red never drew a stop.](docs/resid.png)

![Melt. POS, MSK, and +R are red together. Three knobs, three faults.](docs/melt.png)

![Leak, patched. The upper triangle is empty, the curve has fallen to the gold line, and the coach is green.](docs/fixed.png)

![Sampled names after the mask is on. A name stays white once it draws the stop token.](docs/names.png)

![Case closed. Leak, rank S, one patch, 14 epochs.](docs/rank.png)

## Controls

| GBA | Keyboard (browser) | What it does |
| --- | --- | --- |
| D-pad | Arrow keys | Up and down move between the knobs. Left and right move the gold row on the grid |
| A | Z | Toggle the selected patch. The run resets |
| B | X | Reset to the sabotaged start |
| Start | Enter | Run or pause |
| Select | Shift | Cycle 1× / 4× and the NLL plot / sampled names |
| L / R | Q / W | Head 0, head 1, then the leak map |

A red `!` on a knob means that rule is not the repaired one. The coach line stays orange until the case's patches are in, then it turns green. Rank still waits for the loss.

## Build

From this directory. You need `arm-none-eabi-gcc` for the ROM, ordinary `gcc` for the host tester, and `clang` with `wasm-ld` for the browser build. From the repository root, `make -C games/05-gpt` builds this part and `make` builds every game.

```bash
make            # ROM + host + wasm
make test       # each case fails while sabotaged and clears on the real fix
make gba        # dist/gpt.gba
```

Push a `v*` tag, such as `v0.1.0`, and the Release workflow builds every game and attaches each `.gba` to that GitHub Release. This ROM is `dist/gpt.gba`. The same workflow can be started from the Actions tab; it asks for the tag.

Play the ROM in [mGBA](https://mgba.io/) or on hardware. Play the same engine in a browser:

```bash
cd web
npm install
npm run dev
```

The dev server is on port 4525.

## From scratch, on purpose

No libgba, no engine SDK. This part is a cartridge header, an ARM startup stub, a linker script, Mode 4 software drawing, and a fixed-point decoder. Vocabulary is 27 (`.` and `a`–`z`). Context is 8. The embedding is 8 channels, split into two heads of 4, with a tanh MLP of width 16. Melt uses two blocks; the other cases use one. The batch is 4. The net lives in EWRAM.

Each block is pre-norm: layer-norm, causal self-attention, residual add, layer-norm, MLP, residual add, then a linear map to 27 logits. The loss is the mean next-token NLL on positions that are not a padding dot predicting another padding dot, so the curve is about the name. The step divides by the batch. Sampling starts from eight dots, reads the last position, shifts the window, and stops on `.`.
