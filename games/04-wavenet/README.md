# SABOTAGED // WAVENET

Part 4 of the [Zero to Hero](../../README.md) games. It teaches the explicit backward pass from Andrej Karpathy’s makemore part 4, *Becoming a Backprop Ninja*, together with the WaveNet fusion tree from the hierarchical makemore lecture, on the [Zero to Hero](https://karpathy.ai/zero-to-hero.html) syllabus. An 8-character context is a flat slab until you pair it, and the backward kernels are sabotaged until you patch them.

Eight characters sit on the bottom row. With the tree on they fuse in adjacent pairs, `8 → 4 → 2 → 1`, and the root feeds 27 logits (`.` and `a`–`z`). The plot on the right is the training NLL. The gold line is the goal, 1.50. A name in red never drew the stop token.

The same engine runs on the GBA and in the browser. The ROM is a real `.gba`. Weights, activations, and gradients are Q16.16. `ln`, `exp`, and `tanh` come from lookup tables. The batch is 8, so a mean is a shift.

![Title screen. SABOTAGED WAVENET. Patch the backward pass.](docs/title.png)

## Cases

Eight cases, all unlocked. A rank is S, A, or B from how many patches you used and how many epochs it took to hold NLL at or under 1.50. S is the clean fix inside 36 epochs.

1. **Flat** — the eight characters feed one slab. Turn on pairwise fusion. The picture is the lesson: adjacent pairs, then pairs of pairs, then the root.
2. **Accum** — a repeated character, including the padding dots, keeps only the last gradient into its embedding row. The earlier copies are marked `!`. Switch the scatter to `+=`.
3. **Tanh** — the backward pass forwards `dh` unchanged and drops `(1 - t²)`. Saturated nodes stop shrinking their gradients.
4. **Uphill** — the loss gradient is `probs + one_hot` instead of `probs - one_hot`. NLL climbs and pegs at the top of the plot.
5. **Scale** — the gradient is not divided by the batch, so a learning rate of 0.5 takes huge steps. Divide by the batch. Leaving the rate at 0.5 is the step that reaches the goal.
6. **Matmul** — each linear layer still updates its weights, but the input gradient `dx` is zero, so nothing below that layer learns.
7. **Twin** — embeddings overwrite and `tanh` drops `(1 - t²)`. Both have to be patched.
8. **Gauntlet** — the loss sign, the `tanh` factor, and the embedding scatter are all wrong. Clear the three faults.

![The case list. Flat is selected.](docs/cases.png)

![Flat, still a slab. Eight characters hang off one bar, and the kernel row says TREE FLAT.](docs/flat.png)

![Tanh, backward set to passthrough. The kernel row reads TANH PASSTHRU.](docs/tanh.png)

![Uphill, four epochs in. NLL is 12.00 and the curve sits on the ceiling, because the loss gradient has the wrong sign.](docs/uphill.png)

![Matmul. The tree is drawn, and the linear kernel says DX=0, so the gradient stops on its way down.](docs/matmul.png)

![Flat, patched. Pairs fuse 8-4-2-1, the curve is falling toward the gold goal line, and the context ends in MIA.](docs/tree.png)

![Sampled names from the patched tree. A name stays red until it draws the stop token.](docs/names.png)

![Case closed. Flat, rank S, one patch.](docs/rank.png)

## Controls

| GBA | Keyboard (browser) | What it does |
| --- | --- | --- |
| D-pad | Arrow keys | Up and down move between the kernels. Left and right move the gold box along the eight characters |
| A | Z | Cycle the selected patch. The run resets |
| B | X | Reset to the sabotaged start |
| Start | Enter | Run or pause |
| Select | Shift | Cycle 1× / 4× and the NLL plot / sampled names |
| L / R | Q / W | Activations, then explicit gradients, then fault colors |

The kernel row is the backward rule you are editing: `TREE`, `TANH`, `EMB`, `LOSS`, `LIN`, or `LR`. A red `!` means that rule is not the repaired one. The coach line stays orange until the case's patches are in, then it turns green. Rank still waits for the loss.

## Build

From this directory. You need `arm-none-eabi-gcc` for the ROM, ordinary `gcc` for the host tester, and `clang` with `wasm-ld` for the browser build. From the repository root, `make -C games/04-wavenet` builds this part and `make` builds every game.

```bash
make            # ROM + host + wasm
make test       # each case fails while sabotaged and clears on the real fix
make gba        # dist/wavenet.gba
```

Push a `v*` tag, such as `v0.1.0`, and the Release workflow builds every game and attaches each `.gba` to that GitHub Release. This ROM is `dist/wavenet.gba`. The same workflow can be started from the Actions tab; it asks for the tag.

Play the ROM in [mGBA](https://mgba.io/) or on hardware. Play the same engine in a browser:

```bash
cd web
npm install
npm run dev
```

The dev server is on port 4524.

## From scratch, on purpose

No libgba, no engine SDK. This part is a cartridge header, an ARM startup stub, a linker script, Mode 4 software drawing, and a fixed-point WaveNet. Embedding width is 4 and the hidden width is 8, small enough that a batch step fits a frame. Each tier is one shared linear layer on the concatenated pair, then `tanh`, which is the convolution the lecture is about. The explicit backward kernels are the lesson: `d_z = dh * (1 - t*t)`, embedding gradients accumulated with `+=`, `dlogits = (probs - one_hot(y)) / batch`, and `dx = dy * W^T` with `dW = x^T * dy`.

The Nintendo logo bytes in the header are the ones every GBA homebrew fixer writes so the BIOS will boot the ROM.
