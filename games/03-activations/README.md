# SABOTAGED // BATCHNORM

Part 3 of the [Zero to Hero](../../README.md) games. It teaches Andrej Karpathy’s [activations, gradients, and BatchNorm](https://youtu.be/P6sfmUTpUmc) lecture (makemore part 3) by handing you a deep name model whose training has stalled, and letting you read the failure off the layers.

Three hidden layers and an output layer. Each one is a live histogram. A red percent means the layer is pinned: `tanh` at ±1, or ReLU units that never fire. You patch the init, the gain, BatchNorm, or the learning rate, hit Run, and watch the bars pull into a hump while the train loss (cyan) and the eval loss (gold) come down together.

The same engine runs on the GBA and in the browser. The ROM is a real `.gba`. Weights, activations, and BatchNorm stats are Q16.16. `ln`, `exp`, `tanh`, and `1/sqrt` come from lookup tables, with one Newton step on the inverse square root. The batch is 16 names, so the mean is a shift.

![Title screen. SABOTAGED BATCHNORM. Patch, run, look.](docs/title.png)

## Cases

Eight cases, all unlocked. A rank is S, A, or B from how many patches you used and how many epochs it took. S is the clean fix.

The two numbers on the top bar are train loss and eval loss. Eval always uses the running BatchNorm stats, which is how a frozen buffer gives itself away. The percent on a card is saturation, or, for ReLU, the share of units that never fired.

1. **Hockey** — the output weights are far too big, so the first loss is about 12 instead of `ln(27) ≈ 3.30`.
2. **Edges** — unit-gaussian hidden weights pin `tanh` at both ends.
3. **Grave** — ReLU plus a learning rate of 1.5 knocks later layers permanently off.
4. **Rescue** — the gain is 3× too hot. BatchNorm recenters the layer anyway.
5. **Bias** — a bias in front of BatchNorm has a gradient of zero. Turn it off.
6. **Amnesia** — training looks fine, then eval saturates, because BatchNorm momentum is 0 and the running stats never move.
7. **Ratios** — the update-ratio ticks should sit on the −3 line (`lr · grad / data ≈ 1e-3`). They don't.
8. **Melt** — loud output, unit init, frozen momentum, and a dead bias, all at once.

![The case list. Hockey is selected.](docs/cases.png)

![Hockey, still broken. The loss starts near 12, and 54% of the output logits are already huge.](docs/hockey.png)

![Edges. L2 and L3 are spikes at ±1. The middles of those histograms are empty.](docs/edges.png)

![Grave, four epochs in. L2 and L3 are 100% dead, so those backward paths are gone.](docs/grave.png)

![Amnesia, eval view. Train loss is falling and the eval histograms are pinned, because the running stats are still 0 and 1.](docs/amnesia.png)

![Ratios, patched. Each layer's marker sits on the −3 line.](docs/ratios.png)

![Rescue, BatchNorm on. Saturation is a few percent and the hidden layers are humps again.](docs/rescue.png)

![Case closed. Hockey, rank S, one patch, eight epochs.](docs/rank.png)

## Controls

| GBA | Keyboard (browser) | What it does |
| --- | --- | --- |
| D-pad | Arrow keys | Move between the patches on this case |
| A | Z | Cycle the selected patch. The run resets |
| B | X | Reset to the sabotaged start |
| Start | Enter | Run or pause |
| Select | Shift | Cycle 1× / 4× and train histograms / eval histograms |
| L / R | Q / W | Activations, then backward gradients, then the update-ratio gauge |

On the gauge, the gold tick is −3. A marker on that tick is learning at the rate the lecture asks for. A name in red never drew the stop token.

## Build

From this directory. You need `arm-none-eabi-gcc` for the ROM, ordinary `gcc` for the host tester, and `clang` with `wasm-ld` for the browser build. From the repository root, `make -C games/03-activations` builds this part and `make` builds every game.

```bash
make            # ROM + host + wasm
make test       # each case fails while sabotaged and clears on the real fix
make gba        # dist/batchnorm.gba
```

Push a `v*` tag, such as `v0.1.0`, and the Release workflow builds every game and attaches each `.gba` to that GitHub Release. This ROM is `dist/batchnorm.gba`. The same workflow can be started from the Actions tab; it asks for the tag.

Play the ROM in [mGBA](https://mgba.io/) or on hardware. Play the same engine in a browser:

```bash
cd web
npm install
npm run dev
```

## From scratch, on purpose

No libgba, no engine SDK. This part is a cartridge header, an ARM startup stub, a linker script, Mode 4 software drawing, and a fixed-point MLP. Hidden width is 8 and the context is 3 characters, small enough that a batch step fits a frame. BatchNorm uses the batch mean and variance in train mode and the running stats in eval. The sabotaged flags are the lesson: output scale, Kaiming init (`5/3` over sqrt of fan-in for `tanh`, `sqrt(2)` for ReLU), gain, whether the bias is even wired, BatchNorm itself, and its momentum.

The Nintendo logo bytes in the header are the ones every GBA homebrew fixer writes so the BIOS will boot the ROM.
