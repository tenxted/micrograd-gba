# SABOTAGED // MICROGRAD

Part 1 of the [Zero to Hero](../../README.md) games. It teaches Andrej Karpathy’s [building micrograd](https://karpathy.ai/zero-to-hero.html) by putting you inside a live scalar net that someone has broken.

Every case opens already sabotaged. You move a cursor, read the forward value and the grad, patch the bad gate or the bad step, and hit Run. Training plays itself. The loss curve and the decision boundary tell you if the fix was the real one.

The same engine runs on the GBA and in the browser. The ROM is a real `.gba`. Numbers are Q16.16 fixed point. `tanh` and its derivative come from lookup tables.

![Title screen. SABOTAGED MICROGRAD. Patch, run, watch.](docs/title.png)

## Cases

Eight circuits, all unlocked. A rank is S, A, or B from how many patches you used and how many epochs it took to converge. S is the clean fix. Extra patches or a long grind drop you to A, then B.

1. **Dead wire** — a gate is stuck at zero, so the backward pulse dies.
2. **Diamond** — one value feeds two paths, and the combiner overwrites (`=`) instead of adding (`+=`).
3. **Sat wall** — the start weight pins `tanh` flat. The local derivative is basically gone.
4. **Hangover** — `zero_grad` is off, so `.grad` keeps stacking and the weight flies off.
5. **Wobble** — the learning rate is 2. Loss bounces instead of settling.
6. **Bad order** — backward fires a node before its consumer has a grad.
7. **Neuron** — one 2-input neuron, two faults. Carve a line between two blobs.
8. **Meltdown** — a tiny two-hidden MLP on an XOR-shaped set. Three faults. The boundary has to bend.

![The case list. Dead wire is selected, and the symptom is that the gate outputs zero.](docs/cases.png)

![Dead wire. The selected gate is red, its value is 0, its grad is -3, and the loss sparkline is flat.](docs/dead.png)

![Diamond. W is marked with an overwrite, both paths still carry pulses, and the loss is falling but the grad is only half of what the chain rule wants.](docs/diamond.png)

![Sat wall. The weight sits near 4, the tanh node is flagged, and the loss does not move.](docs/sat.png)

![Bad order. The backward schedule is red because a node runs before the one downstream of it.](docs/order.png)

![Neuron, patched. The fit view shows a line splitting the two classes.](docs/neuron.png)

![Meltdown, patched. The boundary bends between the XOR corners.](docs/melt.png)

![Case closed. Dead wire, rank S, one patch, two epochs.](docs/rank.png)

## Controls

| GBA | Keyboard (browser) | What it does |
| --- | --- | --- |
| D-pad | Arrow keys | Move the cursor |
| A | Z | Cycle the patch on the selected node, or step one epoch while paused |
| B | X | Reset the run to the sabotaged start |
| Start | Enter | Run or pause |
| Select | Shift | Cycle 1× loss, 4× loss, 1× fit, 4× fit |
| L / R | Q / W | Forward pulses, backward pulses, or the fault overlay |

On a node, cyan is the forward value and orange is the grad. A red frame is a dead unit. Orange is saturation. Purple is a dropped `+=`. While a run is going, cyan pulses travel toward the loss and orange pulses travel back toward the weights.

## Build

From this directory. You need `arm-none-eabi-gcc` for the ROM, ordinary `gcc` for the host tester, and `clang` with `wasm-ld` for the browser build. From the repository root, `make -C games/01-micrograd` builds this part and `make` builds every game.

```bash
make            # ROM + host + wasm
make test       # each case fails while sabotaged and clears on the real fix
make gba        # dist/micrograd.gba
```

Push a `v*` tag, such as `v0.1.0`, and the Release workflow builds every game and attaches each `.gba` to that GitHub Release. This ROM is `dist/micrograd.gba`. The same workflow can be started from the Actions tab; it asks for the tag.

Play the ROM in [mGBA](https://mgba.io/) or on hardware. Play the same engine in a browser:

```bash
cd web
npm install
npm run dev
```

## From scratch, on purpose

No libgba, no engine SDK. This part is a cartridge header, an ARM startup stub, a linker script, Mode 4 software drawing, and a Q16.16 graph with add, sub, mul, relu, tanh, and squared error. Backward is the local rule for each op: the other input for mul, `1 - tanh²` for tanh, and `+=` unless that node was sabotaged to overwrite.

The Nintendo logo bytes in the header are the ones every GBA homebrew fixer writes so the BIOS will boot the ROM.
