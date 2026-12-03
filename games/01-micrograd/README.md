# MICROGRAD

Part 1 of the [Zero to Hero](../../README.md) games. It teaches Andrej Karpathy’s [building micrograd](https://karpathy.ai/zero-to-hero.html) by making you *do* the lecture.

You do not sit through quizzes about derivatives. You bump a number and watch the output flinch. You evaluate a graph in topological order. You fire backward from the loss, one local rule at a time. You forget to zero-grad, and the pile-up is the punchline.

The same scalar autograd engine runs on the GBA and in the browser. The ROM is a real `.gba`.

![Title screen. MICROGRAD, Zero to Hero. Three nodes, plus, times, and L, and a prompt to press Start.](docs/title.png)

## The labs

They follow the video’s order:

1. **A tiny bump** — slope is how hard `f` cares when you nudge `x`.
2. **Find the valley** — `f(x) = 3x² − 4x + 5`. Follow the slope downhill.
3. **Three knobs** — `d = a*b + c`. Partial derivatives as which way to turn each knob.
4. **The expression** — a `Value` remembers its parents. Forward pass, in order.
5. **Through the mul** — each input gets the *other* one times the incoming grad.
6. **Plus routes** — addition copies the gradient. It is a wire.
7. **L = (a·b + c)·f** — Karpathy’s graph, backprop by hand.
8. **One step** — nudge leaves along their gradients. `L` should rise.
9. **tanh** — squash, then feel the gate `1 − o²` close when you saturate.
10. **A neuron** — `o = tanh(x1 w1 + x2 w2 + b)`. `x2` is 0, so `w2` cannot matter.
11. **Used twice** — `b = a + a`. Two paths, grads add. `+=`, not overwrite.
12. **Train** — loss, zero-grad, backward, step. Forget zero-grad and they pile up.

![The lab list, from A Tiny Bump through Train.](docs/labs.png)

## Controls

| GBA | Keyboard (browser) |
| --- | --- |
| D-pad | Arrow keys |
| A | Z |
| B | X |
| Start | Enter (opens the lab note; on One Step / Train it is a verb) |
| Select | Shift (on One Step: lab note) |
| L / R | Q / W |

B returns to the lab list. On the title screen, L+R+Select opens every lab.

## How the teaching works

Each lab opens with why it exists and a one-line goal. During play the top bar keeps that goal, and the bottom bar coaches the next move from the live graph. Start (Select on One Step) reopens the lab note.

The pictures are the lesson:

![A tiny bump. f(x) = 2x, with the gold run and the red rise drawn on the curve.](docs/bump.png)

![Find the valley. f(x) = 3x² − 4x + 5, the same bump drawn next to 6x−4.](docs/valley.png)

- On the plots, the gold and red corner is rise over run. `H` is the bump, `DF` is how much `f` moved, and slope is `DF/H`. In the valley the same bump is printed next to `6x−4`.

![Three knobs. d = a*b + c, the partial DD/DA = B, and the meter’s green side where D is at most 0.](docs/knobs.png)

- Knob cards are partial derivatives. `DD/DA = B`. The meter’s green side is `D <= 0`.

![L = (a·b + c)·f. Green numbers are values, the red number is the grad, and the orange edge is ready to fire.](docs/chain.png)

![Used twice. Two wires leave A, each tagged +1, so the grads add.](docs/twice.png)

- Graph chips: gold tab is a weight, gray tab is frozen data, green number is the forward value, red number is the grad. An orange edge is armed. A wire tag is the local factor (`*-2`, `+1`, or the tanh gate). Two wires out of one node mean the grads add.

![tanh. The output flattens as n grows, and the purple gate 1 − o² closes.](docs/tanh.png)

- tanh squashes into ±1. Purple is the gate `1 − o²`, and it closes when the curve flattens.

![Train. The step lamp is lit, the weights have moved, and the loss curve is falling.](docs/train.png)

![Train with zero skipped. The zero lamp is red, the curve is the piled loss, and the coach says the grads are still stacked.](docs/train-piled.png)

- Train lamps are the loop: forward, zero, backward, step. The curve is the loss. Skip zero and the zero lamp goes red because the grads stacked.

## Build

From this directory. You need `arm-none-eabi-gcc` for the ROM, ordinary `gcc` for the host tester, and `clang` with wasm32 for the browser build. From the repository root, `make -C games/01-micrograd` builds this part and `make` builds every game.

```bash
make            # ROM + host + wasm
make test       # autograd checks against the lecture numbers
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

No libgba, no engine SDK. This part is a cartridge header, an ARM startup stub, a linker script, Mode 4 software drawing, and a Q16.16 `Value` graph with `+`, `*`, and `tanh` — the same local backward rules as [micrograd](https://github.com/karpathy/micrograd).

The Nintendo logo bytes in the header are the ones every GBA homebrew fixer writes so the BIOS will boot the ROM.
