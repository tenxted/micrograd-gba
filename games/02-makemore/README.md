# SABOTAGED // MAKEMORE

Part 2 of the [Zero to Hero](../../README.md) games. It teaches Andrej Karpathy’s [building makemore](https://youtu.be/PaCmpygFfXo) by putting you in front of a character model that someone has broken.

A tiny list of names is the whole corpus. The model is first a bigram table (counts, row probabilities, negative log-likelihood, sampling) and later a one-layer MLP (embeddings, a context window, `tanh`, softmax). You do not edit the matrix by hand. You read the heatmap, the next-character bars, the names it speaks, and the loss, patch the broken rule, and hit Run.

The same engine runs on the GBA and in the browser. The ROM is a real `.gba`. Counts are 16-bit. Probabilities, log, exp, and the loss are Q16.16. `ln`, `exp`, and `tanh` come from lookup tables. Sampling is a cumulative draw against an xorshift32 stream. The boundary token is `.`. It starts a name and it ends one.

![Title screen. SABOTAGED MAKEMORE. Patch, run, listen.](docs/title.png)

## Cases

Eight cases, all unlocked. A rank is S, A, or B from how many patches you used and how many epochs it took to reach the target loss. S is the clean fix. Extra patches or a long grind drop you to A, then B.

The number on the top bar is always the real next-character loss, even when the trainer is aimed at the wrong character or the wrong sign. It turns green only when the case’s rule is fixed and the loss is under the line.

1. **Dot map** — `.` is stored in the same slot as `A`, so a name never hits the stop token.
2. **Raw row** — a row of counts is used as if it already summed to 1. The sampler falls off the end and writes `Z`.
3. **Zero trap** — a held-out name, `QUIN`, walks pairs the table has never seen. Loss is that name alone.
4. **Echo** — the target is the current character, and the sampler always takes the peak. It says `.` and nothing else.
5. **Sign flip** — the bigram logits step uphill. Loss climbs.
6. **Blind** — the MLP only sees one character. Widening the window is what gets under the line.
7. **Sat net** — the starting weights pin `tanh` shut. A smaller init lets the loss move.
8. **Meltdown** — window, loss sign, sampler, and learning rate are all wrong at once.

![The case list. Dot map is selected.](docs/cases.png)

![Dot map, still broken. The names run to the end of the buffer and stay red, because nothing samples the stop token.](docs/dot.png)

![Raw row. Counts were never divided by the row sum, the loss sits near 3.5, and every name collapses into Z.](docs/raw.png)

![Echo. Predicting the current character paints a diagonal, and the sampler’s only word is a dot.](docs/echo.png)

![Dot map, patched. The loss is the bigram number, short names stop, and a name that runs long stays red.](docs/names.png)

![The same model as next-character bars. The row for the dot puts its mass on the letters that actually start names.](docs/bars.png)

![Blind, window set to 3. The loss is falling toward the bigram line, and the names are starting to look like the corpus.](docs/loss.png)

![Meltdown, four patches in. The window is 3, the names match that wider model, and the loss is still on its way down.](docs/melt.png)

![Case closed. Dot map, rank S, one patch, two epochs.](docs/rank.png)

## Controls

| GBA | Keyboard (browser) | What it does |
| --- | --- | --- |
| D-pad | Arrow keys | Move the patch cursor, or step the context row |
| A | Z | Cycle the selected patch. The run resets so the epoch count starts over |
| B | X | Reset to the sabotaged start |
| Start | Enter | Run or pause |
| Select | Shift | Cycle heatmap, bars, and the loss curve, each at 1× and 4× |
| L / R | Q / W | Sample six names from the model as it stands |

`SAYS` is the latest batch. A name in red never drew `.`. Left and right change which matrix row the gold tick and the bars are showing.

## Build

From this directory. You need `arm-none-eabi-gcc` for the ROM, ordinary `gcc` for the host tester, and `clang` with `wasm-ld` for the browser build. From the repository root, `make -C games/02-makemore` builds this part and `make` builds every game.

```bash
make            # ROM + host + wasm
make test       # each case fails while sabotaged and clears on the real fix
make gba        # dist/makemore.gba
```

Push a `v*` tag, such as `v0.1.0`, and the Release workflow builds every game and attaches each `.gba` to that GitHub Release. This ROM is `dist/makemore.gba`. The same workflow can be started from the Actions tab; it asks for the tag.

Play the ROM in [mGBA](https://mgba.io/) or on hardware. Play the same engine in a browser:

```bash
cd web
npm install
npm run dev
```

## From scratch, on purpose

No libgba, no engine SDK. This part is a cartridge header, an ARM startup stub, a linker script, Mode 4 software drawing, and a fixed-point language model. Bigram rows are counts over 27 tokens. A gradient bigram is a table of logits with softmax and a step of `p - onehot`. The MLP looks up an embedding per context character, concatenates them, and runs one `tanh` hidden layer into 27 logits. The sabotaged flags are the lesson: the `.` slot, row normalization, `+1` smoothing, next-character shift, the sign of the loss, argmax versus a multinomial draw, the context width, the init scale, and the learning rate.

The Nintendo logo bytes in the header are the ones every GBA homebrew fixer writes so the BIOS will boot the ROM.
