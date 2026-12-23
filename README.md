# SurgeryNet

Quantum computers need a decoder: a program that reads error signals and works out what went wrong. Learned decoders now do well when a logical qubit just sits in memory. Real computation also needs **lattice surgery**, where patches of qubits are merged and split, and there the shape of the decoding problem changes from one operation to the next.

SurgeryNet is a graph neural network decoder built for that case. This repo tests how close it gets to minimum-weight perfect matching (MWPM), the standard classical decoder.

![Logical error rate against physical error rate for the GNN and MWPM](results/timelike_threshold.png)

## Results

**A network that starts from matching's answer and learns when to overrule it beats standard MWPM on both kinds of surgery error.** It makes 17% fewer mistakes on spacelike errors and 13% fewer on timelike ones.

| Logical error rate | MWPM | Correlated MWPM | Hybrid | Hybrid against MWPM |
|---|---|---|---|---|
| Surgery, spacelike errors | 0.0491 | 0.0405 | 0.0406 | **0.83×** (2 runs) |
| Surgery, timelike errors | 0.0984 | 0.0906 | 0.0860 | **0.87×** (3 runs) |

*Smallest size (k = 1), physical error rate p = 0.002, 200,000 shared test shots. [Every run](results/MATCHING_GRAPH.md).*

How much of that did the network learn? Correlated MWPM is a stronger classical decoder that the hybrid gets to see. On **timelike errors the hybrid beats that too**, by 3% to 6% in all three runs. On spacelike errors it only ties, so the whole gain there comes from better matching.

### Without matching's help

**On its own, the GNN comes within 8–9% of MWPM, but doesn't beat it.**

| Logical error rate | GNN | MWPM | Ratio |
|---|---|---|---|
| Surgery, spacelike errors | 0.0530 ± 0.0011 | 0.0491 ± 0.0012 | 1.08× |
| Surgery, timelike errors | 0.1082 ± 0.0046 | 0.0990 ± 0.0014 | 1.09× |
| Plain memory | 0.0013 ± 0.0002 | 0.0007 ± 0.0002 | 1.86× |

*Physical error rate p = 0.002, 8 seeds, 30,000 shots. Every row is in [`results/main_table.md`](results/main_table.md).*

- **Fixed-input networks can't do this at all.** MLP and CNN decoders expect one input shape, and surgery doesn't have one.
- **Edge weights matter most.** Before the GNN was given each error's probability, and tuned again around it, it was 2.3–2.8× worse than MWPM on surgery. Take the weights away and the error rate goes from 0.053 to 0.061 ([ablations](results/ABLATIONS.md)).
- **Training on memory doesn't transfer.** Used on surgery without retraining, the GNN gets 0.48, about the same as guessing.
- **Larger codes are still the weak spot.** At the next size up (k = 2) the GNN fails where MWPM still decodes. More training, other learning rates, more seeds and different pooling didn't fix it ([the investigation](results/K2_TRAINING_DEEP_DIVE.md)).

My guess was that a k = 2 shot breaks into about 18 separate pieces and messages can't travel between them. So I gave the network the graph that MWPM itself matches on, where every pair of error signals is linked by the cheapest chain of errors between them. The early signs are mixed:

- **k = 2 at p = 0.0012:** the error rate falls from 0.065 to 0.027. MWPM is at 0.007, and the new network also trained for longer.
- **k = 1, timelike:** one run beat MWPM (0.0956 against 0.0984) and the next lost to it (0.1050), so I don't count that as a win.

### When radiation flips bits

**One flipped bit can silently break a decoder. With a small guard it lasts months or years in orbit instead of hours.** Radiation flips bits in memory, above all in orbit. This test flips random bits in everything a decoder keeps there, and counts how many damaged copies still work.

| Time in orbit until 1 in 20 copies fails | Unprotected | Range check | Range check, safe copy and fallback |
|---|---|---|---|
| Hybrid, spacelike errors | 29 hours | 7 years | no failure in 800 copies |
| Hybrid, timelike errors | 20 hours | 7 years | no failure in 1,200 copies |
| GNN alone, spacelike errors | 6 hours | 18 months | doesn't apply |
| GNN alone, timelike errors | 9 hours | 8 months | doesn't apply |

*Smallest size (k = 1), p = 0.002, if one bit in a million flips per day, as measured on one satellite. The hybrid fails when it does worse than MWPM, the GNN when its error rate rises by more than 10%. [Every damage level, and the limits](results/BIT_FLIPS.md).*

A broken copy gives no error message. It usually returns NaN, which the code reads as "no flip" for every shot. The guard ([`models/range_guard.py`](models/range_guard.py)) sets any number above its healthy range to zero (the range check). For the hybrid it also keeps a safe copy of the seven numbers that carry matching's vote, and falls back to correlated MWPM when an answer is broken. At sea level such flips are about 60,000 times rarer or more, so this matters in space, not in a lab.

> **If you want to cite a number, read [LIMITATIONS.md](LIMITATIONS.md) first.** In particular, the spacelike GNN "threshold" of 0.0149 in the sweep output isn't real: it falls between two points that are both at chance.

## Run it

You need two environments, because TQEC, which generates the surgery circuits, doesn't support Python 3.14. They only exchange `.stim` files.

```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt

python3.12 -m venv .venv-tqec
.venv-tqec/bin/pip install tqec
```

```bash
.venv/bin/python -m pytest
.venv/bin/python circuits/validate.py    # do this first: checks the circuits against MWPM
scripts/reproduce.sh --check             # confirms both environments are ready
scripts/reproduce.sh                     # experiments E1 to E9
```

The hybrid (E10) trains in about 10 minutes on one CPU core:

```bash
.venv-tqec/bin/python circuits/tqec_backend.py --distance-k 1 --p 0.002 --kind timelike --out timelike.stim
.venv/bin/python -m experiments.e10_matching_graph --circuit timelike.stim --k 1 --kind timelike --p 0.002 --mode hybrid
```

To see what flipped bits do to it (E11, about 20 minutes), add `--save hybrid.pt` to that last command, then:

```bash
.venv/bin/python -m experiments.e11_bit_flips --circuit timelike.stim --weights hybrid.pt --k 1 --kind timelike --p 0.002
```

A CUDA GPU is used if there is one, except in E11. The E1 to E9 numbers come from an RTX 4060, and E10 and E11 from a CPU.

## Finding your way around

| Folder | Contents |
|---|---|
| `circuits/` | Merge and split circuits, built with TQEC |
| `data/` | Sampling, and turning error signals into graphs |
| `models/` | The GNN, the hybrid, the bit-flip guard, the MLP and CNN comparisons, training |
| `baselines/` | MWPM, correlated MWPM and union-find |
| `experiments/` | E1–E11 and the follow-up checks |
| `results/` | Every table, plot and raw result |
| `paper/` | Draft paper |

[MIT](LICENSE)
