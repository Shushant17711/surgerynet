# SurgeryNet

Quantum computers need a decoder: a program that reads error signals and works out what went wrong. Learned decoders now do well when a logical qubit just sits in memory. Real computation also needs **lattice surgery**, where patches of qubits are merged and split, and there the shape of the decoding problem changes from one operation to the next.

SurgeryNet is a graph neural network decoder built for that case. This repo tests how close it gets to minimum-weight perfect matching (MWPM), the standard classical decoder.

![Logical error rate against physical error rate for the GNN and MWPM](results/timelike_threshold.png)

## Results

**Trained on surgery, the GNN comes within 8–9% of MWPM, but doesn't beat it.**

| Logical error rate | GNN | MWPM | Ratio |
|---|---|---|---|
| Surgery, spacelike errors | 0.0530 ± 0.0011 | 0.0491 ± 0.0012 | 1.08× |
| Surgery, timelike errors | 0.1082 ± 0.0046 | 0.0990 ± 0.0014 | 1.09× |
| Plain memory | 0.0013 ± 0.0002 | 0.0007 ± 0.0002 | 1.86× |

*Physical error rate p = 0.002, 8 seeds, 30,000 shots. Every row is in [`results/main_table.md`](results/main_table.md).*

- **Fixed-input networks can't do this at all.** MLP and CNN decoders expect one input shape, and surgery doesn't have one.
- **Edge weights matter most.** Before the GNN was given each error's probability, and tuned again around it, it was 2.3–2.8× worse than MWPM on surgery. Take the weights away and the error rate goes from 0.053 to 0.061 ([ablations](results/ABLATIONS.md)).
- **Training on memory doesn't transfer.** Used on surgery without retraining, the GNN gets 0.48, about the same as guessing.
- **Larger codes don't work yet.** At the next size up (k = 2) the GNN fails where MWPM still decodes. More training, other learning rates, more seeds and different pooling didn't fix it ([the investigation](results/K2_TRAINING_DEEP_DIVE.md)).

My best guess about that last failure is that a k = 2 shot breaks into about 18 separate pieces, and message passing can't carry information between them. A virtual node connected to everything is the next thing to try.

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
scripts/reproduce.sh                     # all experiments
```

A CUDA GPU is used if there is one. The published numbers come from an RTX 4060.

## Finding your way around

| Folder | Contents |
|---|---|
| `circuits/` | Merge and split circuits, built with TQEC |
| `data/` | Sampling, and turning error signals into graphs |
| `models/` | The GNN, the MLP and CNN comparisons, training |
| `baselines/` | MWPM and union-find |
| `experiments/` | E1–E9 and the follow-up checks |
| `results/` | Every table, plot and raw result |
| `paper/` | Draft paper |

[MIT](LICENSE)
