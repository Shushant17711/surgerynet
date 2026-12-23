"""E11 -- what flipped bits do to SurgeryNet's memory, and what a range check saves.

Radiation flips bits in memory. Here bits are flipped at random in every number a decoder
keeps there: its weights and, for the E10 decoders, the encoder's two lookup tables. The
damaged decoder then decodes the same test shots:

* ``none``      as it is
* ``fallback``  as it is, but any answer that is not a number, or is larger than a healthy
                one, is replaced by correlated matching's (hybrid only)
* ``check``     after every out-of-range number has been set to zero
* ``full``      after the whole of models/range_guard.py (check, plus the safe copy of
                matching's vote), and with the fallback (hybrid only)

A damaged copy still works if it makes no more mistakes than its limit: plain MWPM's error
rate for the hybrid, 1.1 times its own healthy error rate for the networks without matching.

Assumed undamaged: the matching decoders inside the hybrid, the program, the guard's numbers.

An E10 decoder, from its saved weights:

    python -m experiments.e10_matching_graph ... --mode hybrid --save hybrid.pt
    python -m experiments.e11_bit_flips --circuit c.stim --k 1 --kind timelike --p 0.002 --weights hybrid.pt

The original network, trained here first with E7's settings (about 15 minutes on a CPU):

    python -m experiments.e11_bit_flips --circuit c.stim --k 1 --kind timelike --p 0.002 --original
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import stim
import torch

from circuits.configurations import k_to_distance
from models.matching_gnn import MatchingGNN, MatchingPrior, ShotEncoder
from models.range_guard import RangeGuard, trust_matching_if_broken

SHARES = [1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
SHOT_SEED = 24_680


class Memory:
    """All of a decoder's numbers as one long row of bits, flipped in place and put back."""

    def __init__(self, tensors: dict[str, torch.Tensor]):
        self.words = [t.numpy().reshape(-1).view(np.uint32) for t in tensors.values()]
        self.saved = [w.copy() for w in self.words]
        self.ends = np.cumsum([len(w) for w in self.words])
        self.bits = 32 * int(self.ends[-1])

    def flip(self, share: float, rng: np.random.Generator) -> int:
        """Flip this share of all bits, at random places. Returns how many."""
        n = int(rng.poisson(share * self.bits))
        where = rng.integers(0, self.bits, n)
        mask = np.zeros(self.bits // 32, np.uint32)
        np.bitwise_xor.at(mask, where >> 5, np.uint32(1) << (where & 31).astype(np.uint32))
        for w, m in zip(self.words, np.split(mask, self.ends[:-1])):
            w ^= m
        return n

    def restore(self) -> None:
        for w, s in zip(self.words, self.saved):
            w[:] = s


class Shots:
    """Test shots for an E10 decoder, batched so that all shots in a batch have equally many
    fired detectors.

    Padding would let one damaged table entry (detector 0, the padding index) spoil shots
    that never touch it, which cannot happen when shots are decoded one at a time.
    """

    def __init__(self, circuit: stim.Circuit, enc: ShotEncoder, matching: MatchingPrior, n: int, seed: int, batch: int = 1000):
        det, obs = circuit.compile_detector_sampler(seed=seed).sample(n, separate_observables=True)
        fired = det.sum(1)
        groups = [np.flatnonzero(fired == v) for v in np.unique(fired)]
        order = np.concatenate(groups)
        self.enc = enc
        self.batches = [(det[j], matching(det[j])) for g in groups for j in np.split(g, range(batch, len(g), batch))]
        self.prior = torch.cat([p for _, p in self.batches])
        self.truth = obs[order, 0]
        self.mwpm, self.correlated = (float((guess != self.truth).mean()) for guess in matching.predictions(det[order]))

    @torch.no_grad()
    def decode(self, model: MatchingGNN) -> torch.Tensor:
        return torch.cat([model(*self.enc(d), p) if model.hybrid else model(*self.enc(d)) for d, p in self.batches])


class OriginalShots:
    """The same for the original network, which reads torch_geometric graphs."""

    def __init__(self, circuit: stim.Circuit, kind: str, k: int, n: int, seed: int, batch: int = 500):
        from torch_geometric.data import Batch

        from data.generate import ShotBatch
        from data.to_graph import GraphBuildContext, batch_to_graphs

        det, obs = circuit.compile_detector_sampler(seed=seed).sample(n, separate_observables=True)
        shots = ShotBatch(det, obs, circuit.get_detector_coordinates())
        graphs = batch_to_graphs(shots, GraphBuildContext.build(circuit, float(k_to_distance(k))), kind)
        self.batches = [Batch.from_data_list(graphs[i : i + batch]) for i in range(0, n, batch)]
        self.truth = obs[:, 0]
        self.mwpm, self.correlated = (float((guess != self.truth).mean()) for guess in MatchingPrior(circuit).predictions(det))

    @torch.no_grad()
    def decode(self, model) -> torch.Tensor:
        return torch.cat([model.forward_selected(b) for b in self.batches])


def load(weights: Path, circuit: stim.Circuit, k: int) -> tuple[MatchingGNN, ShotEncoder, MatchingPrior]:
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    a = saved["args"]
    model = MatchingGNN(int(a["dim"]), int(a["layers"]), hybrid=a["mode"] == "hybrid")
    model.load_state_dict(saved["state"])
    return model, ShotEncoder(circuit, float(k_to_distance(k))), MatchingPrior(circuit)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--circuit", type=Path, required=True)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--weights", type=Path, help="saved by e10_matching_graph --save")
    which.add_argument("--original", action="store_true", help="train and test the original network (E7)")
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--kind", choices=("spacelike", "timelike"), required=True)
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--copies", type=int, default=20, help="damaged copies at each damage level")
    ap.add_argument("--shots", type=int, default=10_000)
    ap.add_argument("--train-shots", type=int, default=30_000, help="for --original")
    ap.add_argument("--epochs", type=int, default=20, help="for --original")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/e11_bit_flips.jsonl"))
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)

    circuit = stim.Circuit.from_file(str(a.circuit))
    if a.original:
        from experiments.e5_surgery_trained import run

        _, model = run(str(a.circuit), float(k_to_distance(a.k)), a.kind, train_shots=a.train_shots, test_shots=1000,
                       epochs=a.epochs, seed=a.seed, p=a.p, k=a.k, device="cpu")
        name, hybrid, shots = "original", False, lambda n, seed: OriginalShots(circuit, a.kind, a.k, n, seed)
        guard = check_only = RangeGuard(model)
    else:
        model, enc, matching = load(a.weights, circuit, a.k)
        name, hybrid, shots = a.weights.name, model.hybrid, lambda n, seed: Shots(circuit, enc, matching, n, seed)
        guard, check_only = RangeGuard(model, enc), RangeGuard(model, enc, keep=())
    model.eval().requires_grad_(False)

    test = shots(a.shots, SHOT_SEED)
    error = lambda logit: float(((logit > 0).numpy() != test.truth).mean())
    largest = float(shots(min(a.shots, 5000), SHOT_SEED + 1).decode(model).abs().max())  # healthy range, from other shots
    healthy = error(test.decode(model))
    limit = test.mwpm if hybrid else 1.1 * healthy
    memory, rng = Memory(guard.memory), np.random.default_rng(a.seed)
    head = dict(kind=a.kind, k=a.k, p=a.p, decoder="hybrid" if hybrid else "original" if a.original else "gnn", net=name, numbers=guard.size,
                shots=a.shots, healthy=healthy, mwpm=test.mwpm, correlated_mwpm=test.correlated, limit=limit)
    print(json.dumps(head), flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    start, broken = time.time(), 0  # damage levels in a row at which no unprotected copy worked
    for share in SHARES:
        errors: dict[str, list[float]] = {"none": [], "fallback": [], "check": [], "full": []}
        flips = []
        for _ in range(a.copies):
            flips.append(memory.flip(share, rng))
            if broken < 2:
                logit = test.decode(model)
                errors["none"].append(error(logit))
                if hybrid:
                    errors["fallback"].append(error(trust_matching_if_broken(logit, test.prior, largest)))
            check_only.repair()
            errors["check"].append(error(test.decode(model)))
            if hybrid:
                guard.repair()
                errors["full"].append(error(trust_matching_if_broken(test.decode(model), test.prior, largest)))
            memory.restore()
        ways = {w: dict(copies=len(e), works=float(np.mean(np.array(e) <= limit)), error=float(np.mean(e))) for w, e in errors.items() if e}
        broken = broken + 1 if ways.get("none", {"works": 0})["works"] == 0 else 0
        with open(a.out, "a") as f:
            f.write(json.dumps({**head, "share": share, "flips": float(np.mean(flips)), **ways}) + "\n")
        print(f"{share:.0e} of bits, {np.mean(flips):9.1f} flips ({time.time() - start:.0f}s): "
              + ", ".join(f"{w} {v['works']:.0%} work, error {v['error']:.4f}" for w, v in ways.items()), flush=True)


if __name__ == "__main__":
    main()
