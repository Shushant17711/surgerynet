"""E10 -- decoders on the matching graph, against plain and correlated MWPM.

Two learned decoders share one architecture (models/matching_gnn.py):

* ``gnn``     sees only the shot and the circuit's matching graph
* ``hybrid``  also sees what matching answered, and learns when to overrule it

Training shots are sampled fresh, so no shot is ever seen twice. All four decoders
are scored on the same test shots, which come from a seed never used in training.
Differences are reported as paired counts, because on shared shots that is a much
sharper test than comparing two separate error bars.

    python -m experiments.e10_matching_graph --circuit c.stim --k 1 --kind spacelike \\
        --p 0.002 --mode hybrid --train-shots 1000000
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import stim
import torch
import torch.nn.functional as F

from circuits.configurations import k_to_distance
from models.matching_gnn import MatchingGNN, MatchingPrior, ShotEncoder

TEST_SEED = 987_654


def predict(model, enc, prior, det, batch=1000) -> np.ndarray:
    model.eval()
    order = np.argsort(det.sum(1), kind="stable")
    out = np.zeros(len(det), bool)
    with torch.no_grad():
        for i in range(0, len(det), batch):
            j = order[i : i + batch]
            extra = (prior(det[j]).to(enc.node.device),) if model.hybrid else ()
            out[j] = (model(*enc(det[j]), *extra) > 0).cpu().numpy()
    model.train()
    return out


def paired(a_wrong: np.ndarray, b_wrong: np.ndarray) -> dict:
    """McNemar: of the shots where exactly one decoder is wrong, how lopsided is the split?"""
    only_a, only_b = int((a_wrong & ~b_wrong).sum()), int((b_wrong & ~a_wrong).sum())
    z = (only_b - only_a) / math.sqrt(max(only_a + only_b, 1))
    return {"only_model_wrong": only_a, "only_baseline_wrong": only_b, "z": round(z, 2)}


def train(circuit, k, mode, train_shots, dim, layers, batch, lr, seed, device, log_every=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc = ShotEncoder(circuit, float(k_to_distance(k))).to(device)
    prior = MatchingPrior(circuit)
    model = MatchingGNN(dim, layers, hybrid=mode == "hybrid").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = train_shots // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    sampler = circuit.compile_detector_sampler(seed=seed)
    chunk, running, start = 50, 0.0, time.time()
    for step in range(steps):
        if step % chunk == 0:
            det, obs = sampler.sample(chunk * batch, separate_observables=True)
            # batches of similar-sized shots waste less padding
            groups = np.argsort(det.sum(1), kind="stable").reshape(chunk, batch)[rng.permutation(chunk)]
        j = groups[step % chunk]
        extra = (prior(det[j]).to(device),) if model.hybrid else ()
        target = torch.from_numpy(obs[j, 0].astype(np.float32)).to(device)
        loss = F.binary_cross_entropy_with_logits(model(*enc(det[j]), *extra), target)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running = loss.item() if step == 0 else 0.99 * running + 0.01 * loss.item()
        if log_every and (step + 1) % log_every == 0:
            print(f"{(step + 1) * batch:>9} shots  loss {running:.4f}  {time.time() - start:.0f}s", flush=True)
    return model, enc, prior


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--circuit", type=Path, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--kind", choices=("spacelike", "timelike"), required=True)
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--mode", choices=("gnn", "hybrid"), required=True)
    ap.add_argument("--train-shots", type=lambda s: int(float(s)), default=1_000_000)
    ap.add_argument("--test-shots", type=lambda s: int(float(s)), default=200_000)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=Path("results/e10_matching_graph.jsonl"))
    ap.add_argument("--save", type=Path)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)

    circuit = stim.Circuit.from_file(str(a.circuit))
    start = time.time()
    model, enc, prior = train(
        circuit, a.k, a.mode, a.train_shots, a.dim, a.layers, a.batch, a.lr, a.seed, a.device,
        log_every=max(a.train_shots // a.batch // 10, 1),
    )
    minutes = (time.time() - start) / 60
    det, obs = circuit.compile_detector_sampler(seed=TEST_SEED).sample(a.test_shots, separate_observables=True)
    truth = obs[:, 0]
    plain, corr = prior.predictions(det)
    wrong = predict(model, enc, prior, det) != truth
    row = {
        "kind": a.kind, "k": a.k, "p": a.p, "decoder": a.mode, "seed": a.seed,
        "train_shots": a.train_shots, "test_shots": a.test_shots, "dim": a.dim, "layers": a.layers,
        "params": sum(q.numel() for q in model.parameters()), "train_minutes": round(minutes, 1), "device": a.device,
        "ler": float(wrong.mean()),
        "ler_mwpm": float((plain != truth).mean()),
        "ler_correlated_mwpm": float((corr != truth).mean()),
        "vs_mwpm": paired(wrong, plain != truth),
        "vs_correlated_mwpm": paired(wrong, corr != truth),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row, indent=1))
    if a.save:
        torch.save({"state": model.state_dict(), "args": {k: str(v) for k, v in vars(a).items()}}, a.save)


if __name__ == "__main__":
    main()
