"""Matching-graph features: give a neural decoder the graph MWPM actually matches on.

`data/to_graph.py` connects two fired detectors only when a *single* error
mechanism (or a small space-time radius) links them, so one shot falls apart into
many disconnected pieces (~18 at k=2, see results/K2_TRAINING_DEEP_DIVE.md) and
message passing cannot carry information between them.

MWPM does not have that problem: it matches on the *complete* graph over fired
detectors, where the cost of a pair is the length of the cheapest error chain
joining them, plus a boundary each detector can match to. This module precomputes
exactly that from the detector error model, once per circuit:

* ``pair_weight[i, j]``    cost of the cheapest error chain from detector i to j
* ``pair_parity[i, j]``    whether that chain flips the logical observable
* ``boundary_weight[i]``, ``boundary_parity[i]``   the same, to the boundary

Nothing here is decoded: no MWPM prediction reaches the network. The numbers are a
property of the circuit, not of the shot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import stim
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


@dataclass(frozen=True, slots=True)
class MatchingGraph:
    pair_weight: np.ndarray  # (D, D) float32
    pair_parity: np.ndarray  # (D, D) uint8
    boundary_weight: np.ndarray  # (D,) float32
    boundary_parity: np.ndarray  # (D,) uint8

    @property
    def num_detectors(self) -> int:
        return len(self.boundary_weight)


def _graphlike_edges(dem: stim.DetectorErrorModel) -> dict[tuple[int, int, int], float]:
    """(a, b, observable) -> probability, with b = num_detectors for the boundary."""
    boundary = dem.num_detectors
    probs: dict[tuple[int, int, int], float] = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        parts: list[tuple[list[int], int]] = [([], 0)]
        for t in inst.targets_copy():
            if t.is_separator():
                parts.append(([], 0))
            elif t.is_relative_detector_id():
                parts[-1][0].append(t.val)
            elif t.is_logical_observable_id():
                parts[-1] = (parts[-1][0], parts[-1][1] ^ 1)
        for dets, obs in parts:
            if len(dets) == 1:
                key = (dets[0], boundary, obs)
            elif len(dets) == 2:
                key = (min(dets), max(dets), obs)
            else:
                continue
            q = probs.get(key, 0.0)
            probs[key] = q + p - 2 * q * p
    return probs


def build_matching_graph(circuit: stim.Circuit) -> MatchingGraph:
    """All-pairs cheapest error chains and their effect on the observable.

    Parity is tracked by running Dijkstra on a doubled graph: node (d, s) means
    "at detector d having flipped the observable s times (mod 2)". The cheapest
    chain is whichever of (j, 0) and (j, 1) is closer to (i, 0). The boundary is a
    sink: chains may end there but never pass through it, because two chains that
    each end on the boundary are two separate matches.
    """
    dem = circuit.detector_error_model(decompose_errors=True)
    n = dem.num_detectors
    size = 2 * (n + 1)
    best: dict[tuple[int, int], float] = {}
    for (a, b, obs), p in _graphlike_edges(dem).items():
        w = max(math.log((1 - p) / p), 1e-6)
        for s in (0, 1):
            u, v = 2 * a + s, 2 * b + (s ^ obs)
            directed = [(u, v)] if b == n else [(u, v), (v, u)]
            for e in directed:
                if w < best.get(e, math.inf):
                    best[e] = w
    rows, cols = zip(*best)
    graph = csr_matrix((list(best.values()), (rows, cols)), shape=(size, size))
    dist = dijkstra(graph, directed=True, indices=np.arange(0, 2 * n, 2))
    even, odd = dist[:, 0::2], dist[:, 1::2]
    weight = np.minimum(even, odd)
    parity = (odd < even).astype(np.uint8)
    np.fill_diagonal(weight[:, :n], 0.0)
    np.fill_diagonal(parity[:, :n], 0)
    return MatchingGraph(
        pair_weight=weight[:, :n].astype(np.float32),
        pair_parity=parity[:, :n],
        boundary_weight=weight[:, n].astype(np.float32),
        boundary_parity=parity[:, n],
    )
