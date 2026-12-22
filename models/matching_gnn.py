"""A graph transformer over the matching graph (see data/matching_graph.py).

Every fired detector is a node, plus one global node; every pair is connected, and
the edge between two detectors carries what MWPM would use to match them: the cost
of the cheapest error chain and whether that chain flips the observable. Messages
along an edge are modulated by its features, so parity information can flow.

Works for any code size: a shot is a set of detectors, never a fixed-size array.
Plain PyTorch, dense padded batches, no torch_geometric.
"""

from __future__ import annotations

import numpy as np
import stim
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.matching_graph import MatchingGraph, build_matching_graph
from data.spacetime_labels import infer_detector_labels
from schema import PHASE_LABELS, REGION_LABELS, STABILIZER_TYPES

NODE_DIM = 3 + len(STABILIZER_TYPES) + len(REGION_LABELS) + len(PHASE_LABELS) + 3
EDGE_DIM = 9
PRIOR_DIM = 6


class ShotEncoder:
    """Turns raw detection events into padded node/edge tensors for one circuit."""

    def __init__(self, circuit: stim.Circuit, patch_dimension: float, graph: MatchingGraph | None = None):
        graph = graph or build_matching_graph(circuit)
        labels = infer_detector_labels(circuit)
        n = graph.num_detectors
        ts = [labels[d].t for d in range(n)]
        t0, rounds = min(ts), max(ts) - min(ts) + 1
        node = np.zeros((n, NODE_DIM), np.float32)
        xyz = np.zeros((n, 3), np.float32)
        for d in range(n):
            lab = labels[d]
            xyz[d] = lab.x / patch_dimension, lab.y / patch_dimension, (lab.t - t0) / rounds
            node[d, :3] = xyz[d]
            node[d, 3 + STABILIZER_TYPES.index(lab.stabilizer_type)] = 1
            node[d, 5 + REGION_LABELS.index(lab.region)] = 1
            node[d, 8 + PHASE_LABELS.index(lab.phase)] = 1
        # weights are log-odds; dividing by the typical single-edge weight makes them "chain lengths"
        unit = float(np.median(graph.boundary_weight[np.isfinite(graph.boundary_weight)]))
        bw = np.where(np.isfinite(graph.boundary_weight), graph.boundary_weight, 8 * unit) / unit
        bs = 1.0 - 2.0 * graph.boundary_parity
        node[:, 11], node[:, 12], node[:, 13] = bw, bs, bs * np.exp(-bw)

        w = np.where(np.isfinite(graph.pair_weight), graph.pair_weight, 8 * unit) / unit
        s = 1.0 - 2.0 * graph.pair_parity
        through = bw[:, None] + bw[None, :]  # cost of sending both to the boundary instead
        edge = np.stack(
            [
                w,
                s,
                np.exp(-w),
                s * np.exp(-w),
                (w < through).astype(np.float32),
                np.clip(through - w, -4, 4),
                s * bs[:, None] * bs[None, :],  # do pairing and boundary matching disagree on the observable?
                np.abs(xyz[:, None, 2] - xyz[None, :, 2]),
                np.hypot(xyz[:, None, 0] - xyz[None, :, 0], xyz[:, None, 1] - xyz[None, :, 1]),
            ],
            -1,
        ).astype(np.float32)
        self.node = torch.from_numpy(node)
        self.edge = torch.from_numpy(edge)
        self.num_detectors = n

    def to(self, device) -> "ShotEncoder":
        self.node, self.edge = self.node.to(device), self.edge.to(device)
        return self

    def __call__(self, detections: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(B, D) bool -> node (B, M, F), edge (B, M, M, E), mask (B, M), M = most fired in the batch."""
        det = np.asarray(detections, dtype=bool)
        counts = det.sum(1)
        m = max(int(counts.max(initial=0)), 1)
        idx = np.zeros((len(det), m), np.int64)
        mask = np.arange(m)[None, :] < counts[:, None]
        idx[mask] = np.nonzero(det)[1]
        idx_t = torch.from_numpy(idx).to(self.node.device)
        mask_t = torch.from_numpy(mask).to(self.node.device)
        node = self.node[idx_t] * mask_t[..., None]
        edge = self.edge[idx_t[:, :, None], idx_t[:, None, :]]
        return node, edge, mask_t


class MatchingPrior:
    """What two matching decoders say about a shot: their predictions and solution costs.

    Feeding this to the network turns it into a *hybrid*: it starts from matching's
    answer and learns when to overrule it. Results that use it are labelled "hybrid",
    never "GNN".
    """

    def __init__(self, circuit: stim.Circuit):
        import pymatching

        dem = circuit.detector_error_model(decompose_errors=True)
        self.plain = pymatching.Matching.from_detector_error_model(dem)
        self.correlated = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
        self.unit = float(np.median([e[2]["weight"] for e in self.plain.edges()]))

    def predictions(self, detections: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        plain = self.plain.decode_batch(detections)[:, 0].astype(bool)
        correlated = self.correlated.decode_batch(detections, enable_correlations=True)[:, 0].astype(bool)
        return plain, correlated

    def __call__(self, detections: np.ndarray) -> torch.Tensor:
        p, pw = self.plain.decode_batch(detections, return_weights=True)
        c, cw = self.correlated.decode_batch(detections, return_weights=True, enable_correlations=True)
        ps, cs = 2.0 * p[:, 0] - 1.0, 2.0 * c[:, 0] - 1.0
        pw, cw = pw / self.unit / 10, cw / self.unit / 10
        return torch.from_numpy(np.stack([cs, ps, cs * cw, ps * pw, cw, pw], 1).astype(np.float32))


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(2 * dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x, bias, gate, key_mask):
        b, m, d = x.shape
        h = self.heads
        q, k, v = self.qkv(self.n1(x)).view(b, m, 3, h, d // h).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / (d // h) ** 0.5 + bias
        att = att.masked_fill(~key_mask[:, None, None, :], float("-inf")).softmax(-1)
        plain = att @ v
        signed = (att * gate) @ v  # the edge's sign features steer this half: parity-aware messages
        y = torch.cat([plain, signed], -1).transpose(1, 2).reshape(b, m, 2 * d)
        x = x + self.out(y)
        return x + self.mlp(self.n2(x))


class MatchingGNN(nn.Module):
    def __init__(self, dim: int = 64, layers: int = 4, heads: int = 4, hybrid: bool = False):
        super().__init__()
        self.heads = heads
        self.hybrid = hybrid
        if hybrid:
            self.prior_embed = nn.Linear(PRIOR_DIM, dim)
            self.prior_logit = nn.Linear(PRIOR_DIM, 1)
        self.embed = nn.Sequential(nn.Linear(NODE_DIM, dim), nn.GELU(), nn.Linear(dim, dim))
        self.global_node = nn.Parameter(torch.zeros(dim))
        self.edge = nn.Sequential(nn.Linear(EDGE_DIM, 32), nn.GELU(), nn.Linear(32, 2 * heads * layers))
        self.global_edge = nn.Parameter(torch.zeros(2, 2 * heads * layers))
        self.blocks = nn.ModuleList(_Block(dim, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 1))
        if hybrid:  # start as "trust correlated matching", learn corrections from there
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.prior_logit.weight)
            with torch.no_grad():
                self.prior_logit.weight[0, 0] = 3.0

    def forward(self, node, edge, mask, prior=None):
        b, m = mask.shape
        g = self.global_node.expand(b, -1)
        if self.hybrid:
            g = g + self.prior_embed(prior)
        x = torch.cat([g[:, None], self.embed(node)], 1)
        key_mask = F.pad(mask, (1, 0), value=True)
        e = self.edge(edge)
        full = e.new_zeros(b, m + 1, m + 1, e.shape[-1])
        full[:, 1:, 1:] = e
        full[:, 0, :] = self.global_edge[0]
        full[:, 1:, 0] = self.global_edge[1]
        per_layer = full.view(b, m + 1, m + 1, len(self.blocks), 2, self.heads).permute(3, 4, 0, 5, 1, 2)
        for block, (bias, gate) in zip(self.blocks, per_layer):
            x = block(x, bias, torch.tanh(gate), key_mask)
        x = self.norm(x)
        pooled = (x[:, 1:] * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1) ** 0.5
        logit = self.head(torch.cat([x[:, 0], pooled], -1))
        if self.hybrid:
            logit = logit + self.prior_logit(prior)
        return logit.squeeze(-1)
