"""The guard must leave a healthy decoder alone and undo the flips that matter."""

import numpy as np
import pytest
import stim
import torch

from models.matching_gnn import MatchingGNN, MatchingPrior, ShotEncoder
from models.range_guard import RangeGuard, trust_matching_if_broken

SURGERY = "results/_k1_spacelike.stim"


@pytest.fixture()
def decoder():
    torch.manual_seed(0)
    circuit = stim.Circuit.from_file(SURGERY)
    return ShotEncoder(circuit, 3.0), MatchingGNN(32, 2, hybrid=True).eval(), MatchingPrior(circuit), circuit


def flip(tensor, index, bit):
    tensor.numpy().reshape(-1).view(np.uint32)[index] ^= np.uint32(1 << bit)


def test_healthy_decoder_is_untouched(decoder):
    enc, model, _, _ = decoder
    before = [p.clone() for p in model.parameters()] + [enc.node.clone(), enc.edge.clone()]
    guard = RangeGuard(model, enc)
    assert guard.repair() == 0
    after = [*model.parameters(), enc.node, enc.edge]
    assert all(torch.equal(a, b) for a, b in zip(before, after))
    assert guard.size == sum(p.numel() for p in model.parameters()) + enc.node.numel() + enc.edge.numel()


@pytest.mark.parametrize("where", ["weight", "table"])
def test_top_exponent_flip_is_found_and_repaired(decoder, where):
    enc, model, _, _ = decoder
    guard = RangeGuard(model, enc)
    t = model.blocks[0].qkv.weight.data if where == "weight" else enc.edge
    flat = t.reshape(-1)
    # below 2 the flip multiplies by 2^128; from 2 up it divides, which is harmless and stays in range
    i = int(((flat.abs() > 0.05) & (flat.abs() < 1.9)).nonzero()[0])
    flip(t, i, 30)
    assert float(flat[i].abs()) > 1e30
    assert guard.repair() == 1
    assert float(t.reshape(-1)[i]) == 0.0


def test_not_a_number_counts_as_damage(decoder):
    enc, model, _, _ = decoder
    guard = RangeGuard(model, enc)
    model.norm.weight.data[0] = float("nan")
    assert guard.repair() == 1


def test_matchings_vote_is_put_back_exactly(decoder):
    """A changed vote stays in range, so only the safe copy can catch it."""
    enc, model, _, _ = decoder
    guard = RangeGuard(model, enc)
    flip(model.prior_logit.weight.data, 0, 30)  # 3.0 becomes almost nothing
    assert float(model.prior_logit.weight[0, 0]) < 1e-30
    assert RangeGuard(model, keep=()).repair() == 0
    assert guard.repair() == 1
    assert float(model.prior_logit.weight[0, 0]) == 3.0


def test_broken_answers_fall_back_to_matching(decoder):
    enc, model, prior, circuit = decoder
    det, _ = circuit.compile_detector_sampler(seed=4).sample(100, separate_observables=True)
    p = prior(det)
    logit = torch.full((100,), float("nan"))
    logit[:10] = 0.5
    out = trust_matching_if_broken(logit, p, limit=20.0)
    assert (out[:10] == 0.5).all()
    np.testing.assert_array_equal((out[10:] > 0).numpy(), prior.predictions(det)[1][10:])
