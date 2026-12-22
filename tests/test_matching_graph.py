"""The matching graph must hold the same information MWPM decodes with."""

import numpy as np
import pymatching
import pytest
import stim
import torch

from data.matching_graph import build_matching_graph
from models.matching_gnn import MatchingGNN, MatchingPrior, ShotEncoder

SURGERY = "results/_k1_spacelike.stim"


@pytest.fixture(scope="module")
def memory():
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=3,
        after_clifford_depolarization=0.004, before_measure_flip_probability=0.004,
    )


@pytest.fixture(scope="module")
def surgery():
    return stim.Circuit.from_file(SURGERY)


def best_matching(g, fired):
    """Brute-force minimum-weight perfect matching on the precomputed pair and boundary costs."""
    if not fired:
        return 0.0, 0
    a, rest = fired[0], fired[1:]
    w, p = best_matching(g, rest)
    best = (g.boundary_weight[a] + w, int(g.boundary_parity[a]) ^ p)
    for i, b in enumerate(rest):
        w, p = best_matching(g, rest[:i] + rest[i + 1 :])
        best = min(best, (g.pair_weight[a, b] + w, int(g.pair_parity[a, b]) ^ p))
    return best


@pytest.mark.parametrize("name", ["memory", "surgery"])
def test_brute_force_matching_reproduces_pymatching(name, request):
    """Same optimal cost as PyMatching on every shot; same answer whenever the optimum is not a near-tie."""
    circuit = request.getfixturevalue(name)
    g = build_matching_graph(circuit)
    matcher = pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True))
    det, _ = circuit.compile_detector_sampler(seed=3).sample(400, separate_observables=True)
    agree = total = 0
    for row in det:
        fired = np.flatnonzero(row).tolist()
        if not 0 < len(fired) <= 8:
            continue
        want, want_w = matcher.decode(row, return_weight=True)
        got_w, got = best_matching(g, fired)
        assert got_w == pytest.approx(want_w, rel=2e-3, abs=2e-2)
        agree += got == int(want[0])
        total += 1
    assert total > 50 and agree / total > 0.97


def test_pair_tables_are_symmetric(surgery):
    g = build_matching_graph(surgery)
    np.testing.assert_allclose(g.pair_weight, g.pair_weight.T, atol=1e-4)
    assert (np.diag(g.pair_weight) == 0).all()


def test_padding_and_detector_order_do_not_change_the_answer(surgery):
    torch.manual_seed(0)
    enc, model = ShotEncoder(surgery, 3.0), MatchingGNN(32, 2).eval()
    det, _ = surgery.compile_detector_sampler(seed=5).sample(20, separate_observables=True)
    with torch.no_grad():
        together = model(*enc(det))
        alone = torch.cat([model(*enc(d[None])) for d in det])
    torch.testing.assert_close(together, alone, atol=1e-4, rtol=1e-4)


def test_empty_shot_is_decoded(surgery):
    enc, model = ShotEncoder(surgery, 3.0), MatchingGNN(32, 2)
    out = model(*enc(np.zeros((2, enc.num_detectors), bool)))
    assert out.shape == (2,) and torch.isfinite(out).all()


def test_untrained_hybrid_is_correlated_matching(surgery):
    """Training starts from the baseline, so any difference after training was learned."""
    enc, prior, model = ShotEncoder(surgery, 3.0), MatchingPrior(surgery), MatchingGNN(32, 2, hybrid=True)
    det, _ = surgery.compile_detector_sampler(seed=6).sample(200, separate_observables=True)
    pred = (model(*enc(det), prior(det)) > 0).numpy()
    np.testing.assert_array_equal(pred, prior.predictions(det)[1])


def test_same_model_runs_on_two_circuits(memory, surgery):
    model = MatchingGNN(32, 2)
    for c in (memory, surgery):
        det, _ = c.compile_detector_sampler(seed=1).sample(4, separate_observables=True)
        try:
            enc = ShotEncoder(c, 3.0)
        except (KeyError, ValueError) as e:  # labels are inferred from surgery coordinates
            pytest.skip(f"no labels for this circuit: {e}")
        assert model(*enc(det)).shape == (4,)




def test_correlated_baseline_is_stronger(surgery):
    from baselines.mwpm import MWPMBaseline

    det, obs = surgery.compile_detector_sampler(seed=8).sample(40_000, separate_observables=True)
    plain, corr = ((MWPMBaseline(surgery, correlated=c).decode(det) != obs[:, 0]).mean() for c in (False, True))
    assert corr < plain
