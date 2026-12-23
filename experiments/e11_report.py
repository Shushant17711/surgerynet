"""Write results/BIT_FLIPS.md from results/e11_bit_flips.jsonl."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
IN_ORBIT = 1e-6  # flipped bits per bit per day, ordinary memory on the satellite Alsat-1 (see Sources)
AT_SEA_LEVEL = 692e-15 * 24  # the worst of AMD's measured block memories, 692 failures per 10^15 bit-hours
NAMES = {"none": "none", "fallback": "fallback to matching", "check": "range check", "full": "all three"}


def survives(share: np.ndarray, ok: np.ndarray, n: np.ndarray, level: float = 0.95) -> float:
    """The damage at which this share of copies still works (infinite if fewer than five copies ever failed).

    Fits works = exp(-(share / s) ** b) by maximum likelihood. b = 1 means one unlucky flip is
    enough; a larger b means many small hurts add up.
    """
    if (n - ok).sum() < 5:
        return np.inf
    s = np.logspace(-8, 1, 721)[:, None, None]
    b = np.linspace(0.5, 4, 71)[None, :, None]
    harm = (share / s) ** b
    like = (-ok * harm + (n - ok) * np.log(-np.expm1(-harm) + 1e-300)).sum(-1)
    i, j = np.unravel_index(like.argmax(), like.shape)
    return float(s[i, 0, 0] * (-np.log(level)) ** (1 / b[0, j, 0]))


def with_range(share: np.ndarray, ok: np.ndarray, n: np.ndarray, rng: np.random.Generator, tries: int = 400) -> tuple[float, float, float]:
    """The estimate and its 95% range, from copies redrawn at their observed success rates."""
    draws = np.sort([survives(share, rng.binomial(n, ok / n), n) for _ in range(tries)])
    return survives(share, ok, n), float(draws[int(0.025 * tries)]), float(draws[int(0.975 * tries) - 1])


def duration(share: float, per_day: float = IN_ORBIT) -> str:
    days = share / per_day
    if np.isinf(days):
        return "no limit found"
    for size, unit in ((365.25, "years"), (30.44, "months"), (1, "days")):
        if days >= 2 * size:
            return f"{days / size:,.0f} {unit}"
    return f"{24 * days:.0f} hours"


def half_gain(shares: list[float], error: list[float], healthy: float, correlated: float) -> float:
    """The damage at which half of the hybrid's lead over correlated matching is gone."""
    kept = np.minimum.accumulate([(correlated - e) / (correlated - healthy) for e in error])
    j = int(np.argmax(kept < 0.5))
    return float(np.exp(np.interp(0.5, [kept[j], kept[j - 1]], np.log([shares[j], shares[j - 1]]))))


def main() -> None:
    groups = defaultdict(list)
    for line in open(RESULTS / "e11_bit_flips.jsonl"):
        r = json.loads(line)
        groups[r["decoder"], r["kind"]].append(r)
    rng = np.random.default_rng(0)
    limits, tables, t, half, broken, copies, failed = [], [], {}, {}, {}, defaultdict(int), defaultdict(int)
    for (decoder, kind), rows in sorted(groups.items()):
        nets = list({r["net"]: r for r in rows}.values())
        healthy, mwpm, correlated = (float(np.mean([r[k] for r in nets])) for k in ("healthy", "mwpm", "correlated_mwpm"))
        bits = 32 * rows[0]["numbers"]
        ways = [w for w in NAMES if any(w in r for r in rows)]
        shares = sorted({r["share"] for r in rows})
        cells = {}
        for w in ways:
            for s in shares:
                here = [r[w] for r in rows if r["share"] == s and w in r]
                if here:
                    n = sum(c["copies"] for c in here)
                    cells[w, s] = (sum(round(c["works"] * c["copies"]) for c in here), n, sum(c["error"] * c["copies"] for c in here) / n)
            sh = [s for s in shares if (w, s) in cells]
            ok, n, error = (np.array([cells[w, s][i] for s in sh]) for i in range(3))
            t[decoder, kind, w] = est, lo, hi = with_range(np.array(sh), ok, n, rng)
            copies[decoder, w] += int(n.sum())
            failed[decoder, w] += int((n - ok).sum())
            if np.isinf(est):
                limits.append(f"| {decoder} | {kind} | {NAMES[w]} | more than {sh[-1] * bits:,.0f} | more than {duration(sh[-1])} | no limit found |")
            else:
                limits.append(f"| {decoder} | {kind} | {NAMES[w]} | {est * bits:,.0f} | {duration(est)} | {duration(lo)} to {duration(hi)} |")
            if decoder == "hybrid" and kind == "timelike" and w in ("fallback", "full"):
                half[w] = half_gain(sh, list(error), healthy, correlated)
            if w == "none":
                broken[decoder, kind] = error[-1]
        tables += [
            "",
            f"**{decoder.capitalize()}, {kind} errors.** {len(nets)} trained network{'s' if len(nets) > 1 else ''}, "
            f"{rows[0]['numbers']:,} numbers in memory. Undamaged LER {healthy:.4f}, MWPM {mwpm:.4f}, correlated MWPM "
            f"{correlated:.4f}.",
            "",
            "| Share of bits flipped | Flipped bits | " + " | ".join(NAMES[w] for w in ways) + " |",
            "|---" * (len(ways) + 2) + "|",
        ]
        for s in shares:
            row = [f"{cells[w, s][0] / cells[w, s][1]:.0%} ({cells[w, s][2]:.4f})" if (w, s) in cells else "" for w in ways]
            tables.append(f"| {100 * s:.5f}".rstrip("0").rstrip(".") + f"% | {s * bits:,.0f} | " + " | ".join(row) + " |")

    of = lambda *key: duration(t[key][0])
    out = [
        "# E11: flipped bits in the decoder's memory",
        "",
        "Generated by `experiments/e11_report.py` from `e11_bit_flips.jsonl`. LER is the logical error rate. All runs use "
        "k = 1 and p = 0.002.",
        "",
        "Radiation flips bits in memory. Here bits are flipped at random in every number a decoder keeps: its weights and, "
        "for the hybrid, the encoder's two lookup tables. The damaged decoder then decodes the same test shots. A damaged "
        "hybrid still works if it makes no more errors than plain MWPM. The original network (E7) is worse than MWPM to "
        "begin with, so it still works if its LER stays within 1.1 times its own undamaged LER.",
        "",
        "Three protections, all in `models/range_guard.py`:",
        "",
        "- **Range check:** a number larger than any its tensor held after training must have been hit, so it is set to zero.",
        "- **Safe copy:** the seven numbers that carry matching's vote are put back from a protected copy (hybrid only).",
        "- **Fallback to matching:** if the answer is not a number, or is larger than any healthy one, use correlated "
        "MWPM's answer (hybrid only).",
        "",
        "## Damage at which 1 in 20 copies has stopped working",
        "",
        "Time in orbit assumes that one bit in a million flips per day, as measured in one satellite's ordinary memory, "
        "and that nothing is reloaded or repaired in between. Other orbits and chips differ a lot, and every time below "
        "scales with that rate.",
        "",
        "| Decoder | Errors | Protection | Flipped bits | Time in orbit | 95% range |",
        "|---|---|---|---|---|---|",
        *limits,
        "",
        "## What this shows",
        "",
        "**Unprotected decoders break in about a day or less, silently.** One bad flip is enough. In a test of single "
        "flips on one hybrid (150 random weights for each of the sign and the top four exponent bits, 20 for each other "
        "bit), only the top exponent bit ever made it worse than MWPM, and it did so for 46% of the weights tried. It "
        "turns an ordinary weight into a number around 10^38. Most broken copies then return NaN, and because `NaN > 0` is "
        "false they answer \"no flip\" to every shot, without any error message. That is an LER of "
        f"{broken['hybrid', 'timelike']:.2f} on timelike and {broken['hybrid', 'spacelike']:.2f} on spacelike errors.",
        "",
        f"**The range check alone** takes the hybrid from {of('hybrid', 'timelike', 'none')} to "
        f"{of('hybrid', 'timelike', 'check')} (timelike) and from {of('hybrid', 'spacelike', 'none')} to "
        f"{of('hybrid', 'spacelike', 'check')} (spacelike), and the original network from "
        f"{of('original', 'timelike', 'none')} to {of('original', 'timelike', 'check')} (timelike) and from "
        f"{of('original', 'spacelike', 'none')} to {of('original', 'spacelike', 'check')} (spacelike).",
        "",
        f"**With all three, {failed['hybrid', 'full'] or 'none'} of the {copies['hybrid', 'full']:,} damaged hybrids "
        "failed**, up to 10% of all bits flipped. The safe copy is what makes the difference to the range check alone. In "
        "a separate run of 500 copies with 0.1% to 10% of bits flipped, 120 failed with the range check alone. Matching's "
        "vote had been hit in all 120, and putting its seven numbers back rescued every one, even without the fallback.",
        "",
        f"**The fallback alone nearly always prevents failure** ({failed['hybrid', 'fallback']} of "
        f"{copies['hybrid', 'fallback']:,} copies failed), **but it loses what the hybrid learned.** On timelike errors the "
        "hybrid starts out better than correlated MWPM. With the fallback alone, half of that lead is gone after "
        f"{duration(half['fallback'])}; with all three, after {duration(half['full'])}. On spacelike errors there is no "
        "lead to lose: the hybrid and correlated MWPM are level.",
        "",
        "**It is cheap.** Checking all 722,808 numbers takes 2.3 ms on one CPU core, about as long as decoding one shot, "
        "and only has to run now and then. About 100 numbers need protected storage: 91 limits and the 7 numbers of the "
        "vote.",
        "",
        "**On the ground this hardly matters for one decoder.** The worst of AMD's measured chip memories flips about "
        f"{round(IN_ORBIT / AT_SEA_LEVEL, -3):,.0f} times less often at sea level, so the unprotected hybrid would last "
        f"about {duration(t['hybrid', 'timelike', 'none'][0], AT_SEA_LEVEL)}. Error-correcting memory, where there is any, "
        "repairs single flips by itself.",
        "",
        "## Copies still working, and mean LER",
        *tables,
        "",
        "## Limits",
        "",
        "- One circuit size, one physical error rate and 32-bit floating-point weights. Networks stored as 8-bit integers "
        "have no exponent bits and would behave differently.",
        "- The two matching decoders inside the hybrid, the program, the incoming shots and the guard's own numbers are "
        "assumed undamaged.",
        "- The networks were trained again for this test, with the settings of E7 and E10, because their weights are not "
        "in the repository. Their LERs match the published ones.",
        "- The 95% ranges cover the random choice of damaged copies, not the spread between networks or the uncertainty in "
        "the flip rate, which matter more.",
        "- To save time, the hybrid's numbers come from a C version of the network, which is not in this repository. On "
        "250 damaged copies it gave the same 2,000 answers per copy as PyTorch. A smaller run of "
        "`experiments/e11_bit_flips.py`, which uses PyTorch alone, agreed with the table (one hybrid, 10 copies per "
        "level). LayerNorm on a GPU may overflow at a different point.",
        "- Flips are independent. In the satellite data about 80% of events hit a single bit; the rest hit several at once.",
        "",
        "## Sources",
        "",
        "- The range check is not new. Limiting values to their normal range goes back to at least Ranger (Chen, Li and "
        "Pattabiraman, DSN 2021, arXiv:2003.13874) and Geissler et al. (2021, arXiv:2108.07019). A short search found no "
        "earlier test of flipped bits in the memory of a neural decoder for quantum codes; that is not a full literature "
        "review.",
        "- Flip rate in orbit: Bentoutou and Djaifri, observations on board Alsat-1, IEEE Nuclear Science Symposium 2008.",
        "- Flip rate at sea level: AMD, Device Reliability Report UG116, real-time soft error rates (block memory, 11 to "
        "692 FIT/Mb).",
    ]
    (RESULTS / "BIT_FLIPS.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
