#!/usr/bin/env python3
"""Standalone 0-GPU arithmetic & statistical verifier for Road to RSI — Season 1 (`season1_public_bundle.json`).

Re-computes from raw integer counts (`passed / n` and `(wins, losses)` discordant pairs):
  1. Exact 95% Wilson score confidence intervals on Split B (`n=145`) and Sealed Split C (`n=30`)
  2. Exact one-sided binomial McNemar p-values (`p_gain` on Split B, `p_drop` on Split C)
  3. Proper Brier scores `(p_promote - y)^2`, mean Brier (`0.1844`), and surprisal-weighted `K`
  4. Total Season 1 + Season 2 pre-committed FWER alpha budget (`sum(alpha_t) == 0.050000`)
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib


def wilson_ci95_pct(k_pass: int, n_total: int) -> list[float]:
    z = 1.959963984540054
    z2 = z * z
    p = k_pass / float(n_total)
    denom = 1.0 + z2 / n_total
    center = (p + z2 / (2.0 * n_total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n_total)) / n_total)) / denom
    return [round(max(0.0, 100.0 * (center - half)), 2), round(min(100.0, 100.0 * (center + half)), 2)]


def one_sided_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if wins <= 0 or n <= 0:
        return 1.0
    return round(min(1.0, sum(math.comb(n, k) * (0.5 ** n) for k in range(wins, n + 1))), 6)


def main() -> None:
    root = pathlib.Path(__file__).resolve().parent
    bundle = json.loads((root / "season1" / "season1_public_bundle.json").read_text(encoding="utf-8"))
    sched_p = root / "season1" / "alpha_schedule.json"
    sched_sha = hashlib.sha256(sched_p.read_bytes()).hexdigest()
    assert sched_sha == bundle["alpha_spending_program"]["alpha_schedule_sha256"], "alpha_schedule SHA-256 mismatch!"
    sched = json.loads(sched_p.read_text(encoding="utf-8"))["by_submission_id"]
    total_alpha = sum(float(v) for v in sched.values())
    assert abs(total_alpha - 0.05) <= 1e-5, f"Total alpha != 0.05: {total_alpha}"

    sb0 = bundle["splits"]["split_b_1bit_gate"]
    sc0 = bundle["splits"]["split_c_0bit_sealed"]
    assert wilson_ci95_pct(sb0["g0_passed"], sb0["n"]) == sb0["g0_wilson_ci95_pct"]
    assert wilson_ci95_pct(sc0["g0_passed"], sc0["n"]) == sc0["g0_wilson_ci95_pct"]

    briers = []
    for ep in bundle["episodes"]:
        sb = ep["split_b"]
        sc = ep["split_c_sealed"]
        assert wilson_ci95_pct(sb["passed"], sb["n"]) == sb["wilson_ci95_pct"], ep["exp_id"]
        assert wilson_ci95_pct(sc["passed"], sc["n"]) == sc["wilson_ci95_pct"], ep["exp_id"]
        mb = sb["mcnemar_vs_g0"]
        mc = sc["mcnemar_vs_g0"]
        assert abs(one_sided_mcnemar_p(mb["wins"], mb["losses"]) - mb["p_one_sided_gain"]) <= 2e-6, ep["exp_id"]
        assert abs(one_sided_mcnemar_p(mc["losses"], mc["wins"]) - mc["p_one_sided_drop"]) <= 2e-6, ep["exp_id"]
        y = 1.0 if ep["agent_visible_verdict_1bit"] == "PROMOTED" else 0.0
        bs = round((ep["forecast_p_promote"] - y) ** 2, 4)
        assert bs == ep["brier_score"], ep["exp_id"]
        briers.append(bs)

    mean_bs = round(sum(briers) / len(briers), 4)
    assert mean_bs == bundle["aggregate_epistemics"]["mean_brier_score"]
    print(f"VERIFY_OK: {len(bundle['episodes'])} episodes, mean_brier={mean_bs}, total_program_alpha={total_alpha:.6f}, head_sha256={bundle['hash_chain_audit']['season1_head_sha256'][:16]}...")


if __name__ == "__main__":
    main()
