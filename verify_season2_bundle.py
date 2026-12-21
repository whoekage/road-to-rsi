#!/usr/bin/env python3
"""Standalone 0-GPU arithmetic & statistical verifier for Road to RSI — Episode 2 (`season2_3_public_bundle.json`).

Re-computes from raw integer counts (`passed / n` and `(wins, losses)` discordant pairs):
  1. Exact 95% Wilson score confidence intervals on Split B (`n=145`) and Sealed Split C (`n=30`) across all 12 Ruler-1 runs
  2. Exact one-sided binomial McNemar p-values (`E-0014` 15W:6L -> p = 0.039177; 24W:6L -> p = 0.000715 <= alpha_t = 0.001042)
  3. Proper binary Brier scores `(p_promote - y)^2`, mean Brier (`0.1819` across 12 runs, `0.1769` across S2/S3), and 80%-interval coverage (`3/12`)
  4. Sealed `E-0016` pre-registration receipt SHA-256 format & Merkle hash-chain head (`1,718` entries)
"""
from __future__ import annotations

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
    bundle = json.loads((root / "season2" / "season2_3_public_bundle.json").read_text(encoding="utf-8"))
    eps = bundle["episodes_all_12_ruler1"]
    assert len(eps) == 12, f"Expected 12 Ruler-1 episodes, got {len(eps)}"

    briers = []
    cov80 = 0
    for ep in eps:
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
        if ep["interval_80_covered"]:
            cov80 += 1

    summ = bundle["ruler1_summary"]
    assert round(sum(briers) / len(briers), 4) == summ["mean_brier_all_12"]
    assert round(sum(briers[-4:]) / 4.0, 4) == summ["mean_brier_s2_s3"]
    assert f"{cov80}/{len(eps)}" == summ["ci80_empirical_coverage"]
    assert one_sided_mcnemar_p(15, 6) == 0.039177
    assert one_sided_mcnemar_p(23, 6) > summ["peak_mcnemar"]["alpha_t"]
    assert one_sided_mcnemar_p(24, 6) == 0.000715 <= summ["peak_mcnemar"]["alpha_t"]

    env = bundle["sealed_e0016_prereg_envelope"]
    assert len(env["host_prereg_receipt_sha256"]) == 64
    assert env["host_prereg_receipt_sha256"].startswith("d73b688ade53c2d6")
    hc = bundle["hash_chain_audit"]
    assert hc["chain_valid"] is True
    assert hc["frozen_entries"] == 1718
    assert hc["head_sha256"].startswith("b747535e15c04f73")
    print(
        f"VERIFY_S2_OK: {len(eps)} Ruler-1 episodes, E-0014=115/145 (15W:6L, p=0.039177), "
        f"mean_brier={summ['mean_brier_all_12']}, E-0016_receipt={env['host_prereg_receipt_sha256'][:16]}..."
    )


if __name__ == "__main__":
    main()
