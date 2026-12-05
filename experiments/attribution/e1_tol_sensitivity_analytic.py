#!/usr/bin/env python3
"""Analytic bound: how sensitive is the E1 tolerance to the subsampling model?

The subsampling model (multinomial vs without-replacement) only changes
SD_sub (the subsample replicate SD of phi). It does NOT change boot_SE (frozen)
or the point prediction (both models are unbiased in the expected tally).

tol = 1.96 * sqrt(boot_SE^2 + SD_sub^2)

So the whole subsampling-model effect on the band flows through SD_sub. This
script bounds that: for a range of plausible SD_sub changes (covering the
finite-population-correction bound sqrt(FPC)=0.606 and beyond), how much does
tol move? Because boot_SE dominates the sqrt in all four E1 cells, the answer
is expected to be small. This is the rigorous, linearity-free part of the
Branch-B sensitivity; the MC (>=20 reps) only needs to confirm the actual
SD_hyper/SD_multi ratio sits inside the range covered here.

Inputs are the FROZEN E1 prereg v2.2 per-cell (boot_SE, SD_sub, pred, tol).
No Monte Carlo; pure arithmetic on committed prereg numbers.

Output: experiments/attribution/e1_tol_sensitivity_analytic.json (+ stdout table).

Usage:
    python3 analysis/e1_tol_sensitivity_analytic.py
"""
from __future__ import annotations

import json
import os

# FROZEN from verify/E1_preregistration_v2.2.md (boot_SE, SD_sub, pred, tol).
CELLS = [
    # cell, boot_SE, SD_sub(multinomial), pred, tol(stated)
    ("gpt-4.1|aime|zero_shot", 0.027511, 0.005149, 0.7892, 0.0549),
    ("gpt-4.1|gpqa_diamond|zero_shot", 0.015435, 0.006672, 0.9425, 0.0330),
    ("gpt-4.1-mini|aime|zero_shot", 0.015247, 0.003639, 0.6155, 0.0307),
    ("gpt-4.1-mini|gpqa_diamond|zero_shot", 0.009451, 0.004317, 0.8132, 0.0204),
]

K, Kp = 50, 32
FPC = (K - Kp) / (K - 1)          # 18/49 = 0.3673
SD_RATIO_FPC = FPC ** 0.5         # 0.6061  (linear-stat bound on SD_hyper/SD_multi)
K_SCALE = Kp / K                  # 0.64 sampling ratio (variance-scale reference)

# Range of SD_sub multipliers to bound: covers the FPC-bound (0.606), the
# sampling-ratio (0.64), and a conservative wider band [0.5, 1.2].
SD_FACTORS = [0.50, 0.6061, 0.64, 1.0, 1.2]


def tol_of(boot_se: float, sd_sub: float) -> float:
    return 1.96 * (boot_se ** 2 + sd_sub ** 2) ** 0.5


def main() -> None:
    rows = []
    for cell, boot_se, sd_sub, pred, tol_stated in CELLS:
        base = tol_of(boot_se, sd_sub)
        # SD_sub's share of the variance under the current (multinomial) SD_sub.
        sd_share = sd_sub ** 2 / (boot_se ** 2 + sd_sub ** 2)
        # d(tol)/d(SD_sub) at the current point.
        d_tol_d_sd = 1.96 * sd_sub / (boot_se ** 2 + sd_sub ** 2) ** 0.5
        scen = []
        for f in SD_FACTORS:
            t = tol_of(boot_se, sd_sub * f)
            scen.append({
                "sd_factor": round(f, 4),
                "sd_sub": round(sd_sub * f, 6),
                "tol": round(t, 6),
                "delta_tol_vs_current": round(t - base, 6),
                "pct_delta_tol": round(100.0 * (t - base) / base, 3),
            })
        # Worst-case tol move over the covered factor range.
        dts = [s["pct_delta_tol"] for s in scen]
        rows.append({
            "cell": cell,
            "boot_SE": boot_se,
            "SD_sub_multinomial": sd_sub,
            "pred": pred,
            "tol_stated": tol_stated,
            "tol_recomputed": round(base, 6),
            "SD_sub_share_of_tol_var": round(sd_share, 4),
            "d_tol_d_SD_sub": round(d_tol_d_sd, 5),
            "FPC_bound_SD_ratio": round(SD_RATIO_FPC, 4),
            "max_abs_pct_tol_change_over_range": round(max(abs(x) for x in dts), 3),
            "band_half_width_current": round(base, 6),
            "scenarios": scen,
        })

    out = {
        "schema_version": "1.0",
        "generated_by": "e1_tol_sensitivity_analytic.py (no MC)",
        "purpose": (
            "Bound the E1 tolerance's sensitivity to the subsampling model. "
            "The model only changes SD_sub; boot_SE (frozen) and the point "
            "prediction (unbiased in the expected tally under both models) are "
            "unchanged. Since boot_SE dominates tol in all four cells, a "
            "finite-population-correction change in SD_sub moves tol only "
            "slightly. Linearity-free bound; the MC confirms the actual ratio."
        ),
        "K": K,
        "K_prime": Kp,
        "FPC": round(FPC, 5),
        "SD_ratio_FPC_bound": round(SD_RATIO_FPC, 5),
        "cells": rows,
        "conclusion": (
            "The subsampling-model choice (multinomial vs without-replacement) "
            "can move the E1 tolerance by at most a few percent (boot_SE "
            "dominates tol), so the K-explained / protocol-effect verdict is "
            "robust to the model unless a cell's phi_E1 sits within that "
            "percent of a band edge (check when the student's phi_E1 arrives)."
        ),
    }
    os.makedirs("verify", exist_ok=True)
    with open("experiments/attribution/e1_tol_sensitivity_analytic.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print("\n=== E1 tol sensitivity to subsampling model (analytic, no MC) ===")
    print(f"FPC={FPC:.4f}  SD_ratio_FPC_bound={SD_RATIO_FPC:.4f}")
    print(f"{'cell':40} {'bootSE':>8} {'SDsub':>8} {'tol':>8} "
          f"{'SDshare':>8} {'maxΔtol%':>9}")
    for r in rows:
        print(f"{r['cell']:40} {r['boot_SE']:8.5f} {r['SD_sub_multinomial']:8.6f} "
              f"{r['tol_recomputed']:8.4f} {r['SD_sub_share_of_tol_var']*100:7.1f}% "
              f"{r['max_abs_pct_tol_change_over_range']:8.2f}%")


if __name__ == "__main__":
    main()
