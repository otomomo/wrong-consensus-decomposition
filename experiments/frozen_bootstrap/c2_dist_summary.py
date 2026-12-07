#!/usr/bin/env python3
"""C2 frozen-bootstrap DISTRIBUTION SUMMARY (post-hoc, no MC).

Reads the 8 per-cell genuine fixed-pipeline FROZEN-q bootstrap replicates
(verify/c2_frozen_fixed/c2frozen_*_B500.json, B=500, n_sim=5000, seed 0) and
characterises the full bootstrap distribution of the per-case plurality share
phi = kappa_rival / kappa_emp, per cell:

  * point phi_hat (full test set, frozen q-hat)
  * canonical (results/kappa_rival_preference.json headline, for cross-ref)
  * mean / median / sd
  * quantiles q2.5 / q25 / q50 / q75 / q97.5  (percentile, matches the CI)
  * width = q97.5 - q2.5
  * P(phi* > phi_hat), P(phi* < phi_hat), P(phi* == phi_hat)
    -> the skew/asymmetry of the bootstrap distribution about the point.
    ~0.50 for a symmetric distribution; departure flags a skewed tail.
  * mean - median (a cheap skew indicator)

Cross-references the C3 finite-donor band (experiments/finite_donor/c3_recheck_fixed.json) to
report, per cell, the margin between the TOP of the bootstrap CI (q97.5) and
the BOTTOM of the finite-donor band (finite_band_lo). A positive margin means
the entire bootstrap distribution (up to its 97.5th percentile) stays below the
finite-donor band, i.e. the shared-bias/mechanical deficit is NOT a finite-
donor artifact even at the extreme of the CI. This is the per-cell quantified
version of the C2+C3 joint conclusion, and the load-bearing number behind the
nano/aime CI-width discussion.

Pure post-hoc: it reads already-committed replicates and does NO Monte Carlo,
so it is bit-reproducible and needs no server farm.

Output: experiments/frozen_bootstrap/c2_dist_summary.json (+ a compact markdown table on stdout).

Usage:
    python3 analysis/c2_dist_summary.py
    python3 analysis/c2_dist_summary.py --cell-dir verify/c2_frozen_fixed \
        --headline results/kappa_rival_preference.json \
        --c3 experiments/finite_donor/c3_recheck_fixed.json --out experiments/frozen_bootstrap/c2_dist_summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics

CELLS = [
    "gpt-4.1|aime|zero_shot",
    "gpt-4.1|gpqa_diamond|zero_shot",
    "gpt-4.1-mini|aime|chain_of_thought",
    "gpt-4.1-mini|aime|zero_shot",
    "gpt-4.1-mini|gpqa_diamond|chain_of_thought",
    "gpt-4.1-mini|gpqa_diamond|zero_shot",
    "gpt-4.1-nano|aime|zero_shot",
    "gpt-4.1-nano|gpqa_diamond|zero_shot",
]


def _quantile(x: list[float], pct: float) -> float:
    """Linear-interpolated quantile (matches numpy default / the CI)."""
    xs = sorted(x)
    if len(xs) == 1:
        return xs[0]
    idx = (len(xs) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(xs) - 1)
    frac = idx - lo
    return xs[lo] + (xs[hi] - xs[lo]) * frac


def _cell_file(cell_dir: str, cell: str) -> str:
    # gpt-4.1|aime|zero_shot -> c2frozen_gpt-4.1_aime_zero_shot_B500.json
    # (on-disk names keep the literal '.'; '|' becomes '_').
    return os.path.join(
        cell_dir,
        f"c2frozen_{cell.replace('|', '_')}_B500.json",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cell-dir", default="verify/c2_frozen_fixed")
    ap.add_argument("--headline", default="results/kappa_rival_preference.json")
    ap.add_argument("--c3", default="experiments/finite_donor/c3_recheck_fixed.json")
    ap.add_argument("--out", default="experiments/frozen_bootstrap/c2_dist_summary.json")
    args = ap.parse_args()

    # Cross-ref maps (headline phi + canonical; C3 finite-donor band lower edge).
    headline: dict[str, float] = {}
    try:
        with open(args.headline) as f:
            h = json.load(f)
        for row in h.get("cells", []):
            cell = row.get("cell") or (
                f"{row.get('model')}|{row.get('benchmark')}|{row.get('prompt')}"
            )
            # headline phi = per-case plurality share = kappa_rival_case/
            # kappa_empirical_subset (the "share_explained_mech" field).
            if cell and row.get("share_explained_mech") is not None:
                headline[cell] = row["share_explained_mech"]
    except FileNotFoundError:
        pass

    c3band: dict[str, float] = {}
    try:
        with open(args.c3) as f:
            c3 = json.load(f)
        for row in c3.get("cells", []):
            cell = row.get("cell")
            band = row.get("finite_band") or []
            if cell and band:
                c3band[cell] = band[0]
    except FileNotFoundError:
        pass

    out_cells = []
    for cell in CELLS:
        path = _cell_file(args.cell_dir, cell)
        if not os.path.exists(path):
            out_cells.append({"cell": cell, "error": f"missing {path}"})
            continue
        with open(path) as f:
            d = json.load(f)
        pe = d["point_estimate"]
        fb = d["frozen_bootstrap"]
        phis = list(fb["phis"])
        point = float(pe["phi"])

        mean = statistics.fmean(phis)
        sd = statistics.stdev(phis) if len(phis) > 1 else 0.0
        q = {
            "q2.5": _quantile(phis, 2.5),
            "q25": _quantile(phis, 25.0),
            "q50": _quantile(phis, 50.0),
            "q75": _quantile(phis, 75.0),
            "q97.5": _quantile(phis, 97.5),
        }
        p_above = sum(1 for v in phis if v > point) / len(phis)
        p_below = sum(1 for v in phis if v < point) / len(phis)
        p_eq = 1.0 - p_above - p_below

        rec = {
            "cell": cell,
            "point_phi_hat": point,
            "n_test": pe.get("n_test"),
            "n_valid": fb.get("n_valid"),
            "B": fb.get("B"),
            "n_chunks": fb.get("n_chunks"),
            "mean": mean,
            "median": q["q50"],
            "sd": sd,
            **q,
            "width_q97.5_minus_q2.5": q["q97.5"] - q["q2.5"],
            "mean_minus_median": mean - q["q50"],
            "p_phi_star_gt_point": p_above,
            "p_phi_star_lt_point": p_below,
            "p_phi_star_eq_point": p_eq,
            "phis_min": min(phis),
            "phis_max": max(phis),
        }
        # Cross-ref (non-fatal if absent).
        if cell in headline:
            rec["canonical_headline"] = headline[cell]
            rec["d_point_vs_canonical"] = point - headline[cell]
        if cell in c3band:
            rec["c3_finite_band_lo"] = c3band[cell]
            rec["margin_ci_hi_vs_band_lo"] = c3band[cell] - q["q97.5"]
            rec["margin_point_vs_band_lo"] = c3band[cell] - point
            rec["ci_entirely_below_band"] = q["q97.5"] < c3band[cell]
        out_cells.append(rec)

    all_below_band = all(
        r.get("ci_entirely_below_band") is True
        for r in out_cells
        if "ci_entirely_below_band" in r
    )
    out = {
        "schema_version": "1.0",
        "generated_by": "c2_dist_summary.py (post-hoc, no MC)",
        "purpose": (
            "Full frozen-q bootstrap distribution of phi per cell: point, mean/"
            "median/sd, quantiles, width, and P(phi* > point). Cross-referenced "
            "with the C3 finite-donor band to quantify, per cell, how far the "
            "top of the bootstrap CI stays below the band (the nano/aime "
            "CI-width discussion)."
        ),
        "inputs": {
            "cell_dir": args.cell_dir,
            "headline": args.headline,
            "c3": args.c3,
        },
        "n_cells": len(out_cells),
        "all_ci_entirely_below_finite_band": all_below_band,
        "cells": out_cells,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

    # Compact table.
    print("\n=== C2 frozen bootstrap distribution (B=500) ===")
    print(
        f"{'cell':42} {'point':>7} {'mean':>7} {'med':>7} {'sd':>7} "
        f"{'q2.5':>7} {'q97.5':>7} {'width':>7} {'P(>pt)':>7} {'bandlo':>7} {'mCI':>6}"
    )
    for r in out_cells:
        if "error" in r:
            print(f"{r['cell']:42}  {r['error']}")
            continue
        bandlo = r.get("c3_finite_band_lo", float("nan"))
        mci = r.get("margin_ci_hi_vs_band_lo", float("nan"))
        print(
            f"{r['cell']:42} {r['point_phi_hat']:7.4f} {r['mean']:7.4f} "
            f"{r['median']:7.4f} {r['sd']:7.4f} {r['q2.5']:7.4f} "
            f"{r['q97.5']:7.4f} {r['width_q97.5_minus_q2.5']:7.4f} "
            f"{r['p_phi_star_gt_point']:7.3f} {bandlo:7.4f} {mci:6.3f}"
        )


if __name__ == "__main__":
    main()
