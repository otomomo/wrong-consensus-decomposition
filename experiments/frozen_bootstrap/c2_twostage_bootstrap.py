#!/usr/bin/env python3
"""C2 (R3-Q3a): two-stage bootstrap for the rival-null φ.

Motivating question: "Could the bootstrap re-estimate answer preferences and
case accuracy within each replicate, while retaining the case structure?"

Two-stage design:
  Outer:  resample CASES (with replacement), retaining case structure.
  Inner:  for each resampled case, resample RUNS (with replacement) from
          the original case. Re-compute LOO preference (q_hat) and case
          accuracy (p_hat) from the resampled runs. Re-run the MC
          simulation with the new q_hat and p_hat.

  donor=0 (only 1 wrong run in the case): the LOO leaves 0 donors.
    For the bootstrap, we resample the single wrong run with replacement
    (degenerate: always the same run). The LOO preference is then
    computed from the correct runs only (if any). If no correct runs,
    the case is excluded from this bootstrap replicate.

Report:
  - φ point estimate (same as committed)
  - 95% CI from the two-stage bootstrap
  - MC SE (separate from data-sampling uncertainty)

Usage:
  python analysis/c2_twostage_bootstrap.py \
      --input-cases data/raw/case_results_deid.parquet \
      --input-dist  data/raw/answer_distributions_deid.parquet \
      --output      verify/c2_bootstrap_smoke.json \
      --cell gpt-4.1-mini|aime|zero_shot \
      --B 100 --n-sim 10000 --seed 0
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import time

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from kappa_rival_preference import (  # noqa: E402
    iid_mc_plurality_pref,
    _C_for,
    _aggregate_labels,
    _subtract,
)

UP = "_UNPARSEABLE_"


def _winner_parseable(d):
    pool = {k: v for k, v in d.items() if k != UP and v > 0}
    if not pool:
        return None
    mx = max(pool.values())
    return min(k for k, v in pool.items() if v == mx)


def _compute_cell_phi(
    dsub: pd.DataFrame,
    c: float,
    K: int,
    n_sim: int,
    rng: np.random.Generator,
) -> dict:
    """Compute rival-null φ for a (possibly resampled) cell.

    dsub must have columns: case_id, student_id, answer_counts, ground_truth,
    A, C, K, majority_is_correct, benchmark.
    """
    dsub = dsub.copy()
    dsub["_correct"] = dsub["majority_is_correct"].astype(bool)
    dsub["_wrong"] = ~dsub["_correct"]

    wrong_per_case = dsub.groupby("case_id")["_wrong"].sum()
    n_runs_per_case = dsub.groupby("case_id").size()
    case_A_sum = dsub.groupby("case_id")["A"].sum()

    usable = []
    for case_id, nw in wrong_per_case.items():
        if nw < 1 or n_runs_per_case[case_id] < 2:
            continue
        for sid in dsub.loc[
            (dsub["case_id"] == case_id) & dsub["_wrong"], "student_id"
        ]:
            usable.append((case_id, sid))

    if not usable:
        return {"phi": np.nan, "k_rival": np.nan, "k_emp": np.nan,
                "n_test": 0, "n_draw": 0, "mc_se": np.nan}

    cell_agg = _aggregate_labels(dsub["answer_counts"])
    case_agg = {}
    for cid, grp in dsub.groupby("case_id"):
        case_agg[cid] = _aggregate_labels(grp["answer_counts"])
    parsed_cache = {}

    p_all = float(dsub["A"].mean())
    denom = (1.0 - p_all) / (c - 1)

    kappa_draws = []
    mc_vars = []
    test_alphas = []

    for cid, sid in usable:
        case_rows = dsub[dsub["case_id"] == cid]
        n_case = int(n_runs_per_case[cid])
        gt = str(case_rows.loc[case_rows["student_id"] == sid, "ground_truth"].iloc[0])
        test = case_rows[case_rows["student_id"] == sid]
        A_test = float(test["A"].iloc[0])
        p_lopo = float(np.clip(
            (case_A_sum[cid] - A_test) / (n_case - 1), 1e-6, 1.0 - 1e-6))

        tc = parsed_cache.get((cid, sid))
        if tc is None:
            tc = ast.literal_eval(test["answer_counts"].iloc[0]) \
                if isinstance(test["answer_counts"].iloc[0], str) \
                else test["answer_counts"].iloc[0]
            parsed_cache[(cid, sid)] = tc
        q_case = _subtract(case_agg[cid], tc, gt)
        if not q_case:
            continue
        test_alphas.append(float(test["C"].iloc[0]))

        mc = iid_mc_plurality_pref(
            p_lopo, int(c), K, n_sim, q_case, gt, rng, tie_break="argmin")
        e_w = mc["E_alpha_given_wrong"]
        if np.isfinite(e_w) and mc["n_wrong"] > 0:
            kappa_draws.append(e_w)
            mc_vars.append(float(mc["mc_se"]) ** 2)

    if not kappa_draws:
        return {"phi": np.nan, "k_rival": np.nan, "k_emp": np.nan,
                "n_test": len(test_alphas), "n_draw": 0, "mc_se": np.nan}

    k_rival = float(np.mean(kappa_draws)) / denom
    k_emp = float(np.mean(test_alphas)) / denom if test_alphas else np.nan
    phi = k_rival / k_emp if (np.isfinite(k_rival) and np.isfinite(k_emp)
                              and k_emp > 0) else np.nan
    mc_se = float(np.sqrt(np.mean(mc_vars) / max(len(mc_vars), 1))) / denom \
        if mc_vars else np.nan

    return {
        "phi": phi, "k_rival": k_rival, "k_emp": k_emp,
        "n_test": len(test_alphas), "n_draw": len(kappa_draws),
        "mc_se": mc_se,
    }


def _bootstrap_one_replicate(
    cell_cases: dict,
    c: float,
    K: int,
    n_sim: int,
    rng: np.random.Generator,
) -> float:
    """One two-stage bootstrap replicate.

    cell_cases: dict mapping case_id -> list of row dicts (the original runs).
    """
    case_ids = list(cell_cases.keys())
    n_cases = len(case_ids)
    if n_cases == 0:
        return np.nan

    # Outer: resample cases with replacement
    boot_case_ids = rng.choice(case_ids, size=n_cases, replace=True)

    # Inner: for each resampled case, resample runs with replacement
    boot_rows = []
    seen = {}
    for bci, cid in enumerate(boot_case_ids):
        if cid not in seen:
            seen[cid] = f"BC_{len(seen)}"
        new_cid = seen[cid]
        rows = cell_cases[cid]
        n_runs = len(rows)
        idx = rng.integers(0, n_runs, size=n_runs)
        for i in idx:
            r = dict(rows[i])
            r["case_id"] = new_cid
            r["student_id"] = f"S_{bci}_{i}"
            boot_rows.append(r)

    if not boot_rows:
        return np.nan

    boot_df = pd.DataFrame(boot_rows)

    result = _compute_cell_phi(boot_df, c, K, n_sim, rng)
    return result["phi"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-cases", required=True)
    ap.add_argument("--input-dist", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--cell", required=True,
                    help="cell key: model|benchmark|prompt")
    ap.add_argument("--B", type=int, default=100)
    ap.add_argument("--n-sim", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    rng_point = np.random.default_rng(args.seed)

    case = pd.read_parquet(args.input_cases)
    dist = pd.read_parquet(args.input_dist)
    mp = case.drop_duplicates(
        ["axis", "condition", "model", "prompt"])[
        ["axis", "condition", "model", "prompt"]]
    dist = dist.merge(mp, on=["axis", "condition"], how="left")
    dist["cell"] = dist["model"] + "|" + dist["benchmark"] + "|" + dist["prompt"]

    dsub = dist[dist["cell"] == args.cell].reset_index(drop=True)
    if dsub.empty:
        print(f"ERROR: cell {args.cell} not found")
        sys.exit(1)

    benchmark = dsub["benchmark"].iloc[0]
    K = int(dsub["K"].iloc[0])
    cfg = argparse.Namespace(c_fixed=None, c_gpqa=4,
                            aime_c_mode="mean_distinct", aime_c_fixed=None)
    c = _C_for(None, benchmark, dsub, cfg)
    if c <= 1:
        c = 2.0

    print(f"Cell: {args.cell}")
    print(f"  C={c:.2f}  K={K}  n_runs={len(dsub)}  n_cases={dsub['case_id'].nunique()}")
    print(f"  B={args.B}  n_sim={args.n_sim}  seed={args.seed}")

    # Point estimate
    t0 = time.time()
    point = _compute_cell_phi(dsub, c, K, args.n_sim, rng_point)
    t_point = time.time() - t0
    print(f"  Point: φ={point['phi']:.4f}  k_rival={point['k_rival']:.4f}  "
          f"k_emp={point['k_emp']:.4f}  n_test={point['n_test']}  "
          f"mc_se={point['mc_se']:.5f}  ({t_point:.1f}s)")

    # Build case->rows mapping for bootstrap
    cell_cases = {}
    for cid, grp in dsub.groupby("case_id"):
        cell_cases[cid] = grp.to_dict("records")

    # Bootstrap
    t0 = time.time()
    boot_phis = []
    for b in range(args.B):
        phi_b = _bootstrap_one_replicate(
            cell_cases, c, K, args.n_sim, rng)
        boot_phis.append(phi_b)
        if (b + 1) % 10 == 0:
            elapsed = time.time() - t0
            rate = (b + 1) / elapsed
            eta = (args.B - b - 1) / rate if rate > 0 else 0
            valid = sum(1 for x in boot_phis if np.isfinite(x))
            print(f"  B={b+1}/{args.B}  valid={valid}  "
                  f"rate={rate:.1f}/s  ETA={eta:.0f}s")

    t_boot = time.time() - t0
    boot_phis = np.array(boot_phis)
    valid = boot_phis[np.isfinite(boot_phis)]
    if len(valid) < 10:
        print("  WARNING: too few valid bootstrap replicates")
    boot_lo = float(np.percentile(valid, 2.5)) if len(valid) > 0 else np.nan
    boot_hi = float(np.percentile(valid, 97.5)) if len(valid) > 0 else np.nan
    boot_se = float(np.std(valid, ddof=1)) if len(valid) > 1 else np.nan

    # MC SE (from point estimate)
    mc_se = point.get("mc_se", np.nan)

    out = {
        "schema_version": "1.0",
        "generated": "2026-11-03",
        "cell": args.cell,
        "null": "rival (LOO per-case preference)",
        "args": {k: v for k, v in vars(args).items()},
        "point_estimate": {
            "phi": round(point["phi"], 6) if np.isfinite(point["phi"]) else None,
            "k_rival": round(point["k_rival"], 6) if np.isfinite(point["k_rival"]) else None,
            "k_emp": round(point["k_emp"], 6) if np.isfinite(point["k_emp"]) else None,
            "n_test": point["n_test"],
            "n_draw": point["n_draw"],
            "mc_se": round(mc_se, 6) if np.isfinite(mc_se) else None,
        },
        "bootstrap": {
            "B": args.B,
            "n_valid": int(np.sum(np.isfinite(boot_phis))),
            "phi_lo_2.5": round(boot_lo, 6) if np.isfinite(boot_lo) else None,
            "phi_hi_97.5": round(boot_hi, 6) if np.isfinite(boot_hi) else None,
            "boot_se": round(boot_se, 6) if np.isfinite(boot_se) else None,
        },
        "decomposition": {
            "mc_se": round(mc_se, 6) if np.isfinite(mc_se) else None,
            "boot_se_data_sampling": round(boot_se, 6) if np.isfinite(boot_se) else None,
            "note": (
                "mc_se = Monte Carlo error (fixed data, finite n_sim). "
                "boot_se_data_sampling = data sampling uncertainty "
                "(case + run resampling). These are independent sources "
                "of uncertainty. The total CI width should account for both."
            ),
        },
        "timing": {
            "point_s": round(t_point, 2),
            "bootstrap_s": round(t_boot, 2),
            "total_s": round(t_point + t_boot, 2),
            "per_iter_s": round(t_boot / max(args.B, 1), 2),
        },
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Bootstrap CI: [{boot_lo:.4f}, {boot_hi:.4f}]  SE={boot_se:.5f}")
    print(f"  MC SE: {mc_se:.5f}")
    print(f"  Total time: {t_point + t_boot:.1f}s ({t_boot/args.B:.2f}s/iter)")
    print(f"  Written: {args.output}")


if __name__ == "__main__":
    main()
