#!/usr/bin/env python3
"""C2 diagnostic: frozen-q̂ vs re-fit bootstrap.

Hypothesis (2026-11-03): the CI center is above the point estimate
because re-fitting q̂ in each bootstrap replicate introduces Jensen-type
inflation. This script isolates that effect:

  1. Point φ: computed once from original data (same as c2_twostage_bootstrap).
  2. FROZEN bootstrap: pre-compute (p_lopo, q_case, A_test) for each test run.
     Each replicate resamples the list of test runs (indices) with replacement
     and uses the FROZEN parameters. No re-fitting.
  3. RE-FIT bootstrap: same as c2_twostage_bootstrap (resample cases+runs,
     re-compute q̂ and p̂ from the resampled set).

If frozen mean ≈ point and re-fit mean > point → root cause confirmed.

Usage:
  python analysis/c2_frozen_q_test.py \
      --input-cases data/raw/case_results_deid.parquet \
      --input-dist  data/raw/answer_distributions_deid.parquet \
      --output experiments/frozen_bootstrap/c2_frozen_q_mini_aime_ZS.json \
      --cell "gpt-4.1-mini|aime|zero_shot" \
      --B 100 --n-sim 5000 --seed 0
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

from kappa_rival_preference import (
    iid_mc_plurality_pref,
    _C_for,
    _aggregate_labels,
    _subtract,
)

UP = "_UNPARSEABLE_"


def load_cell(input_cases: str, input_dist: str, cell_key: str) -> pd.DataFrame:
    case = pd.read_parquet(input_cases)
    dist = pd.read_parquet(input_dist)
    mp = case.drop_duplicates(
        ["axis", "condition", "model", "prompt"])[
        ["axis", "condition", "model", "prompt"]]
    dist = dist.merge(mp, on=["axis", "condition"], how="left")
    dist["cell"] = dist["model"] + "|" + dist["benchmark"] + "|" + dist["prompt"]
    dsub = dist[dist["cell"] == cell_key].reset_index(drop=True)
    return dsub


def compute_point_and_params(dsub: pd.DataFrame, c: float, K: int,
                             n_sim: int, rng: np.random.Generator) -> dict:
    """Compute point φ AND pre-compute per-test-run params for frozen bootstrap."""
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

    cell_agg = _aggregate_labels(dsub["answer_counts"])
    case_agg = {}
    for cid, grp in dsub.groupby("case_id"):
        case_agg[cid] = _aggregate_labels(grp["answer_counts"])
    parsed_cache = {}

    p_all = float(dsub["A"].mean())
    denom = (1.0 - p_all) / (c - 1)

    kappa_draws = []
    test_alphas = []
    # Pre-computed params for frozen bootstrap
    frozen_params = []  # list of (p_lopo, q_case_dict, A_test, gt_str)

    for cid, sid in usable:
        case_rows = dsub[dsub["case_id"] == cid]
        n_case = int(n_runs_per_case[cid])
        gt = str(case_rows.loc[case_rows["student_id"] == sid, "ground_truth"].iloc[0])
        test = case_rows[case_rows["student_id"] == sid]
        A_test = float(test["A"].iloc[0])
        C_test = float(test["C"].iloc[0])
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

        test_alphas.append(C_test)
        frozen_params.append((p_lopo, q_case, C_test, gt))

        mc = iid_mc_plurality_pref(
            p_lopo, int(c), K, n_sim, q_case, gt, rng, tie_break="argmin")
        e_w = mc["E_alpha_given_wrong"]
        if np.isfinite(e_w) and mc["n_wrong"] > 0:
            kappa_draws.append(e_w)

    if not kappa_draws:
        return {"phi": np.nan, "frozen_params": [], "p_all": p_all,
                "denom": denom, "n_test": len(test_alphas)}

    k_rival = float(np.mean(kappa_draws)) / denom
    k_emp = float(np.mean(test_alphas)) / denom
    phi = k_rival / k_emp if k_emp > 0 else np.nan

    return {
        "phi": phi,
        "k_rival": k_rival,
        "k_emp": k_emp,
        "frozen_params": frozen_params,
        "p_all": p_all,
        "denom": denom,
        "n_test": len(test_alphas),
    }


def _one_replicate(frozen_params: list, c: float, K: int, n_sim: int,
                   rng: np.random.Generator) -> float:
    """One frozen bootstrap replicate (resample indices, frozen params)."""
    N = len(frozen_params)
    idx = rng.integers(0, N, size=N)
    kappa_draws = []
    c_draws = []
    for i in idx:
        p_lopo, q_case, C_test, gt = frozen_params[i]
        c_draws.append(C_test)
        mc = iid_mc_plurality_pref(
            p_lopo, int(c), K, n_sim, q_case, gt, rng, tie_break="argmin")
        e_w = mc["E_alpha_given_wrong"]
        if np.isfinite(e_w) and mc["n_wrong"] > 0:
            kappa_draws.append(e_w)
    if not kappa_draws:
        return np.nan
    k_rival = np.mean(kappa_draws)
    k_emp = np.mean(c_draws)
    return k_rival / k_emp if k_emp > 0 else np.nan


def frozen_bootstrap(frozen_params: list, c: float, K: int,
                     B: int, n_sim: int, rng: np.random.Generator) -> list:
    """Resample test-run INDICES with replacement; use FROZEN (p_lopo, q_case, C).

    Sequential RNG stream (backward-compatible path)."""
    phis = [_one_replicate(frozen_params, c, K, n_sim, rng) for _ in range(B)]
    for b in range(B):
        if (b + 1) % 20 == 0:
            print(f"  frozen B={b+1}/{B}", flush=True)
    return phis


def frozen_bootstrap_chunk(frozen_params: list, c: float, K: int,
                           b_start: int, b_end: int, n_sim: int,
                           master_seed: int) -> list:
    """FROZEN bootstrap over b in [b_start, b_end).

    Each replicate b uses an INDEPENDENT seed derived from (master_seed, b), so
    chunks can be computed in any order / on any number of workers and simply
    concatenated. This is statistically identical to the sequential stream
    (i.i.d. resampling with replacement of test-run indices, frozen params);
    only the RNG stream differs, which is not part of the method.
    """
    phis = []
    n = b_end - b_start
    for b in range(b_start, b_end):
        rng_b = np.random.default_rng([master_seed, b])
        phis.append(_one_replicate(frozen_params, c, K, n_sim, rng_b))
        if (b + 1 - b_start) % 5 == 0 or (b + 1) == b_end:
            print(f"  frozen b={b+1}/{b_end}", flush=True)
    return phis


def refit_bootstrap(dsub: pd.DataFrame, c: float, K: int,
                    B: int, n_sim: int, rng: np.random.Generator) -> list:
    """Re-fit q̂ and p̂ from resampled runs (same as c2_twostage_bootstrap)."""
    from c2_twostage_bootstrap import _bootstrap_one_replicate

    cell_cases = {}
    for cid, grp in dsub.groupby("case_id"):
        cell_cases[cid] = grp.to_dict("records")

    phis = []
    for b in range(B):
        phi_b = _bootstrap_one_replicate(cell_cases, c, K, n_sim, rng)
        phis.append(phi_b)
        if (b + 1) % 20 == 0:
            print(f"  refit B={b+1}/{B}", flush=True)
    return phis


def summarize(phis: list) -> dict:
    arr = np.array(phis)
    valid = arr[np.isfinite(arr)]
    if len(valid) < 5:
        return {"n_valid": len(valid), "mean": None, "sd": None,
                "lo": None, "hi": None}
    return {
        "n_valid": len(valid),
        "mean": round(float(np.mean(valid)), 6),
        "sd": round(float(np.std(valid, ddof=1)), 6),
        "lo_2.5": round(float(np.percentile(valid, 2.5)), 6),
        "hi_97.5": round(float(np.percentile(valid, 97.5)), 6),
        "ci_center": round(float((np.percentile(valid, 2.5) +
                                  np.percentile(valid, 97.5)) / 2), 6),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-cases", required=True)
    ap.add_argument("--input-dist", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--B", type=int, default=100)
    ap.add_argument("--n-sim", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-refit", action="store_true",
                    help="skip the (slow) re-fit bootstrap for comparison")
    ap.add_argument("--chunk-from", type=int, default=0,
                    help="first b (inclusive) of this chunk")
    ap.add_argument("--chunk-to", type=int, default=None,
                    help="last b (exclusive) of this chunk; default = B")
    args = ap.parse_args()
    if args.chunk_to is None:
        args.chunk_to = args.B
    chunked = (args.chunk_from > 0 or args.chunk_to != args.B)

    dsub = load_cell(args.input_cases, args.input_dist, args.cell)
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

    # Point estimate + pre-computed frozen params
    t0 = time.time()
    rng_point = np.random.default_rng(args.seed)
    point = compute_point_and_params(dsub, c, K, args.n_sim, rng_point)
    t_point = time.time() - t0
    print(f"  Point: φ={point['phi']:.4f}  n_test={point['n_test']}  "
          f"n_frozen={len(point['frozen_params'])}  ({t_point:.1f}s)")

    # Frozen bootstrap (chunked per-replicate-seed OR sequential)
    t0 = time.time()
    if chunked:
        frozen_phis = frozen_bootstrap_chunk(
            point["frozen_params"], c, K, args.chunk_from, args.chunk_to,
            args.n_sim, args.seed + 1)
        b_lo, b_hi = args.chunk_from, args.chunk_to
    else:
        rng_frozen = np.random.default_rng(args.seed + 1)
        frozen_phis = frozen_bootstrap(
            point["frozen_params"], c, K, args.B, args.n_sim, rng_frozen)
        b_lo, b_hi = 0, args.B
    t_frozen = time.time() - t0
    frozen_sum = summarize(frozen_phis)
    print(f"  Frozen[{b_lo}:{b_hi}] n_valid={frozen_sum.get('n_valid')}  "
          f"mean={frozen_sum.get('mean')}  sd={frozen_sum.get('sd')}  "
          f"CI=[{frozen_sum.get('lo_2.5')}, {frozen_sum.get('hi_97.5')}]  "
          f"({t_frozen:.1f}s)")

    # Re-fit bootstrap (optional, slow)
    refit_sum = None
    t_refit = 0.0
    if not args.skip_refit:
        t0 = time.time()
        rng_refit = np.random.default_rng(args.seed + 2)
        refit_phis = refit_bootstrap(dsub, c, K, args.B, args.n_sim, rng_refit)
        t_refit = time.time() - t0
        refit_sum = summarize(refit_phis)
        print(f"  Re-fit: mean={refit_sum['mean']}  sd={refit_sum['sd']}  "
              f"CI=[{refit_sum['lo_2.5']}, {refit_sum['hi_97.5']}]  ({t_refit:.1f}s)")

    # Diagnosis
    phi_point = point["phi"]
    diag = {}
    if refit_sum and refit_sum["mean"] is not None:
        refit_bias = refit_sum["mean"] - phi_point
        refit_sd = refit_sum["sd"]
        refit_sigma = refit_bias / refit_sd if refit_sd > 0 else float("inf")
        diag["refit_mean_minus_point"] = round(refit_bias, 6)
        diag["refit_bias_in_sd"] = round(refit_sigma, 2)
    if frozen_sum and frozen_sum["mean"] is not None:
        frozen_bias = frozen_sum["mean"] - phi_point
        frozen_sd = frozen_sum["sd"]
        frozen_sigma = frozen_bias / frozen_sd if frozen_sd > 0 else float("inf")
        diag["frozen_mean_minus_point"] = round(frozen_bias, 6)
        diag["frozen_bias_in_sd"] = round(frozen_sigma, 2)
    if refit_sum and frozen_sum and refit_sum["mean"] and frozen_sum["mean"]:
        diag["refit_minus_frozen_mean"] = round(
            refit_sum["mean"] - frozen_sum["mean"], 6)
        diag["verdict"] = (
            "Jensen inflation confirmed: re-fit mean >> frozen mean ≈ point"
            if (refit_sum["mean"] - frozen_sum["mean"]) >
            max(refit_sum["sd"], frozen_sum["sd"]) * 0.5
            else "No clear Jensen inflation; investigate other causes"
        )

    out = {
        "schema_version": "1.0",
        "generated": "2026-11-04",
        "cell": args.cell,
        "null": "rival (LOO per-case preference)",
        "purpose": "C2 CI pathology diagnostic: frozen-q̂ vs re-fit bootstrap",
        "args": {k: v for k, v in vars(args).items()},
        "point_estimate": {
            "phi": round(phi_point, 6) if np.isfinite(phi_point) else None,
            "n_test": point["n_test"],
            "n_frozen_params": len(point["frozen_params"]),
        },
        "frozen_bootstrap": {
            **frozen_sum,
            "B_chunk": b_hi - b_lo,
            "b_start": b_lo,
            "b_end": b_hi,
            "B_total": args.B,
            "time_s": round(t_frozen, 1),
            "phis": [float(x) if np.isfinite(x) else None for x in frozen_phis],
        },
        "refit_bootstrap": {**refit_sum, "B": args.B, "time_s": round(t_refit, 1)}
                          if refit_sum else "skipped",
        "diagnosis": diag,
        "timing": {
            "point_s": round(t_point, 1),
            "frozen_s": round(t_frozen, 1),
            "refit_s": round(t_refit, 1),
            "total_s": round(t_point + t_frozen + t_refit, 1),
        },
    }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  VERDICT: {diag.get('verdict', 'N/A')}")
    print(f"  Written: {args.output}")


if __name__ == "__main__":
    main()
