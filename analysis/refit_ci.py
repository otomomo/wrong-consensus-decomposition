#!/usr/bin/env python3
"""P1-2: Refit bootstrap CI for phi.

Re-estimates p_lopo and q_case (LOO preference) in each bootstrap replicate,
then runs the MC simulation. This includes parameter estimation noise in the CI,
unlike the current conditional-on-fixed-parameters bootstrap.

Uses the SAME computation as kappa_rival_preference.py:
  - iid_mc_plurality_pref(p_lopo, c, K, n_sim, q_case, gt, rng)
  - phi = k_rival_case / k_emp_subset

Feasibility: n_sim=10^4 (MC SE ~3x larger, still negligible), n_boot=500.
Estimate: 500 boot × 8 cells × ~50 tests × 10^4 MC ≈ 20B draws ≈ 30 min on 5090.
"""
import argparse
import ast
import json
import sys
import time
from collections import Counter
import numpy as np
import pandas as pd

sys.path.insert(0, "analysis")
from kappa_rival_preference import (
    iid_mc_plurality_pref,
    _C_for,
    _aggregate_labels,
    _subtract,
    _shrink,
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-cases", required=True)
    ap.add_argument("--input-dist", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--n-sim", type=int, default=10000,
                    help="MC draws per test run (reduced for refit speed)")
    ap.add_argument("--c-gpqa", type=int, default=4)
    ap.add_argument("--aime-c-mode", choices=["mean_distinct", "max_distinct", "fixed"],
                    default="mean_distinct")
    ap.add_argument("--aime-c-fixed", type=float, default=None)
    ap.add_argument("--min-wrong", type=int, default=1)
    ap.add_argument("--shrink", type=float, default=1.0)
    ap.add_argument("--only-cell", default=None,
                    help="restrict to one cell: model|benchmark|prompt (P1-3 farm split)")
    ap.add_argument("--tie-break", choices=["argmin", "random"], default="argmin")
    return ap.parse_args()


def _load_data(args):
    df = pd.read_parquet(args.input_cases)
    _mic = df["majority_is_correct"]
    if _mic.dtype == object:
        _norm = _mic.astype(str).str.strip().str.lower()
        _bad = set(_norm.unique()) - {"true", "false"}
        if _bad:
            raise SystemExit(f"majority_is_correct bad values: {sorted(_bad)}")
        df["majority_is_correct"] = _norm.map({"true": True, "false": False})
    else:
        df["majority_is_correct"] = _mic.astype(bool)
    df["A"] = df["A"].astype(float)
    df["C"] = df["C"].astype(float)
    df["n_distinct_answers"] = df["n_distinct_answers"].astype(int)

    mp = df.drop_duplicates(["axis", "condition", "model", "prompt"])[
        ["axis", "condition", "model", "prompt"]]
    dist = pd.read_parquet(args.input_dist)
    dist = dist.merge(mp, on=["axis", "condition"], how="left")
    _micd = dist["majority_is_correct"]
    if _micd.dtype == object:
        _normd = _micd.astype(str).str.strip().str.lower()
        dist["majority_is_correct"] = _normd.map({"true": True, "false": False})
    dist["majority_is_correct"] = dist["majority_is_correct"].astype(bool)
    return df, dist


def _compute_cell_phi(df_cell, dist_cell, K, c, p, n_sim, seed,
                      min_wrong=1, shrink=1.0, tie_break="argmin"):
    """Compute phi for a cell using the canonical per-case LOO rival.
    
    Returns (phi, n_test) or (nan, 0).
    """
    rng = np.random.default_rng(seed)
    denom = (1.0 - p) / (c - 1)
    if denom <= 0:
        return np.nan, 0

    dsub = dist_cell.copy()
    dsub["_wrong"] = ~dsub["majority_is_correct"].astype(bool)

    # Candidate test runs
    wrong_per_case = dsub.groupby("case_id")["_wrong"].sum()
    n_runs_per_case = dsub.groupby("case_id").size()
    case_A_sum = dsub.groupby("case_id")["A"].sum()
    usable = []
    for case_id, nw_case in wrong_per_case.items():
        if nw_case < min_wrong or n_runs_per_case[case_id] < 2:
            continue
        for sid in dsub.loc[(dsub["case_id"] == case_id) & dsub["_wrong"],
                            "student_id"]:
            usable.append((case_id, sid))

    if not usable:
        return np.nan, 0

    # Precompute label aggregates
    cell_agg = _aggregate_labels(dsub["answer_counts"])
    case_agg = {}
    for cid, grp in dsub.groupby("case_id"):
        case_agg[cid] = _aggregate_labels(grp["answer_counts"])

    parsed_cache = {}
    kappa_case_draws = []
    test_alphas = []

    for cid, sid in usable:
        case_rows = dsub[dsub["case_id"] == cid]
        n_case = int(n_runs_per_case[cid])
        gt = str(case_rows.loc[case_rows["student_id"] == sid,
                               "ground_truth"].iloc[0])
        test = case_rows[case_rows["student_id"] == sid]
        A_test = float(test["A"].iloc[0])
        p_lopo = float(np.clip(
            (float(case_A_sum[cid]) - A_test) / (n_case - 1), 1e-6, 1.0 - 1e-6))

        test_counts = parsed_cache.get((cid, sid))
        if test_counts is None:
            test_counts = ast.literal_eval(test["answer_counts"].iloc[0])
            parsed_cache[(cid, sid)] = test_counts

        q_case = _subtract(case_agg[cid], test_counts, gt)
        if shrink < 1.0:
            q_case = _shrink(q_case, shrink)

        if not q_case:
            continue

        mc = iid_mc_plurality_pref(
            p_lopo, int(c), K, n_sim, q_case, gt, rng, tie_break=tie_break)
        e_w = mc["E_alpha_given_wrong"]
        if np.isfinite(e_w) and mc["n_wrong"] > 0:
            kappa_case_draws.append(e_w)
            test_alphas.append(float(test["C"].iloc[0]))

    if not kappa_case_draws or not test_alphas:
        return np.nan, 0

    k_rival = float(np.mean(kappa_case_draws)) / denom
    k_emp = float(np.mean(test_alphas)) / denom
    if k_emp <= 0:
        return np.nan, len(test_alphas)
    phi = k_rival / k_emp
    return phi, len(test_alphas)


def refit_bootstrap(df_cell, dist_cell, K, c, p, n_boot, n_sim, seed,
                    min_wrong=1, shrink=1.0, tie_break="argmin"):
    """Refit bootstrap: resample cases, re-estimate p_lopo + q_case, recompute phi.

    Returns (lo, hi, mean, phis): percentile CI / mean of the replicate phis,
    plus the full replicate list so the caller can derive the JB-corrected
    (2*phi_hat - phi_b) CI reported in Table 3 (P1-3, 12-03).

    Each bootstrap copy of a case gets a UNIQUE case id (case#k), so a
target run's duplicate copy can never enter its own leave-one-out donor
    set (the original code duplicated rows under the same case_id, leaking
    the target's own copy into p_lopo and q_case). The resampling unit is
    still the case; within-case donor structure is preserved, so the
    interval reflects case resampling + Monte Carlo estimation (a
case-bootstrap sensitivity analysis; the reflected 2*phi_hat - phi_b
    interval is the basic bootstrap interval)."""
    case_ids = df_cell["case_id"].unique()
    n_cases = len(case_ids)
    rng = np.random.default_rng(seed)
    phis = []

    t0 = time.time()
    for b in range(n_boot):
        # Resample cases with replacement (duplicate rows for repeated cases)
        boot_idx = rng.integers(0, n_cases, size=n_cases)
        boot_case_ids = case_ids[boot_idx]
        # Build bootstrap df: each copy of a case gets a unique case id
        # (cid#k), so leave-one-out donors never include a duplicate of the
        # target run itself (see docstring).
        case_counts = Counter(boot_case_ids)
        boot_parts = []
        boot_dist_parts = []
        for cid, cnt in case_counts.items():
            part = df_cell[df_cell["case_id"] == cid]
            dpart = dist_cell[dist_cell["case_id"] == cid]
            for k in range(cnt):
                part = part.copy()
                part["case_id"] = f"{cid}#{k}"
                boot_parts.append(part)
                if not dpart.empty:
                    dpart = dpart.copy()
                    dpart["case_id"] = f"{cid}#{k}"
                    boot_dist_parts.append(dpart)
        if not boot_parts:
            continue
        boot_df = pd.concat(boot_parts, ignore_index=True)
        boot_dist = (pd.concat(boot_dist_parts, ignore_index=True)
                     if boot_dist_parts else pd.DataFrame())

        # Re-estimate p from bootstrap sample
        p_boot = float(boot_df["A"].mean())

        # Compute phi for this replicate
        try:
            phi_b, n_test = _compute_cell_phi(
                boot_df, boot_dist, K, c, p_boot, n_sim, seed + b,
                min_wrong, shrink, tie_break)
            if not np.isnan(phi_b) and n_test > 0:
                phis.append(phi_b)
        except Exception:
            pass

        if (b + 1) % 100 == 0:
            elapsed = time.time() - t0
            print(f"    boot {b+1}/{n_boot} ({elapsed:.0f}s, {len(phis)} valid)",
                  flush=True)

    if len(phis) < 20:
        return np.nan, np.nan, np.nan, []
    lo = float(np.percentile(phis, 2.5))
    hi = float(np.percentile(phis, 97.5))
    mean_phi = float(np.mean(phis))
    return lo, hi, mean_phi, phis


def main():
    args = parse_args()
    df, dist = _load_data(args)
    groups = df.groupby(["model", "benchmark", "prompt"], dropna=False)

    only = set(args.only_cell.split(";")) if args.only_cell else None

    rows = []
    for (model, benchmark, prompt), sub in groups:
        label = f"{model}|{benchmark}|{prompt}"
        if only is not None and label not in only:
            continue
        print(f"\n[{label}]", flush=True)

        K = int(sub["K"].mode().iloc[0])
        p = float(sub["A"].mean())
        c = _C_for(None, benchmark, sub, args)
        if c <= 1:
            c = 2.0

        dsub = dist[(dist["model"] == model) &
                    (dist["benchmark"] == benchmark) &
                    (dist["prompt"] == prompt)]

        # Point estimate of the refit analysis: SAME Monte Carlo setting as
        # the bootstrap replicates (n_sim = args.n_sim), so the reflected
        # interval 2*phi_hat - phi_b compares like with like. (The main
        # Table-3 coverage column comes from kappa_rival_preference.json at
        # the canonical n_sim=1e5 and is untouched by this script.)
        phi_point, n_test = _compute_cell_phi(
            sub, dsub, K, c, p, args.n_sim, args.seed,
            args.min_wrong, args.shrink, args.tie_break)
        print(f"  phi_point={phi_point:.4f} (n_test={n_test})", flush=True)

        # Refit bootstrap
        print(f"  refit bootstrap B={args.n_boot} n_sim={args.n_sim}...", flush=True)
        t0 = time.time()
        refit_lo, refit_hi, refit_mean, phis = refit_bootstrap(
            sub, dsub, K, c, p, args.n_boot, args.n_sim, args.seed,
            args.min_wrong, args.shrink, args.tie_break)
        elapsed = time.time() - t0
        print(f"  done in {elapsed:.0f}s", flush=True)

        # Bias-corrected phi (JB): phi_bc = 2*phi_hat - mean_b(phi_b), the
        # standard nonparametric bootstrap bias correction, matching the
        # manuscript footnote (P1-3: sign convention aligned with the paper;
        # previously 2*mean - point). jb_ci = 95% percentile of the
        # per-replicate JB-corrected values (2*phi_hat - phi_b).
        if not np.isnan(refit_mean) and not np.isnan(phi_point):
            phi_bc = 2.0 * phi_point - float(refit_mean)
            jb_vals = [2.0 * phi_point - pb for pb in phis]
            jb_lo = float(np.percentile(jb_vals, 2.5))
            jb_hi = float(np.percentile(jb_vals, 97.5))
        else:
            phi_bc = np.nan
            jb_lo = jb_hi = np.nan

        row = {
            "model": model, "benchmark": benchmark, "prompt": prompt,
            "K": K, "p": round(p, 4), "C": c,
            "n_test": n_test,
            "phi_point": round(phi_point, 4) if not np.isnan(phi_point) else None,
            "refit_ci": [round(refit_lo, 4), round(refit_hi, 4)]
                        if not np.isnan(refit_lo) else None,
            "refit_mean": round(refit_mean, 4) if not np.isnan(refit_mean) else None,
            "phi_bias_corrected": round(phi_bc, 4) if not np.isnan(phi_bc) else None,
            "jb_ci": [round(jb_lo, 4), round(jb_hi, 4)]
                     if not np.isnan(jb_lo) else None,
        }
        rows.append(row)
        print(f"  refit=[{refit_lo:.4f},{refit_hi:.4f}] "
              f"mean={refit_mean:.4f} bc={phi_bc:.4f}", flush=True)

    out = {
        "n_boot": args.n_boot,
        "n_sim": args.n_sim,
        "seed": args.seed,
        "shrink": args.shrink,
        "cells": rows,
    }
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
