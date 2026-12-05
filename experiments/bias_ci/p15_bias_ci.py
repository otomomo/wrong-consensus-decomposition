#!/usr/bin/env python3
"""P1-5: bias-corrected bootstrap CI for phi (refit q/p in each draw).

Addresses a key concern: the standard bootstrap is conditional on
q-hat and p-hat (plug-in). This script re-estimates q (leave-one-out
preference) and p (leave-one-out accuracy) in every bootstrap draw,
capturing parameter-estimation uncertainty.

For each cell:
  1. Point estimate phi_hat (same as kappa_rival_preference.py)
  2. B bootstrap draws: resample cases -> re-estimate q/p -> re-run MC
  3. Bias = mean(phi_boot) - phi_hat
  4. phi_bc = phi_hat - Bias  (one-step bias correction)
  5. CI: percentile of phi_boot (95%)

Usage:
  python3 p15_bias_ci.py --cell "gpt-4.1|aime|zero_shot" \
    --input-cases data/raw/case_results_deid.parquet \
    --input-dist data/raw/answer_distributions_deid.parquet \
    --seed 0 --bootstrap 1000 --n-sim 10000 --output /tmp/out.json
"""
import argparse
import ast
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from kappa_rival_preference import (
    iid_mc_plurality_pref, _subtract, _aggregate_labels, _C_for,
)


def compute_point_estimate(dsub, gt_map, n_sim, seed, c, K, tie_break="argmin"):
    """Compute phi point estimate (same logic as main script)."""
    rng = np.random.default_rng(seed)
    wrong_per_case = dsub.groupby("case_id")["_wrong"].sum()
    n_runs_per_case = dsub.groupby("case_id").size()
    case_A_sum = dsub.groupby("case_id")["A"].sum()

    kappa_case_draws = []
    test_alphas = []
    test_case_ids = []

    for case_id, nw_case in wrong_per_case.items():
        if nw_case < 1 or n_runs_per_case[case_id] < 2:
            continue
        case_rows = dsub[dsub["case_id"] == case_id]
        n_case = int(n_runs_per_case[case_id])
        gt = gt_map[case_id]
        cell_agg = _aggregate_labels(case_rows["answer_counts"])

        for sid in case_rows[case_rows["_wrong"]]["student_id"]:
            test_counts = ast.literal_eval(
                case_rows[case_rows["student_id"] == sid]["answer_counts"].iloc[0])
            q_case = _subtract(cell_agg, test_counts, gt)
            if not q_case:
                continue
            test_alphas.append(float(case_rows[case_rows["student_id"] == sid]["C"].iloc[0]))
            test_case_ids.append(case_id)
            p_lopo = float(np.clip(
                (float(case_A_sum[case_id]) - float(case_rows[case_rows["student_id"] == sid]["A"].iloc[0]))
                / (n_case - 1), 1e-6, 1.0 - 1e-6))
            mc = iid_mc_plurality_pref(p_lopo, int(c), K, n_sim, q_case, gt, rng,
                                       tie_break=tie_break)
            if np.isfinite(mc["E_alpha_given_wrong"]) and mc["n_wrong"] > 0:
                kappa_case_draws.append(mc["E_alpha_given_wrong"])

    if not kappa_case_draws or not test_alphas:
        return np.nan, np.nan, np.nan

    p = float(dsub["A"].mean())
    denom = (1.0 - p) / (c - 1)
    if denom <= 0:
        return np.nan, np.nan, np.nan

    k_rival = np.mean(kappa_case_draws) / denom
    k_emp = np.mean(test_alphas) / denom
    phi = k_rival / k_emp if k_emp > 0 else np.nan
    return phi, k_rival, k_emp


def bootstrap_refit(dsub, gt_map, n_sim, B, seed, c, K, tie_break="argmin"):
    """Bias-corrected bootstrap: re-estimate q/p in each draw."""
    rng = np.random.default_rng(seed)
    case_ids = dsub["case_id"].unique()
    p = float(dsub["A"].mean())
    denom = (1.0 - p) / (c - 1)
    if denom <= 0:
        return np.full(B, np.nan)

    wrong_per_case = dsub.groupby("case_id")["_wrong"].sum()
    n_runs_per_case = dsub.groupby("case_id").size()
    case_A_sum = dsub.groupby("case_id")["A"].sum()
    case_votes = {}
    for cid, g in dsub.groupby("case_id"):
        case_votes[cid] = g[["student_id", "answer_counts", "A", "_wrong", "C"]].copy()

    phi_boots = np.full(B, np.nan)
    t0 = time.time()
    for b in range(B):
        sampled = rng.choice(case_ids, size=len(case_ids), replace=True)
        k_draws = []
        t_alphas = []
        for cid in sampled:
            if cid not in case_votes:
                continue
            votes = case_votes[cid]
            n_case = len(votes)
            if n_case < 2:
                continue
            gw = votes[votes["_wrong"]]
            if len(gw) < 1:
                continue
            gt = gt_map[cid]
            cell_agg = _aggregate_labels(votes["answer_counts"])
            for _, row in gw.iterrows():
                tc = ast.literal_eval(row["answer_counts"])
                q = _subtract(cell_agg, tc, gt)
                if not q:
                    continue
                t_alphas.append(float(row["C"]))
                A_test = float(row["A"])
                p_lopo = float(np.clip(
                    (float(case_A_sum[cid]) - A_test) / (n_case - 1), 1e-6, 1.0 - 1e-6))
                mc = iid_mc_plurality_pref(p_lopo, int(c), K, n_sim, q, gt, rng,
                                           tie_break=tie_break)
                if np.isfinite(mc["E_alpha_given_wrong"]) and mc["n_wrong"] > 0:
                    k_draws.append(mc["E_alpha_given_wrong"])
        if k_draws and t_alphas:
            k_r = np.mean(k_draws) / denom
            k_e = np.mean(t_alphas) / denom
            phi_boots[b] = k_r / k_e if k_e > 0 else np.nan
        if (b + 1) % 100 == 0:
            elapsed = time.time() - t0
            print(f"  boot {b+1}/{B} ({elapsed:.0f}s)", flush=True)

    return phi_boots


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cell", required=True,
                   help="model|benchmark|prompt (e.g. gpt-4.1|aime|zero_shot)")
    p.add_argument("--input-cases", required=True)
    p.add_argument("--input-dist", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--n-sim", type=int, default=10000)
    p.add_argument("--c-gpqa", type=int, default=4)
    p.add_argument("--aime-c-mode", default="mean_distinct")
    args = p.parse_args()

    model, benchmark, prompt = args.cell.split("|")

    cases = pd.read_parquet(args.input_cases)
    dist = pd.read_parquet(args.input_dist)

    mp = cases.drop_duplicates(["axis", "condition", "model", "prompt"])[
        ["axis", "condition", "model", "prompt"]]
    dist = dist.merge(mp, on=["axis", "condition"], how="left")

    sub = cases[(cases["model"] == model) & (cases["benchmark"] == benchmark) &
                (cases["prompt"] == prompt)].copy()
    correct_map = sub.set_index("student_id")["_correct"].to_dict() \
        if "_correct" in sub.columns else {}
    dsub = dist[(dist["model"] == model) & (dist["benchmark"] == benchmark) &
                (dist["prompt"] == prompt)].copy()
    if correct_map:
        dsub["_correct"] = dsub["student_id"].map(correct_map).fillna(False)
    else:
        dsub["_correct"] = ~dsub["majority_is_correct"].astype(bool)
    dsub["_wrong"] = ~dsub["_correct"]

    gt_map = dict(zip(dsub["case_id"], dsub["ground_truth"]))
    gt_map = {k: str(v) for k, v in gt_map.items() if pd.notna(v)}

    c = _C_for(None, benchmark, sub, args)
    K = int(sub["K"].iloc[0])

    print(f"Cell: {model}/{benchmark}/{prompt}  C={c}  K={K}  "
          f"n_cases={dsub['case_id'].nunique()}", flush=True)

    t0 = time.time()
    phi_hat, k_rival, k_emp = compute_point_estimate(
        dsub, gt_map, args.n_sim, args.seed, c, K)
    print(f"Point estimate: phi={phi_hat:.4f}  ({time.time()-t0:.1f}s)", flush=True)

    t1 = time.time()
    phi_boots = bootstrap_refit(
        dsub, gt_map, args.n_sim, args.bootstrap, args.seed + 1, c, K)
    elapsed = time.time() - t1
    print(f"Bootstrap done: {elapsed:.0f}s", flush=True)

    valid = phi_boots[np.isfinite(phi_boots)]
    if len(valid) < 10:
        result = {"cell": args.cell, "error": "too few valid bootstrap draws",
                  "n_valid": int(len(valid))}
    else:
        bias = float(np.mean(valid) - phi_hat)
        phi_bc = float(phi_hat - bias)
        ci_lo = float(np.percentile(valid, 2.5))
        ci_hi = float(np.percentile(valid, 97.5))
        result = {
            "cell": args.cell,
            "model": model, "benchmark": benchmark, "prompt": prompt,
            "phi_point": phi_hat,
            "kappa_rival": k_rival,
            "kappa_emp_subset": k_emp,
            "bias": bias,
            "phi_bc": phi_bc,
            "ci_refit_lo": ci_lo,
            "ci_refit_hi": ci_hi,
            "n_boot_valid": int(len(valid)),
            "n_boot_total": int(args.bootstrap),
            "n_sim": args.n_sim,
            "seed": args.seed,
            "elapsed_s": elapsed,
        }

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
