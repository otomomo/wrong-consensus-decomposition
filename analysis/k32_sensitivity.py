#!/usr/bin/env python3
"""K=32 subsampling sensitivity: subsample Ding K=50 votes to K=32, re-run phi.

Closes the K confound (bridging K=32 vs Ding K=50) at zero API cost.
For each of the 8 Ding cells: subsample each run's 50 votes to 32 (seed=42),
re-run the canonical phi, compare with the K=50 value.

Usage:
  python3 k32_sensitivity.py --input-cases data/raw/case_results_deid.parquet \
    --input-dist data/raw/answer_distributions_deid.parquet \
    --output results/k32_sensitivity.json
"""
import argparse
import ast
import json
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from kappa_rival_preference import (
    iid_mc_plurality_pref, _subtract, _aggregate_labels, _C_for,
)

CELLS = [
    ("gpt-4.1", "aime", "zero_shot"),
    ("gpt-4.1", "gpqa_diamond", "zero_shot"),
    ("gpt-4.1-mini", "aime", "chain_of_thought"),
    ("gpt-4.1-mini", "aime", "zero_shot"),
    ("gpt-4.1-mini", "gpqa_diamond", "chain_of_thought"),
    ("gpt-4.1-mini", "gpqa_diamond", "zero_shot"),
    ("gpt-4.1-nano", "aime", "zero_shot"),
    ("gpt-4.1-nano", "gpqa_diamond", "zero_shot"),
]


def subsample_votes(votes, K_sub, rng):
    """Subsample K votes to K_sub without replacement."""
    if len(votes) <= K_sub:
        return list(votes)
    idx = rng.choice(len(votes), size=K_sub, replace=False)
    return [votes[i] for i in sorted(idx)]


def compute_phi_sub(dsub, gt_map, K_sub, n_sim, seed, c, K_orig, tie_break="argmin"):
    """Compute phi with votes subsampled to K_sub."""
    rng = np.random.default_rng(seed)
    wrong_per_case = dsub.groupby("case_id")["_wrong"].sum()
    n_runs_per_case = dsub.groupby("case_id").size()
    case_A_sum = dsub.groupby("case_id")["A"].sum()

    kappa_draws = []
    test_alphas = []

    for case_id, nw in wrong_per_case.items():
        if nw < 1 or n_runs_per_case[case_id] < 2:
            continue
        case_rows = dsub[dsub["case_id"] == case_id].copy()
        n_case = int(n_runs_per_case[case_id])
        gt = gt_map[case_id]

        # Subsample votes for each run
        sub_rows = []
        for _, row in case_rows.iterrows():
            votes = ast.literal_eval(row["answer_counts"])
            # votes is a dict {label: count}, need to expand to list
            vote_list = []
            for label, count in votes.items():
                vote_list.extend([label] * count)
            sub_votes = subsample_votes(vote_list, K_sub, rng)
            sub_counts = Counter(sub_votes)
            new_total = len(sub_votes)
            new_correct = sub_counts.get(gt, 0)
            new_A = new_correct / new_total if new_total > 0 else 0
            sub_row = row.copy()
            sub_row["answer_counts"] = json.dumps(dict(sub_counts))
            sub_row["total"] = new_total
            sub_row["A"] = new_A
            sub_row["K"] = K_sub
            sub_rows.append(sub_row)

        sub_df = pd.DataFrame(sub_rows)
        cell_agg = _aggregate_labels(sub_df["answer_counts"])

        for sid in sub_df[sub_df["_wrong"]]["student_id"]:
            tc = ast.literal_eval(
                sub_df[sub_df["student_id"] == sid]["answer_counts"].iloc[0])
            q = _subtract(cell_agg, tc, gt)
            if not q:
                continue
            test_alphas.append(
                float(sub_df[sub_df["student_id"] == sid]["C"].iloc[0])
                if "C" in sub_df.columns else 0)
            A_test = float(sub_df[sub_df["student_id"] == sid]["A"].iloc[0])
            p_lopo = float(np.clip(
                (float(case_A_sum[case_id]) - A_test * (K_orig / K_sub))
                / (n_case - 1), 1e-6, 1.0 - 1e-6))
            mc = iid_mc_plurality_pref(
                p_lopo, int(c), K_sub, n_sim, q, gt, rng, tie_break=tie_break)
            if np.isfinite(mc["E_alpha_given_wrong"]) and mc["n_wrong"] > 0:
                kappa_draws.append(mc["E_alpha_given_wrong"])

    if not kappa_draws or not test_alphas:
        return np.nan
    p = float(dsub["A"].mean())
    denom = (1.0 - p) / (c - 1)
    if denom <= 0:
        return np.nan
    k_r = np.mean(kappa_draws) / denom
    k_e = np.mean(test_alphas) / denom
    return k_r / k_e if k_e > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-cases", required=True)
    ap.add_argument("--input-dist", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--n-sim", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--c-gpqa", type=int, default=4)
    ap.add_argument("--aime-c-mode", default="mean_distinct")
    ap.add_argument("--aime-c-fixed", type=float, default=None)
    args = ap.parse_args()

    cases = pd.read_parquet(args.input_cases)
    dist = pd.read_parquet(args.input_dist)

    mp = cases.drop_duplicates(["axis", "condition", "model", "prompt"])[
        ["axis", "condition", "model", "prompt"]]
    dist = dist.merge(mp, on=["axis", "condition"], how="left")

    results = []
    for model, bench, prompt in CELLS:
        sub = cases[(cases["model"] == model) &
                    (cases["benchmark"] == bench) &
                    (cases["prompt"] == prompt)]
        if sub.empty:
            print(f"SKIP {model}/{bench}/{prompt}: no data")
            continue

        dsub = dist[(dist["model"] == model) &
                    (dist["benchmark"] == bench) &
                    (dist["prompt"] == prompt)].copy()
        # _correct mirrors the canonical convention: the committed per-run
        # majority_is_correct flag (NOT its negation; an earlier draft had
        # the polarity inverted). Runs are matched by (case_id, student_id):
        # student ids are reused across cases within a cell.
        _pairs_d = list(zip(dsub["case_id"], dsub["student_id"]))
        _pairs_s = list(zip(sub["case_id"], sub["student_id"]))
        _corr_map = dict(zip(_pairs_d, dsub["majority_is_correct"].astype(bool)))
        dsub["_correct"] = pd.Series([_corr_map.get(pk)
                                       for pk in _pairs_s], index=dsub.index)
        if dsub["_correct"].isna().any():
            raise SystemExit("some runs have no (case_id, student_id) match; "
                             "refusing to guess")
        dsub["_wrong"] = ~dsub["_correct"]

        gt_map = {k: str(v) for k, v in
                  zip(dsub["case_id"], dsub["ground_truth"]) if pd.notna(v)}
        c = _C_for(None, bench, sub, args)
        K_orig = int(sub["K"].iloc[0])

        print(f"\n{model}/{bench}/{prompt}  K={K_orig}  C={c}", flush=True)

        # K=50 (original)
        t0 = time.time()
        phi_full = compute_phi_sub(
            dsub, gt_map, K_orig, args.n_sim, args.seed, c, K_orig)
        print(f"  K={K_orig}: phi={phi_full:.4f}  ({time.time()-t0:.0f}s)", flush=True)

        # K=32 (subsampled)
        t1 = time.time()
        phi_sub = compute_phi_sub(
            dsub, gt_map, 32, args.n_sim, args.seed + 1, c, K_orig)
        print(f"  K=32:  phi={phi_sub:.4f}  ({time.time()-t1:.0f}s)", flush=True)

        delta = phi_sub - phi_full if phi_full == phi_full and phi_sub == phi_sub else None
        print(f"  delta={delta:+.4f}" if delta is not None else "  delta=N/A", flush=True)

        results.append({
            "model": model, "benchmark": bench, "prompt": prompt,
            "K_original": K_orig, "K_subsampled": 32,
            "phi_K_full": phi_full, "phi_K32": phi_sub,
            "delta": delta, "C": c,
        })

    out = {"cells": results, "n_sim": args.n_sim, "seed": args.seed}
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
