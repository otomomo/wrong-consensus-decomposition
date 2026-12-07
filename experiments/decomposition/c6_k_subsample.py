#!/usr/bin/env python3
"""C6 (R3-Q4): bilateral K-subsampling — is φ invariant to K?

Motivation: "computing each reference at its own K does not make φ invariant to K."

Design:
  For each cell, subsample the per-run tally (answer_counts) from K to K'
  via multinomial (with-replacement) draws from the label proportions
  [design spec said without-replacement/hypergeometric; deviation disclosed in
  the E1 v2.3 NOTE with the hypergeometric sensitivity delta]. Re-compute
  plurality, α, wrong status, and the full rival-null φ pipeline at K'.

  GPT-4.1 (K=50): K' ∈ {32, 16}, ≥20 seeds
  Tier-3 (K=32):  K' = 16, ≥20 seeds

  If φ changes significantly with K, this itself answers Q4:
  φ is NOT K-invariant → cross-source comparison requires matched protocol (E1).

Output: experiments/decomposition/c6_k_subsample.json

Usage:
  python analysis/c6_k_subsample.py \
      --input-cases data/raw/case_results_deid.parquet \
      --input-dist  data/raw/answer_distributions_deid.parquet \
      --output      experiments/decomposition/c6_k_subsample.json \
      --seeds 20 --n-sim 10000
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


def _winner(d):
    pool = {k: v for k, v in d.items() if k != UP and v > 0}
    if not pool:
        return None
    mx = max(pool.values())
    return min(k for k, v in pool.items() if v == mx)


def _subsample_counts(counts: dict, K_prime: int, rng) -> dict:
    """Multinomial (with-replacement) subsample of K' items from the tally.

    Design spec (v11_addendum L21, prereg v2.2 L68) said without-replacement
    (multivariate hypergeometric); the implementation is multinomial. This is a
    deviation, disclosed in the E1 v2.3 NOTE together with the hypergeometric
    sensitivity delta (Δφ, Δtol).
    """
    K = sum(counts.values())
    if K_prime >= K:
        return dict(counts)
    labels = [k for k in counts if counts[k] > 0]
    probs = np.array([counts[k] for k in labels], dtype=float)
    probs = probs / probs.sum()
    draws = rng.multinomial(K_prime, probs)
    new_counts = {}
    for i, lab in enumerate(labels):
        if draws[i] > 0:
            new_counts[lab] = int(draws[i])
    return new_counts


def _compute_phi_at_k(
    dsub: pd.DataFrame,
    K_prime: int,
    c: float,
    n_sim: int,
    seed: int,
) -> dict:
    """Compute rival-null φ after subsampling all runs to K'."""
    rng = np.random.default_rng(seed)
    rows = []
    for _, r in dsub.iterrows():
        counts = ast.literal_eval(r["answer_counts"]) \
            if isinstance(r["answer_counts"], str) else r["answer_counts"]
        new_counts = _subsample_counts(counts, K_prime, rng)
        gt = str(r["ground_truth"])
        w = _winner(new_counts)
        correct = (w == gt) if w is not None else False
        alpha = (new_counts.get(w, 0) / K_prime) if (w is not None and K_prime > 0) else 0.0
        rows.append({
            "case_id": r["case_id"],
            "student_id": r["student_id"],
            "answer_counts": json.dumps(new_counts),
            "ground_truth": gt,
            "K": K_prime,
            "A": float(correct),
            "C": alpha,
            "majority_is_correct": correct,
        })

    if not rows:
        return {"phi": np.nan, "n_test": 0}

    boot = pd.DataFrame(rows)
    boot["_wrong"] = ~boot["majority_is_correct"].astype(bool)

    wrong_per_case = boot.groupby("case_id")["_wrong"].sum()
    n_runs_per_case = boot.groupby("case_id").size()
    case_A_sum = boot.groupby("case_id")["A"].sum()

    usable = []
    for cid, nw in wrong_per_case.items():
        if nw < 1 or n_runs_per_case[cid] < 2:
            continue
        for sid in boot.loc[
            (boot["case_id"] == cid) & boot["_wrong"], "student_id"
        ]:
            usable.append((cid, sid))

    if not usable:
        return {"phi": np.nan, "n_test": 0}

    cell_agg = _aggregate_labels(boot["answer_counts"])
    case_agg = {}
    for cid, grp in boot.groupby("case_id"):
        case_agg[cid] = _aggregate_labels(grp["answer_counts"])

    p_all = float(boot["A"].mean())
    denom = (1.0 - p_all) / (c - 1)
    rng_mc = np.random.default_rng(seed + 1)

    kappa_draws = []
    test_alphas = []
    for cid, sid in usable:
        case_rows = boot[boot["case_id"] == cid]
        n_case = int(n_runs_per_case[cid])
        gt = str(case_rows.loc[case_rows["student_id"] == sid, "ground_truth"].iloc[0])
        test = case_rows[case_rows["student_id"] == sid]
        A_test = float(test["A"].iloc[0])
        p_lopo = float(np.clip(
            (case_A_sum[cid] - A_test) / (n_case - 1), 1e-6, 1.0 - 1e-6))
        tc = test["answer_counts"].iloc[0]
        if isinstance(tc, str):
            tc = ast.literal_eval(tc)
        q_case = _subtract(case_agg[cid], tc, gt)
        if not q_case:
            continue
        test_alphas.append(float(test["C"].iloc[0]))
        mc = iid_mc_plurality_pref(
            p_lopo, int(c), K_prime, n_sim, q_case, gt, rng_mc, tie_break="argmin")
        e_w = mc["E_alpha_given_wrong"]
        if np.isfinite(e_w) and mc["n_wrong"] > 0:
            kappa_draws.append(e_w)

    if not kappa_draws:
        return {"phi": np.nan, "n_test": len(test_alphas), "n_draw": 0}

    k_rival = float(np.mean(kappa_draws)) / denom
    k_emp = float(np.mean(test_alphas)) / denom if test_alphas else np.nan
    phi = k_rival / k_emp if (np.isfinite(k_rival) and np.isfinite(k_emp)
                              and k_emp > 0) else np.nan
    return {"phi": phi, "n_test": len(test_alphas), "n_draw": len(kappa_draws)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-cases", required=True)
    ap.add_argument("--input-dist", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n-sim", type=int, default=10000)
    args = ap.parse_args()

    case = pd.read_parquet(args.input_cases)
    dist = pd.read_parquet(args.input_dist)
    mp = case.drop_duplicates(
        ["axis", "condition", "model", "prompt"])[
        ["axis", "condition", "model", "prompt"]]
    dist = dist.merge(mp, on=["axis", "condition"], how="left")
    dist["cell"] = dist["model"] + "|" + dist["benchmark"] + "|" + dist["prompt"]

    cfg = argparse.Namespace(c_fixed=None, c_gpqa=4,
                            aime_c_mode="mean_distinct", aime_c_fixed=None)

    results = {}
    for cell in sorted(dist["cell"].unique()):
        dsub = dist[dist["cell"] == cell].reset_index(drop=True)
        benchmark = dsub["benchmark"].iloc[0]
        K_orig = int(dsub["K"].iloc[0])
        c = _C_for(None, benchmark, dsub, cfg)
        if c <= 1:
            c = 2.0

        K_targets = []
        if K_orig == 50:
            K_targets = [32, 16]
        elif K_orig == 32:
            K_targets = [16]
        else:
            K_targets = [max(8, K_orig // 2)]

        cell_result = {"K_original": K_orig, "K_targets": K_targets}
        for Kp in K_targets:
            phis = []
            t0 = time.time()
            for s in range(args.seeds):
                r = _compute_phi_at_k(dsub, Kp, c, args.n_sim, seed=s)
                phis.append(r["phi"])
            phis_arr = np.array(phis)
            valid = phis_arr[np.isfinite(phis_arr)]
            cell_result[f"K={Kp}"] = {
                "seeds": args.seeds,
                "n_valid": int(len(valid)),
                "phi_mean": round(float(np.mean(valid)), 6) if len(valid) > 0 else None,
                "phi_lo": round(float(np.percentile(valid, 2.5)), 6) if len(valid) > 0 else None,
                "phi_hi": round(float(np.percentile(valid, 97.5)), 6) if len(valid) > 0 else None,
                "phi_std": round(float(np.std(valid, ddof=1)), 6) if len(valid) > 1 else None,
            }
            elapsed = time.time() - t0
            print(f"  {cell} K={Kp}: mean={cell_result[f'K={Kp}']['phi_mean']} "
                  f"({elapsed:.1f}s)")

        results[cell] = cell_result

    out = {
        "schema_version": "1.0",
        "generated": "2026-11-03",
        "null": "rival (LOO per-case preference)",
        "purpose": (
            "C6 (R3-Q4): K-subsampling invariance test. "
            "If phi changes significantly with K, phi is NOT K-invariant, "
            "and cross-source comparison requires matched protocol (E1)."
        ),
        "args": vars(args),
        "cells": results,
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWritten: {args.output}")


if __name__ == "__main__":
    main()
