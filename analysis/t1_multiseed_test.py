#!/usr/bin/env python3
"""T1: committed pipeline × 5 seeds → between-seed SD per cell.

This is the ground truth for MC noise. If SD ~0.01-0.05, the 6-8σ gap
between committed and C6v2 is explainable by MC noise. If SD ~0.001,
there's a systematic convention difference.
"""
from __future__ import annotations
import argparse, ast, json, os, sys
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from kappa_rival_preference import (
    iid_mc_plurality_pref, _C_for, _aggregate_labels, _subtract,
)
from kappa_decompose import iid_mc_plurality_perq_sample


def committed_phi_one_seed(dsub, c_int, K, n_sim, seed):
    """Replicate committed pipeline EXACTLY: perq pre-call + per-case MC."""
    rng = np.random.default_rng(seed)

    # STEP 1: per-question MC (consumes RNG, same as committed line 387)
    p_i = dsub.groupby("case_id")["A"].mean().to_numpy()
    perq = iid_mc_plurality_perq_sample(p_i, c_int, K, n_sim, rng)

    # STEP 2: eligible set (same as committed)
    wrong_per_case = dsub.groupby("case_id")["_wrong"].sum()
    n_runs_per_case = dsub.groupby("case_id").size()
    case_A_sum = dsub.groupby("case_id")["A"].sum()
    usable = []
    for cid, nw in wrong_per_case.items():
        if nw < 1 or n_runs_per_case[cid] < 2:
            continue
        for sid in dsub.loc[(dsub["case_id"] == cid) & dsub["_wrong"], "student_id"]:
            usable.append((cid, sid))

    cell_agg = _aggregate_labels(dsub["answer_counts"])
    case_agg = {cid: _aggregate_labels(grp["answer_counts"])
                for cid, grp in dsub.groupby("case_id")}

    test_alphas, kappa_draws = [], []
    for cid, sid in usable:
        case_rows = dsub[dsub["case_id"] == cid]
        n_case = int(n_runs_per_case[cid])
        gt = str(case_rows.loc[case_rows["student_id"] == sid, "ground_truth"].iloc[0])
        test = case_rows[case_rows["student_id"] == sid]
        A_test = float(test["A"].iloc[0])
        p_lopo = float(np.clip((case_A_sum[cid] - A_test) / (n_case - 1), 1e-6, 1-1e-6))
        tc = ast.literal_eval(test["answer_counts"].iloc[0])
        q_case = _subtract(case_agg[cid], tc, gt)
        if not q_case:
            continue
        test_alphas.append(float(test["C"].iloc[0]))
        mc = iid_mc_plurality_pref(p_lopo, c_int, K, n_sim, q_case, gt, rng, tie_break="argmin")
        e_w = mc["E_alpha_given_wrong"]
        if np.isfinite(e_w) and mc["n_wrong"] > 0:
            kappa_draws.append(e_w)

    if not kappa_draws or not test_alphas:
        return np.nan
    return np.mean(kappa_draws) / np.mean(test_alphas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-cases", required=True)
    ap.add_argument("--input-dist", required=True)
    ap.add_argument("--committed", required=True)
    ap.add_argument("--c6v2", required=True)
    ap.add_argument("--n-sim", type=int, default=100000)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--output", required=True)
    ap.add_argument("--cells", type=str, default=None)
    args = ap.parse_args()

    with open(args.committed) as f:
        committed = json.load(f)
    with open(args.c6v2) as f:
        c6v2 = json.load(f)

    committed_lookup = {}
    for row in committed["cells"]:
        key = f"{row['model']}|{row['benchmark']}|{row['prompt']}"
        committed_lookup[key] = row.get("share_explained_mech") or row.get("phi")

    case = pd.read_parquet(args.input_cases)
    dist = pd.read_parquet(args.input_dist)
    mp = case.drop_duplicates(["axis","condition","model","prompt"])[["axis","condition","model","prompt"]]
    dist = dist.merge(mp, on=["axis","condition"], how="left")
    dist["cell"] = dist["model"] + "|" + dist["benchmark"] + "|" + dist["prompt"]
    dist["_wrong"] = ~dist["majority_is_correct"].astype(bool)

    cfg = argparse.Namespace(c_fixed=None, c_gpqa=4, aime_c_mode="mean_distinct", aime_c_fixed=None)

    cell_keys = sorted(committed_lookup.keys())
    if args.cells:
        cell_keys = [c.strip() for c in args.cells.split(",")]

    results = {}
    for cell_key in cell_keys:
        sub = dist[dist["cell"] == cell_key].copy()
        if len(sub) < 3:
            continue
        K = int(sub["K"].iloc[0])
        benchmark = sub["benchmark"].iloc[0]
        c_val = _C_for(None, benchmark, sub, cfg)
        c_int = int(c_val)

        committed_phi = committed_lookup[cell_key]
        c6v2_phi = c6v2["cells"][cell_key]["K=50"]["phi_mean"]

        phis = []
        for s in range(args.n_seeds):
            p = committed_phi_one_seed(sub, c_int, K, args.n_sim, seed=s)
            if np.isfinite(p):
                phis.append(p)

        if len(phis) < 2:
            print(f"  {cell_key}: insufficient seeds")
            continue

        mean_p = np.mean(phis)
        sd_p = np.std(phis, ddof=1)
        se_p = sd_p / np.sqrt(len(phis))

        # Key metrics
        z_committed = (committed_phi - mean_p) / se_p if se_p > 0 else 0
        z_c6v2 = (c6v2_phi - mean_p) / se_p if se_p > 0 else 0
        gap = committed_phi - c6v2_phi

        results[cell_key] = {
            "committed_phi": committed_phi,
            "c6v2_K50_phi": c6v2_phi,
            "gap_committed_c6v2": round(gap, 6),
            "n_seeds": len(phis),
            "phis": [round(p, 6) for p in phis],
            "mean_5s": round(mean_p, 6),
            "sd_5s": round(sd_p, 6),
            "se_5s": round(se_p, 6),
            "z_committed_vs_mean": round(z_committed, 2),
            "z_c6v2_vs_mean": round(z_c6v2, 2),
            "gap_in_sd_units": round(gap / sd_p, 2) if sd_p > 0 else None,
        }
        print(f"  {cell_key}:")
        print(f"    committed={committed_phi:.4f}, c6v2={c6v2_phi:.4f}, gap={gap:+.4f}")
        print(f"    5-seed: mean={mean_p:.4f}, SD={sd_p:.4f}, SE={se_p:.4f}")
        print(f"    phis={[f'{p:.4f}' for p in phis]}")
        print(f"    gap/SD = {gap/sd_p:.1f} (if SD>0)")
        print(flush=True)

    out = {"args": vars(args), "cells": results}
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWritten: {args.output}")


if __name__ == "__main__":
    main()
