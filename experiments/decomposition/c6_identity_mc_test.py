#!/usr/bin/env python3
"""Verify C6 identity: is the difference MC noise or a convention bug?

Run the committed pipeline's MC logic with 20 seeds for each cell.
If the 20-seed average matches C6 v2 K=50 → identity PASS (noise).
If not → convention bug.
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

def compute_phi_one_seed(dsub, c_int, K, n_sim, seed):
    """Single-seed φ computation (committed logic)."""
    rng = np.random.default_rng(seed)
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
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    with open(args.committed) as f:
        committed = json.load(f)
    with open(args.c6v2) as f:
        c6v2 = json.load(f)

    case = pd.read_parquet(args.input_cases)
    dist = pd.read_parquet(args.input_dist)
    mp = case.drop_duplicates(["axis","condition","model","prompt"])[["axis","condition","model","prompt"]]
    dist = dist.merge(mp, on=["axis","condition"], how="left")
    dist["cell"] = dist["model"] + "|" + dist["benchmark"] + "|" + dist["prompt"]
    dist["_wrong"] = ~dist["majority_is_correct"].astype(bool)

    cfg = argparse.Namespace(c_fixed=None, c_gpqa=4, aime_c_mode="mean_distinct", aime_c_fixed=None)

    # Build committed lookup: cell_key -> phi
    committed_lookup = {}
    for row in committed["cells"]:
        key = f"{row['model']}|{row['benchmark']}|{row['prompt']}"
        committed_lookup[key] = row.get("share_explained_mech") or row.get("phi")

    results = {}
    for cell_key in sorted(committed_lookup.keys()):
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
            p = compute_phi_one_seed(sub, c_int, K, args.n_sim, seed=s)
            if np.isfinite(p):
                phis.append(p)

        mean_20s = np.mean(phis)
        sd_20s = np.std(phis, ddof=1)
        se_20s = sd_20s / np.sqrt(len(phis))

        # Is committed (seed=0) within MC noise of the 20-seed mean?
        z_committed = (committed_phi - mean_20s) / se_20s if se_20s > 0 else 0
        # Is C6v2 (20-seed avg) within MC noise of our 20-seed mean?
        z_c6v2 = (c6v2_phi - mean_20s) / se_20s if se_20s > 0 else 0

        results[cell_key] = {
            "committed_phi": committed_phi,
            "c6v2_K50_phi": c6v2_phi,
            "our_20seed_mean": round(mean_20s, 6),
            "our_20seed_sd": round(sd_20s, 6),
            "our_20seed_se": round(se_20s, 6),
            "n_valid_seeds": len(phis),
            "z_committed_vs_20s": round(z_committed, 2),
            "z_c6v2_vs_20s": round(z_c6v2, 2),
            "delta_committed_c6v2": round(committed_phi - c6v2_phi, 6),
            "seed0_phi": phis[0] if phis else None,
            "identity_pass": abs(z_c6v2) < 2.0,
        }
        print(f"  {cell_key}:")
        print(f"    committed={committed_phi:.4f}, c6v2={c6v2_phi:.4f}, "
              f"our_20s={mean_20s:.4f}±{se_20s:.4f}")
        print(f"    z(committed vs 20s)={z_committed:.2f}, z(c6v2 vs 20s)={z_c6v2:.2f}")
        print(f"    seed0={phis[0]:.4f}, identity_pass={abs(z_c6v2)<2.0}")
        print(flush=True)

    out = {"args": vars(args), "cells": results}
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWritten: {args.output}")


if __name__ == "__main__":
    main()
