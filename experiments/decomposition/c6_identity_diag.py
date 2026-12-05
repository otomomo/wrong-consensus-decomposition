#!/usr/bin/env python3
"""C6 identity diagnostic: set-diff between committed and C6-v2 eligible sets.

For each cell, dumps:
  - Committed: usable run IDs, test_alphas (q_case non-empty), kappa_draws (valid MC)
  - C6 v2: same three sets
  - Set differences and per-run value comparisons

This isolates WHERE the identity failure comes from:
  Layer 1: eligible set difference (which runs are included)
  Layer 2: per-run alpha/κ values for shared runs
  Layer 3: aggregation (mean of ratios vs ratio of means)

Usage:
  python3 analysis/c6_identity_diag.py \
      --input-cases data/raw/case_results_deid.parquet \
      --input-dist data/raw/answer_distributions_deid.parquet \
      --committed results/kappa_rival_preference.json \
      --output verify/c6_identity_diag.json
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys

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


def _dump_eligible(dsub, c, K, n_sim, seed, min_wrong=1):
    """Reproduce the committed pipeline's eligible set + per-run values.
    Returns: (test_alphas_dict, kappa_draws_dict, n_test, n_draw)
    where dicts map student_id -> value.
    """
    rng = np.random.default_rng(seed)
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

    cell_agg = _aggregate_labels(dsub["answer_counts"])
    case_agg = {}
    for cid, grp in dsub.groupby("case_id"):
        case_agg[cid] = _aggregate_labels(grp["answer_counts"])

    test_alphas = {}   # sid -> alpha
    kappa_draws = {}   # sid -> e_w
    skipped_no_q = []  # sids where q_case was empty

    for cid, sid in usable:
        case_rows = dsub[dsub["case_id"] == cid]
        n_case = int(n_runs_per_case[cid])
        gt = str(case_rows.loc[case_rows["student_id"] == sid,
                               "ground_truth"].iloc[0])
        test = case_rows[case_rows["student_id"] == sid]
        A_test = float(test["A"].iloc[0])
        p_lopo = float(np.clip(
            (float(case_A_sum[cid]) - A_test) / (n_case - 1),
            1e-6, 1.0 - 1e-6))
        test_counts = ast.literal_eval(test["answer_counts"].iloc[0])
        q_case = _subtract(case_agg[cid], test_counts, gt)
        if not q_case:
            skipped_no_q.append(sid)
            continue
        alpha = float(test["C"].iloc[0])
        test_alphas[sid] = alpha
        mc = iid_mc_plurality_pref(
            p_lopo, int(c), K, n_sim, q_case, gt, rng, tie_break="argmin")
        e_w = mc["E_alpha_given_wrong"]
        if np.isfinite(e_w) and mc["n_wrong"] > 0:
            kappa_draws[sid] = e_w

    return test_alphas, kappa_draws, skipped_no_q, usable


def _dump_c6v2_eligible(dsub, c, K, n_sim, seed, min_wrong=1):
    """Reproduce C6 v2's eligible set (K'=K identity case).
    Same logic but tracking exactly what C6 v2 does.
    """
    rng = np.random.default_rng(seed)
    wrong_per_case = dsub.groupby("case_id")["_wrong"].sum()
    n_runs_per_case = dsub.groupby("case_id").size()
    case_A_sum = dsub.groupby("case_id")["A"].sum()

    usable = []
    for cid, nw in wrong_per_case.items():
        if nw < min_wrong or n_runs_per_case[cid] < 2:
            continue
        for sid in dsub.loc[
            (dsub["case_id"] == cid) & dsub["_wrong"], "student_id"
        ]:
            usable.append((cid, sid))

    cell_agg = _aggregate_labels(dsub["answer_counts"])
    case_agg = {}
    for cid, grp in dsub.groupby("case_id"):
        case_agg[cid] = _aggregate_labels(grp["answer_counts"])

    test_alphas = {}
    kappa_draws = {}
    skipped_no_q = []

    for cid, sid in usable:
        case_rows = dsub[dsub["case_id"] == cid]
        n_case = int(n_runs_per_case[cid])
        gt = str(case_rows.loc[case_rows["student_id"] == sid,
                               "ground_truth"].iloc[0])
        test = case_rows[case_rows["student_id"] == sid]
        A_test = float(test["A"].iloc[0])
        p_lopo = float(np.clip(
            (case_A_sum[cid] - A_test) / (n_case - 1),
            1e-6, 1.0 - 1e-6))
        tc = test["answer_counts"].iloc[0]
        if isinstance(tc, str):
            tc = ast.literal_eval(tc)
        q_case = _subtract(case_agg[cid], tc, gt)
        if not q_case:
            skipped_no_q.append(sid)
            continue
        test_alphas[sid] = float(test["C"].iloc[0])
        mc = iid_mc_plurality_pref(
            p_lopo, int(c), K, n_sim, q_case, gt, rng, tie_break="argmin")
        e_w = mc["E_alpha_given_wrong"]
        if np.isfinite(e_w) and mc["n_wrong"] > 0:
            kappa_draws[sid] = e_w

    return test_alphas, kappa_draws, skipped_no_q, usable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-cases", required=True)
    ap.add_argument("--input-dist", required=True)
    ap.add_argument("--committed", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--n-sim", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cells", type=str, default=None,
                    help="comma-separated cell keys to diagnose")
    args = ap.parse_args()

    # Load committed results
    with open(args.committed) as f:
        committed = json.load(f)

    # Load data (same as both pipelines)
    case = pd.read_parquet(args.input_cases)
    dist = pd.read_parquet(args.input_dist)
    mp = case.drop_duplicates(
        ["axis", "condition", "model", "prompt"])[
        ["axis", "condition", "model", "prompt"]]
    dist = dist.merge(mp, on=["axis", "condition"], how="left")
    dist["cell"] = dist["model"] + "|" + dist["benchmark"] + "|" + dist["prompt"]
    dist["_wrong"] = ~dist["majority_is_correct"].astype(bool)

    cfg = argparse.Namespace(c_fixed=None, c_gpqa=4,
                            aime_c_mode="mean_distinct", aime_c_fixed=None)

    # Determine which cells to check
    cell_keys = list(committed["cells"].keys())
    if args.cells:
        cell_keys = [c.strip() for c in args.cells.split(",")]

    results = {}
    for cell_key in cell_keys:
        print(f"  Diagnosing: {cell_key}", flush=True)
        sub = dist[dist["cell"] == cell_key].copy()
        if len(sub) < 3:
            print(f"    SKIP: only {len(sub)} runs")
            continue

        K = int(sub["K"].iloc[0])
        c_val = _C_for(sub, cfg)
        c_int = int(c_val)

        # Committed pipeline's eligible set
        comm_test, comm_kappa, comm_skip, comm_usable = _dump_eligible(
            sub, c_int, K, args.n_sim, args.seed)

        # C6 v2 pipeline's eligible set (K'=K identity)
        c6v2_test, c6v2_kappa, c6v2_skip, c6v2_usable = _dump_c6v2_eligible(
            sub, c_int, K, args.n_sim, args.seed)

        # Set comparisons
        comm_test_ids = set(comm_test.keys())
        c6v2_test_ids = set(c6v2_test.keys())
        comm_kappa_ids = set(comm_kappa.keys())
        c6v2_kappa_ids = set(c6v2_kappa.keys())

        # Layer 1: set differences
        test_only_comm = comm_test_ids - c6v2_test_ids
        test_only_c6v2 = c6v2_test_ids - comm_test_ids
        test_shared = comm_test_ids & c6v2_test_ids

        kappa_only_comm = comm_kappa_ids - c6v2_kappa_ids
        kappa_only_c6v2 = c6v2_kappa_ids - comm_kappa_ids
        kappa_shared = comm_kappa_ids & c6v2_kappa_ids

        # Layer 2: per-run value comparison (shared runs)
        alpha_diffs = []
        for sid in test_shared:
            a1 = comm_test[sid]
            a2 = c6v2_test[sid]
            if abs(a1 - a2) > 1e-12:
                alpha_diffs.append({"sid": sid, "committed": a1, "c6v2": a2})

        kappa_diffs = []
        for sid in kappa_shared:
            k1 = comm_kappa[sid]
            k2 = c6v2_kappa[sid]
            if abs(k1 - k2) > 1e-10:
                kappa_diffs.append({"sid": sid, "committed": k1, "c6v2": k2})

        # Committed φ from our dump
        comm_phi = (np.mean(list(comm_kappa.values())) /
                    np.mean(list(comm_test.values()))
                    if comm_kappa and comm_test else None)
        c6v2_phi = (np.mean(list(c6v2_kappa.values())) /
                    np.mean(list(c6v2_test.values()))
                    if c6v2_kappa and c6v2_test else None)

        # Committed file's φ
        committed_phi = committed["cells"][cell_key].get("phi")

        results[cell_key] = {
            "K": K,
            "c_int": c_int,
            "n_runs_total": len(sub),
            "n_usable": len(comm_usable),
            # Layer 1: set sizes
            "n_test_committed": len(comm_test_ids),
            "n_test_c6v2": len(c6v2_test_ids),
            "n_test_only_committed": len(test_only_comm),
            "n_test_only_c6v2": len(test_only_c6v2),
            "n_test_shared": len(test_shared),
            "n_kappa_committed": len(comm_kappa_ids),
            "n_kappa_c6v2": len(c6v2_kappa_ids),
            "n_kappa_only_committed": len(kappa_only_comm),
            "n_kappa_only_c6v2": len(kappa_only_c6v2),
            "n_kappa_shared": len(kappa_shared),
            "skipped_no_q_committed": len(comm_skip),
            "skipped_no_q_c6v2": len(c6v2_skip),
            # Layer 2: value diffs
            "n_alpha_diffs": len(alpha_diffs),
            "alpha_diffs_sample": alpha_diffs[:5],
            "n_kappa_diffs": len(kappa_diffs),
            "kappa_diffs_sample": kappa_diffs[:5],
            "max_kappa_diff": max(
                (abs(comm_kappa[s] - c6v2_kappa[s]) for s in kappa_shared),
                default=0.0),
            # Layer 3: aggregated φ
            "phi_committed_file": committed_phi,
            "phi_from_our_dump": comm_phi,
            "phi_c6v2_dump": c6v2_phi,
            "delta_dump_vs_file": (comm_phi - committed_phi)
                if comm_phi is not None and committed_phi is not None else None,
            "delta_c6v2_vs_file": (c6v2_phi - committed_phi)
                if c6v2_phi is not None and committed_phi is not None else None,
            # The only-committed / only-c6v2 run IDs (for inspection)
            "test_only_committed_ids": sorted(test_only_comm)[:10],
            "test_only_c6v2_ids": sorted(test_only_c6v2)[:10],
            "kappa_only_committed_ids": sorted(kappa_only_comm)[:10],
            "kappa_only_c6v2_ids": sorted(kappa_only_c6v2)[:10],
        }
        print(f"    committed_file φ={committed_phi:.4f}, "
              f"our_dump φ={comm_phi:.4f}, c6v2_dump φ={c6v2_phi:.4f}"
              if comm_phi and c6v2_phi else f"    (some values NaN)",
              flush=True)
        print(f"    test: comm={len(comm_test_ids)}, c6v2={len(c6v2_test_ids)}, "
              f"only_comm={len(test_only_comm)}, only_c6v2={len(test_only_c6v2)}",
              flush=True)
        print(f"    kappa: comm={len(comm_kappa_ids)}, c6v2={len(c6v2_kappa_ids)}, "
              f"only_comm={len(kappa_only_comm)}, only_c6v2={len(kappa_only_c6v2)}",
              flush=True)
        if alpha_diffs:
            print(f"    [WARN] {len(alpha_diffs)} alpha diffs!", flush=True)
        if kappa_diffs:
            print(f"    [WARN] {len(kappa_diffs)} kappa diffs! "
                  f"max={max(abs(d['committed']-d['c6v2']) for d in kappa_diffs):.6f}",
                  flush=True)

    out = {
        "args": vars(args),
        "cells": results,
    }
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWritten: {args.output}")


if __name__ == "__main__":
    main()
