#!/usr/bin/env python3
"""C6 decomposition: WHY does φ change with K?

Requirement: per-cell×per-K′ κ_emp/κ_rival split + tie rates + winner flip rates.

For each cell and each K′ target:
  - κ_emp: mean plurality share (α) of wrong runs
  - κ_rival: mean E[α|wrong] from MC simulation
  - phi: κ_rival / κ_emp
  - tie_rate: fraction of ALL runs where plurality is a tie (resolved by argmin)
  - tie_rate_wrong: fraction of WRONG runs where plurality is a tie
  - winner_flip_rate: fraction of runs where winner(K′) ≠ winner(K_orig)
  - p_all: run-level accuracy (mean A)
  - denom: (1-p_all)/(C-1)

This decomposes the φ change into its components:
  dφ/φ = dκ_rival/κ_rival - dκ_emp/κ_emp

If κ_emp drops (more ties at lower K) and κ_rival rises (MC predicts more
concentration at lower K), both effects push φ up.

Output: experiments/decomposition/c6_decomposition.json

Usage:
  python3 analysis/c6_decomposition.py \
      --input-cases data/raw/case_results_deid.parquet \
      --input-dist data/raw/answer_distributions_deid.parquet \
      --output experiments/decomposition/c6_decomposition.json \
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

from kappa_rival_preference import (
    iid_mc_plurality_pref,
    _C_for,
    _aggregate_labels,
    _subtract,
)
from c6_k_subsample import _winner, _subsample_counts

UP = "_UNPARSEABLE_"


def _is_tie(counts: dict) -> bool:
    """Check if the plurality is a tie (multiple labels share the max count)."""
    pool = {k: v for k, v in counts.items() if k != UP and v > 0}
    if not pool:
        return False
    mx = max(pool.values())
    return sum(1 for v in pool.values() if v == mx) >= 2


def _compute_decomposition(
    dsub: pd.DataFrame,
    K_prime: int,
    c: float,
    n_sim: int,
    seed: int,
    K_orig: int = None,
    orig_winners: dict = None,
) -> dict:
    """Compute φ + decomposition components after subsampling to K'."""
    rng = np.random.default_rng(seed)
    rows = []
    n_ties_all = 0
    n_runs_total = 0
    n_flips = 0

    for _, r in dsub.iterrows():
        counts = ast.literal_eval(r["answer_counts"]) \
            if isinstance(r["answer_counts"], str) else r["answer_counts"]
        if K_prime == K_orig:
            new_counts = dict(counts)
            # Use committed C directly (identity)
            C_val = float(r["C"])
            A_val = float(r["A"])
            correct = bool(r["majority_is_correct"])
        else:
            new_counts = _subsample_counts(counts, K_prime, rng)
            # Committed convention: winner = argmax over ALL labels (incl UP),
            # C = winner_count / K_total, correct = (winner == gt)
            gt_tmp = str(r["ground_truth"])
            all_labels = {k: v for k, v in new_counts.items() if v > 0}
            if all_labels:
                w_all = min(all_labels, key=lambda k: (-all_labels[k], k))
                C_val = all_labels[w_all] / K_prime
                correct = (w_all == gt_tmp)
            else:
                C_val = 0.0
                correct = False
            A_val = float(correct)

        n_runs_total += 1
        # Tie check: over ALL labels (committed convention)
        all_pos = {k: v for k, v in new_counts.items() if v > 0}
        if all_pos:
            mx_all = max(all_pos.values())
            if sum(1 for v in all_pos.values() if v == mx_all) >= 2:
                n_ties_all += 1

        if orig_winners is not None and r["student_id"] in orig_winners:
            if K_prime == K_orig:
                pass
            else:
                gt_tmp2 = str(r["ground_truth"])
                all_labels2 = {k: v for k, v in new_counts.items() if v > 0}
                if all_labels2:
                    w2 = min(all_labels2, key=lambda k: (-all_labels2[k], k))
                    if w2 != orig_winners[r["student_id"]]:
                        n_flips += 1

        rows.append({
            "case_id": r["case_id"],
            "student_id": r["student_id"],
            "answer_counts": json.dumps(new_counts),
            "ground_truth": str(r["ground_truth"]),
            "K": K_prime,
            "A": A_val,
            "C": C_val,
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
    n_ties_wrong = 0
    n_wrong_total = 0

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

        n_wrong_total += 1
        if _is_tie(tc):
            n_ties_wrong += 1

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

    k_rival_raw = float(np.mean(kappa_draws))
    k_emp_raw = float(np.mean(test_alphas)) if test_alphas else np.nan
    k_rival = k_rival_raw / denom
    k_emp = k_emp_raw / denom
    phi = k_rival / k_emp if (np.isfinite(k_rival) and np.isfinite(k_emp)
                              and k_emp > 0) else np.nan

    return {
        "phi": phi,
        "k_emp": k_emp,
        "k_rival": k_rival,
        "k_emp_raw": k_emp_raw,
        "k_rival_raw": k_rival_raw,
        "p_all": p_all,
        "denom": denom,
        "n_test": len(test_alphas),
        "n_draw": len(kappa_draws),
        "n_wrong_total": n_wrong_total,
        "tie_rate_all": n_ties_all / n_runs_total if n_runs_total > 0 else None,
        "tie_rate_wrong": n_ties_wrong / n_wrong_total if n_wrong_total > 0 else None,
        "winner_flip_rate": n_flips / n_runs_total if (n_runs_total > 0 and orig_winners) else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-cases", required=True)
    ap.add_argument("--input-dist", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n-sim", type=int, default=10000)
    ap.add_argument("--cells", type=str, default=None,
                    help="comma-separated cell keys (default: all)")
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

    all_cells = sorted(dist["cell"].unique())
    if args.cells:
        target_cells = [c.strip() for c in args.cells.split(",")]
    else:
        target_cells = all_cells

    results = {}
    for cell in target_cells:
        dsub = dist[dist["cell"] == cell].reset_index(drop=True)
        if dsub.empty:
            continue
        benchmark = dsub["benchmark"].iloc[0]
        K_orig = int(dsub["K"].iloc[0])
        c = _C_for(None, benchmark, dsub, cfg)
        if c <= 1:
            c = 2.0

        K_targets = []
        if K_orig == 50:
            K_targets = [50, 32, 16]
        elif K_orig == 32:
            K_targets = [32, 16]
        else:
            K_targets = [K_orig, max(8, K_orig // 2)]

        # Compute original winners for flip tracking
        orig_winners = {}
        for _, r in dsub.iterrows():
            counts = ast.literal_eval(r["answer_counts"]) \
                if isinstance(r["answer_counts"], str) else r["answer_counts"]
            w = _winner(counts)
            if w is not None:
                orig_winners[r["student_id"]] = w

        cell_result = {"K_original": K_orig, "C": c}
        for Kp in K_targets:
            decomp_list = []
            t0 = time.time()
            for s in range(args.seeds):
                r = _compute_decomposition(
                    dsub, Kp, c, args.n_sim, seed=s,
                    K_orig=K_orig, orig_winners=orig_winners if Kp != K_orig else None)
                decomp_list.append(r)
            elapsed = time.time() - t0

            valid = [d for d in decomp_list if np.isfinite(d.get("phi", np.nan))]
            if not valid:
                cell_result[f"K={Kp}"] = {"n_valid": 0}
                continue

            def _mean(key):
                vals = [d[key] for d in valid if d.get(key) is not None]
                return float(np.mean(vals)) if vals else None

            def _r(val, nd=6):
                return round(val, nd) if val is not None else None

            cell_result[f"K={Kp}"] = {
                "seeds": args.seeds,
                "n_valid": len(valid),
                "phi_mean": _r(_mean("phi")),
                "k_emp_mean": _r(_mean("k_emp")),
                "k_rival_mean": _r(_mean("k_rival")),
                "k_emp_raw_mean": _r(_mean("k_emp_raw")),
                "k_rival_raw_mean": _r(_mean("k_rival_raw")),
                "p_all_mean": _r(_mean("p_all")),
                "tie_rate_all": _r(_mean("tie_rate_all")),
                "tie_rate_wrong": _r(_mean("tie_rate_wrong")),
                "winner_flip_rate": _r(_mean("winner_flip_rate")),
                "n_test_mean": _r(_mean("n_test"), 1),
                "time_s": round(elapsed, 1),
            }
            print(f"  {cell} K={Kp}: phi={cell_result[f'K={Kp}']['phi_mean']} "
                  f"k_emp={cell_result[f'K={Kp}']['k_emp_mean']} "
                  f"k_rival={cell_result[f'K={Kp}']['k_rival_mean']} "
                  f"tie_all={cell_result[f'K={Kp}']['tie_rate_all']} "
                  f"flip={cell_result[f'K={Kp}'].get('winner_flip_rate')} "
                  f"({elapsed:.0f}s)", flush=True)

        # Decomposition: dφ/φ = dκ_rival/κ_rival - dκ_emp/κ_emp
        if len(K_targets) >= 2:
            k_base = cell_result.get(f"K={K_targets[0]}")
            for Kp in K_targets[1:]:
                k_new = cell_result.get(f"K={Kp}")
                if k_base and k_new and k_base.get("k_emp_mean") and k_new.get("k_emp_mean"):
                    d_kemp = (k_new["k_emp_mean"] - k_base["k_emp_mean"]) / k_base["k_emp_mean"]
                    d_krival = (k_new["k_rival_mean"] - k_base["k_rival_mean"]) / k_base["k_rival_mean"]
                    d_phi_pred = d_krival - d_kemp
                    d_phi_actual = ((k_new["phi_mean"] - k_base["phi_mean"]) / k_base["phi_mean"]
                                    if k_base.get("phi_mean") and k_new.get("phi_mean") else None)
                    cell_result[f"decomposition_K{K_targets[0]}to{Kp}"] = {
                        "d_k_emp_pct": round(d_kemp * 100, 3),
                        "d_k_rival_pct": round(d_krival * 100, 3),
                        "d_phi_predicted_pct": round(d_phi_pred * 100, 3),
                        "d_phi_actual_pct": round(d_phi_actual * 100, 3) if d_phi_actual else None,
                        "driver": "k_emp drop" if abs(d_kemp) > abs(d_krival)
                                  else "k_rival rise" if d_krival > 0
                                  else "mixed",
                    }

        results[cell] = cell_result
        print(f"  DONE: {cell}", flush=True)

    out = {
        "schema_version": "1.0",
        "generated": "2026-11-04",
        "null": "rival (LOO per-case preference)",
        "purpose": (
            "C6 decomposition: WHY does phi change with K? "
            "Per-cell x per-K' split of kappa_emp, kappa_rival, tie rates, "
            "and winner flip rates. Decomposes dphi/phi = d_k_rival/k_rival "
            "- d_k_emp/k_emp."
        ),
        "args": vars(args),
        "cells": results,
    }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWritten: {args.output}")


if __name__ == "__main__":
    main()
