#!/usr/bin/env python3
"""Three-arm convention decomposition under the rival (per-case preference) null.

Redoes the three-arm table (results/three_arm.json) with the CORRECT null:
  phi = kappa_rival_case / kappa_empirical_subset
instead of the wrong kappa_iid / kappa_emp used in three_arm.py.

Arms (same as three_arm.py, different wrong-run definitions):
  A1 (published):   stored winner + keep unparseable
  A2 (intermediate): argmax winner + keep unparseable
  A3 (new main):    argmax winner + EXCLUDE no-valid-plurality

Each arm gets its own MC simulation with the rival null (LOO per-case
preference).  The denominator uses run-level p (sub['A'].mean()), matching
the committed kappa_rival_preference.py line 360.

Usage:
  python analysis/three_arm_rival.py \
      --input-cases data/raw/case_results_deid.parquet \
      --input-dist  data/raw/answer_distributions_deid.parquet \
      --output      results/three_arm_rival.json \
      --seed 0 --n-sim 100000
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from types import SimpleNamespace
from typing import Dict, List, Tuple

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


def _winner_parseable(d: dict):
    pool = {k: v for k, v in d.items() if k != UP and v > 0}
    if not pool:
        return None
    mx = max(pool.values())
    return min(k for k, v in pool.items() if v == mx)


def _build_arm_tables(dist: pd.DataFrame) -> pd.DataFrame:
    """Per-run arm membership from the dist table."""
    rows = []
    for _, r in dist.iterrows():
        d = ast.literal_eval(r["answer_counts"]) if isinstance(r["answer_counts"], str) else r["answer_counts"]
        gt = str(r["ground_truth"])
        stored_maj = str(r["majority_answer"])
        K = int(r["K"])
        alpha = float(r["C"])
        no_valid = (UP in d) and (d.get(UP, 0) >= K)
        argmax_w = _winner_parseable(d)
        rows.append({
            "cell": r["cell"], "case_id": r["case_id"],
            "benchmark": r["benchmark"], "student_id": r["student_id"],
            "alpha": alpha, "K": K,
            "stored_correct": (stored_maj == gt),
            "argmax_correct": (argmax_w == gt) if argmax_w is not None else None,
            "no_valid": no_valid,
        })
    return pd.DataFrame(rows)


def _run_arm_rival(
    dsub: pd.DataFrame,
    arm_mask: pd.Series,
    c: float,
    K: int,
    n_sim: int,
    rng: np.random.Generator,
    denom: float,
) -> dict:
    """Run the rival-null MC for one arm within one cell.

    dsub: dist rows for this cell (with _correct set by the caller).
    arm_mask: boolean Series (same index as dsub), True = wrong under this arm.
    """
    dsub = dsub.copy()
    dsub["_wrong"] = arm_mask.astype(bool)

    wrong_per_case = dsub.groupby("case_id")["_wrong"].sum()
    n_runs_per_case = dsub.groupby("case_id").size()
    case_A_sum = dsub.groupby("case_id")["A"].sum()

    usable = []
    for case_id, nw_case in wrong_per_case.items():
        if nw_case < 1 or n_runs_per_case[case_id] < 2:
            continue
        for sid in dsub.loc[(dsub["case_id"] == case_id) & dsub["_wrong"], "student_id"]:
            usable.append((case_id, sid))

    if not usable:
        return {"k_rival": np.nan, "k_emp_sub": np.nan, "phi": np.nan,
                "n_test": 0, "n_draw": 0, "mc_se": np.nan}

    cell_agg = _aggregate_labels(dsub["answer_counts"])
    case_agg = {}
    for cid, grp in dsub.groupby("case_id"):
        case_agg[cid] = _aggregate_labels(grp["answer_counts"])
    parsed_cache = {}

    kappa_draws = []
    mc_vars = []
    test_alphas = []

    for cid, sid in usable:
        case_rows = dsub[dsub["case_id"] == cid]
        n_case = int(n_runs_per_case[cid])
        gt = str(case_rows.loc[case_rows["student_id"] == sid, "ground_truth"].iloc[0])
        test = case_rows[case_rows["student_id"] == sid]
        A_test = float(test["A"].iloc[0])
        p_lopo = float(np.clip((case_A_sum[cid] - A_test) / (n_case - 1), 1e-6, 1.0 - 1e-6))

        test_counts = parsed_cache.get((cid, sid))
        if test_counts is None:
            test_counts = ast.literal_eval(test["answer_counts"].iloc[0])
            parsed_cache[(cid, sid)] = test_counts
        q_case = _subtract(case_agg[cid], test_counts, gt)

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
        return {"k_rival": np.nan, "k_emp_sub": np.nan, "phi": np.nan,
                "n_test": len(test_alphas), "n_draw": 0, "mc_se": np.nan}

    k_rival = float(np.mean(kappa_draws)) / denom
    k_emp_sub = float(np.mean(test_alphas)) / denom if test_alphas else np.nan
    phi = k_rival / k_emp_sub if (np.isfinite(k_rival) and np.isfinite(k_emp_sub) and k_emp_sub > 0) else np.nan
    mc_se = float(np.sqrt(np.mean(mc_vars) / max(len(mc_vars), 1))) / denom if mc_vars else np.nan

    return {
        "k_rival": k_rival,
        "k_emp_sub": k_emp_sub,
        "phi": phi,
        "n_test": len(test_alphas),
        "n_draw": len(kappa_draws),
        "mc_se": mc_se,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-cases", required=True)
    ap.add_argument("--input-dist", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-sim", type=int, default=100000)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    case = pd.read_parquet(args.input_cases)
    dist = pd.read_parquet(args.input_dist)
    mp = case.drop_duplicates(["axis", "condition", "model", "prompt"])[
        ["axis", "condition", "model", "prompt"]]
    dist = dist.merge(mp, on=["axis", "condition"], how="left")
    dist["cell"] = dist["model"] + "|" + dist["benchmark"] + "|" + dist["prompt"]
    dist["_correct"] = dist["majority_is_correct"].astype(bool)

    cfg = SimpleNamespace(c_fixed=None, c_gpqa=4,
                          aime_c_mode="mean_distinct", aime_c_fixed=None)

    results = {}
    for cell in sorted(dist["cell"].unique()):
        dsub = dist[dist["cell"] == cell].reset_index(drop=True)
        benchmark = dsub["benchmark"].iloc[0]
        K = int(dsub["K"].iloc[0])
        c = _C_for(None, benchmark, dsub, cfg)
        if c <= 1:
            c = 2.0
        p_all = float(dsub["A"].mean())
        denom = (1.0 - p_all) / (c - 1)

        stored_correct = dsub["majority_answer"].astype(str) == dsub["ground_truth"].astype(str)

        argmax_correct = np.array([
            _winner_parseable(
                ast.literal_eval(ac) if isinstance(ac, str) else ac
            ) == str(gt)
            for ac, gt in zip(dsub["answer_counts"], dsub["ground_truth"])
        ])
        argmax_correct = pd.Series(argmax_correct, index=dsub.index)

        no_valid = pd.Series([
            (UP in (ast.literal_eval(ac) if isinstance(ac, str) else ac)) and
            ((ast.literal_eval(ac) if isinstance(ac, str) else ac).get(UP, 0) >= int(k))
            for ac, k in zip(dsub["answer_counts"], dsub["K"])
        ], index=dsub.index)

        w1 = ~stored_correct
        w2 = (~argmax_correct) | no_valid
        w3 = (~argmax_correct) & (~no_valid)

        a1 = _run_arm_rival(dsub, w1, c, K, args.n_sim, rng, denom)
        a2 = _run_arm_rival(dsub, w2, c, K, args.n_sim, rng, denom)
        a3 = _run_arm_rival(dsub, w3, c, K, args.n_sim, rng, denom)

        results[cell] = {
            "null": "rival (LOO per-case preference)",
            "p_run_level": round(p_all, 6),
            "C_options": round(c, 4),
            "denom": round(denom, 6),
            "K": K,
            "arm1_published": {k: round(v, 6) if isinstance(v, float) else v for k, v in a1.items()},
            "arm2_intermediate": {k: round(v, 6) if isinstance(v, float) else v for k, v in a2.items()},
            "arm3_new_main": {k: round(v, 6) if isinstance(v, float) else v for k, v in a3.items()},
            "n_wrong": {"A1": int(w1.sum()), "A2": int(w2.sum()), "A3": int(w3.sum())},
            "n_runs": int(len(dsub)),
            "dA_winner_source": round(a2["phi"] - a1["phi"], 6) if np.isfinite(a2["phi"]) and np.isfinite(a1["phi"]) else None,
            "dU_unparseable": round(a3["phi"] - a2["phi"], 6) if np.isfinite(a3["phi"]) and np.isfinite(a2["phi"]) else None,
            "tot": round(a3["phi"] - a1["phi"], 6) if np.isfinite(a3["phi"]) and np.isfinite(a1["phi"]) else None,
        }

    out = {
        "schema_version": "1.0",
        "generated_by": os.path.basename(__file__),
        "null": "rival (LOO per-case preference, iid_mc_plurality_pref)",
        "args": vars(args),
        "note": (
            "Three-arm convention decomposition under the rival null. "
            "phi = kappa_rival_case / kappa_empirical_subset (same test-run "
            "population on both sides). "
            "p = run-level (gd['A'].mean()), matching committed line 360. "
            "Each arm gets its own MC simulation with the rival null."
        ),
        "cells": results,
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.output}")

    hdr = "{:<40} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}"
    print(hdr.format("cell", "A1_phi", "A2_phi", "A3_phi", "dA", "dU", "tot"))
    print("-" * 90)
    for cell, r in results.items():
        a1p = r["arm1_published"]["phi"]
        a2p = r["arm2_intermediate"]["phi"]
        a3p = r["arm3_new_main"]["phi"]
        da = r["dA_winner_source"]
        du = r["dU_unparseable"]
        tot = r["tot"]
        print(hdr.format(
            cell,
            f"{a1p:.4f}" if a1p is not None else "  -  ",
            f"{a2p:.4f}" if a2p is not None else "  -  ",
            f"{a3p:.4f}" if a3p is not None else "  -  ",
            f"{da:+.4f}" if da is not None else "  -  ",
            f"{du:+.4f}" if du is not None else "  -  ",
            f"{tot:+.4f}" if tot is not None else "  -  ",
        ))


if __name__ == "__main__":
    main()
