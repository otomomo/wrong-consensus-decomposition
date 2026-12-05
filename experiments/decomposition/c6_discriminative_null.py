#!/usr/bin/env python3
"""C6 κ-rival DISCRIMINATIVE null: within-runner vs cross-runner donor pools.

Purpose (Revision 6, 2026-11-09): C6's φ<1 (excess consistency) is computed with a
CROSS-RUNNER donor pool — for a wrong test run (case cid, runner sid), the rival null
draws K i.i.d. voters whose (p, q) are estimated from the SAME case's OTHER (heterogeneous)
runners. Because those runners are heterogeneous, that pool's marginal mode share is
mechanically low, so the cross-runner null may be an artifact of runner heterogeneity
rather than evidence of within-run shared deviation. This script computes TWO nulls that
differ ONLY in the donor pool, both calling the SAME core null
(kappa_rival_preference.iid_mc_plurality_pref) at the SAME c/K/n_sim/seed:

  cross   (同脚本臂)   donor = the case's OTHER runners' votes   (p_lopo, q_case)
                        -- reproduces c6_decomposition.py.
  within  (判别臂)     donor = the test RUNNER's OTHER cases' votes (p_within, q_runner)
                        -- per-runner marginal; isolates whether a single runner's
                           samples are more concentrated than that runner's own marginal.

Headline:
    ratio_within_over_cross = φ_within / φ_cross.
Interpretation (data decides; both outcomes publishable):
  ratio ≈ 1    → within ≈ cross → cross-runner low-φ is NOT a heterogeneity artifact;
               within-run shared deviation survives (C6 headline holds).
  ratio >> 1   → within much more concentrated → cross-runner low-φ is a heterogeneity
               artifact; under the standardized protocol the samples are i.i.d.-marginal
               (C6 headline re-scoped).

Data: data/raw/case_results_deid.parquet + answer_distributions_deid.parquet (C6 canonical
crossover design). `dist` is the workhorse: one row per (runner, case) with the run's
answer_counts dict, A, C, majority_is_correct, ground_truth. cell = model|benchmark|prompt
after the (axis,condition)->(model,prompt) merge (mirrors c6_decomposition.py).

Usage:
  python analysis/c6_discriminative_null.py \
      --input-cases data/raw/case_results_deid.parquet \
      --input-dist  data/raw/answer_distributions_deid.parquet \
      --output      experiments/decomposition/c6_discriminative_null.json \
      --cells "gpt-4.1-mini|aime|zero_shot" --n-sim 50000 --seed 0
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


def _parse_counts(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def _compute_discriminative(dsub, c, n_sim, seed):
    """Compute φ for BOTH the cross-runner and within-runner nulls on the wrong test rows.

    Mirrors c6_decomposition._compute_decomposition for the cross arm; adds the within arm
    (donor = the test runner's own other cases). Only p and q differ between arms.
    """
    # per-case aggregates (cross donor): over all runners on the case
    case_ids = sorted(dsub["case_id"].unique())
    case_agg, case_A_sum, n_case = {}, {}, {}
    for cid in case_ids:
        g = dsub[dsub["case_id"] == cid]
        case_agg[cid] = _aggregate_labels(g["answer_counts"])
        case_A_sum[cid] = float(g["A"].sum())
        n_case[cid] = int(len(g))

    # per-runner aggregates (within donor): over all cases of the runner
    runner_ids = sorted(dsub["student_id"].unique())
    runner_agg, runner_A_sum, n_runner = {}, {}, {}
    for sid in runner_ids:
        g = dsub[dsub["student_id"] == sid]
        runner_agg[sid] = _aggregate_labels(g["answer_counts"])
        runner_A_sum[sid] = float(g["A"].sum())
        n_runner[sid] = int(len(g))

    rng_mc = np.random.default_rng(seed + 1)

    # wrong test rows (usable for cross: case has >=2 runs; within: runner has >=2 cases)
    wrong = dsub[dsub["majority_is_correct"] == False]  # noqa: E712
    test_alphas = []
    cross_draws, within_draws = [], []
    for _, r in wrong.iterrows():
        cid, sid = r["case_id"], r["student_id"]
        if n_case[cid] < 2 or n_runner[sid] < 2:
            continue
        gt = str(r["ground_truth"])
        A_test = float(r["A"])
        tc = _parse_counts(r["answer_counts"])
        test_alphas.append(float(r["C"]))
        # cross donor: other runners on this case
        p_cross = float(np.clip((case_A_sum[cid] - A_test) / (n_case[cid] - 1),
                                1e-6, 1.0 - 1e-6))
        q_cross = _subtract(case_agg[cid], tc, gt)
        if q_cross:
            mc_c = iid_mc_plurality_pref(p_cross, int(c), int(r["K"]), n_sim,
                                         q_cross, gt, rng_mc, tie_break="argmin")
            if mc_c["n_wrong"] > 0 and np.isfinite(mc_c["E_alpha_given_wrong"]):
                cross_draws.append(float(mc_c["E_alpha_given_wrong"]))
        # within donor: this runner's other cases
        p_within = float(np.clip((runner_A_sum[sid] - A_test) / (n_runner[sid] - 1),
                                 1e-6, 1.0 - 1e-6))
        q_within = _subtract(runner_agg[sid], tc, gt)
        if q_within:
            mc_w = iid_mc_plurality_pref(p_within, int(c), int(r["K"]), n_sim,
                                         q_within, gt, rng_mc, tie_break="argmin")
            if mc_w["n_wrong"] > 0 and np.isfinite(mc_w["E_alpha_given_wrong"]):
                within_draws.append(float(mc_w["E_alpha_given_wrong"]))

    if not test_alphas or not cross_draws:
        return {"phi_cross": np.nan, "phi_within": np.nan, "ratio": np.nan,
                "n_test": len(test_alphas), "n_cross": len(cross_draws),
                "n_within": len(within_draws)}
    p_all = float(dsub["A"].mean())
    denom = (1.0 - p_all) / (c - 1)
    k_emp_raw = float(np.mean(test_alphas))
    k_cross_raw = float(np.mean(cross_draws))
    k_within_raw = float(np.mean(within_draws)) if within_draws else np.nan
    k_emp = k_emp_raw / denom
    k_cross = k_cross_raw / denom
    k_within = k_within_raw / denom if np.isfinite(k_within_raw) else np.nan
    phi_cross = k_cross / k_emp
    phi_within = k_within / k_emp if np.isfinite(k_within) else np.nan
    ratio = phi_within / phi_cross if (np.isfinite(phi_within) and phi_cross > 0) else np.nan
    return {
        "phi_cross": phi_cross, "phi_within": phi_within,
        "ratio_within_over_cross": ratio,
        "k_emp": k_emp, "k_cross": k_cross, "k_within": k_within,
        "k_emp_raw": k_emp_raw, "k_cross_raw": k_cross_raw, "k_within_raw": k_within_raw,
        "p_all": p_all, "denom": denom,
        "n_test": len(test_alphas), "n_cross": len(cross_draws),
        "n_within": len(within_draws),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-cases", required=True)
    ap.add_argument("--input-dist", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--cells", type=str, default=None)
    ap.add_argument("--n-sim", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--c-gpqa", type=int, default=4)
    ap.add_argument("--aime-c-mode", default="mean_distinct")
    args = ap.parse_args()

    case = pd.read_parquet(args.input_cases)
    dist = pd.read_parquet(args.input_dist)
    mp = case.drop_duplicates(["axis", "condition", "model", "prompt"])[
        ["axis", "condition", "model", "prompt"]]
    dist = dist.merge(mp, on=["axis", "condition"], how="left")
    dist["cell"] = dist["model"] + "|" + dist["benchmark"] + "|" + dist["prompt"]

    cfg = argparse.Namespace(c_fixed=None, c_gpqa=args.c_gpqa,
                             aime_c_mode=args.aime_c_mode, aime_c_fixed=None)

    all_cells = sorted(dist["cell"].unique())
    target = [c.strip() for c in args.cells.split(",")] if args.cells else all_cells

    results = {}
    for cell in target:
        dsub = dist[dist["cell"] == cell].reset_index(drop=True)
        if dsub.empty:
            continue
        benchmark = dsub["benchmark"].iloc[0]
        K_orig = int(dsub["K"].iloc[0])
        c = _C_for(None, benchmark, dsub, cfg)
        if c <= 1:
            c = 2.0
        t0 = time.time()
        res = _compute_discriminative(dsub, c, args.n_sim, args.seed)
        res.update({"cell": cell, "benchmark": benchmark, "K_original": K_orig,
                    "C": c, "n_sim": args.n_sim, "seed": args.seed,
                    "n_runners": int(dsub["student_id"].nunique()),
                    "n_cases": int(dsub["case_id"].nunique()),
                    "time_s": round(time.time() - t0, 1)})
        results[cell] = res
        print(f"  [{cell}] K={K_orig} C={c:.3f} "
              f"phi_cross={res['phi_cross']:.4f} phi_within={res['phi_within']:.4f} "
              f"ratio_within_over_cross={res['ratio_within_over_cross']:.4f} "
              f"(n_cross={res['n_cross']}, n_within={res['n_within']}, {res['time_s']:.0f}s)",
              flush=True)

    out = {
        "schema_version": "1.0",
        "generated": "2026-11-09",
        "null": "rival (LOO preference) — cross-runner vs within-runner donor pools",
        "purpose": (
            "C6 discriminative: does the cross-runner low-φ reflect within-run shared "
            "deviation, or is it an artifact of cross-runner heterogeneity? "
            "ratio_within_over_cross isolates the effect."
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
