#!/usr/bin/env python3
"""Consolidate the 8 per-cell same-set fixed-preference runs into one
results JSON for Table 11 (tab:dm-sameset, Appendix G).

The fixed-preference null (kappa_rival_preference.py) is re-run once per
cell with --restrict-case-ids set to that cell's DM held-out half, so the
two references are evaluated on an identical case subset. A single global
restrict list is NOT possible: case_ids are shared across models
(same prompt, different model), so a union list would leak other cells'
held-out ids into each cell's test population. Hence 8 runs; this script
extracts the target cell from each run and bundles them.

Self-checks (fail loudly):
  1. Re-derives each cell's held-out half from data/raw with seed 42 using
     the exact split logic of kappa_rival_dispersion.py (same
     rng=default_rng(seed+1) permutation of the >=3-wrong-run cases) and
     asserts it equals the restrict_case_ids recorded in each raw run's
     args field.
  2. Asserts each raw run's target cell has a non-empty valid test
     population and records the population sizes for audit.

Usage:
  python3 analysis/make_pref_sameset.py \
    --input-cases data/raw/case_results_deid.parquet \
    --input-dist  data/raw/answer_distributions_deid.parquet \
    --dm results/p1_dm_sameset_nsim1e5.json \
    --raw-dir results --output results/p1_pref_sameset_nsim1e5.json
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kappa_rival_dispersion import _C_for, _aggregate_labels, _subtract  # noqa: E402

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


def derive_eval_halves(cases: pd.DataFrame, dist: pd.DataFrame,
                       seed: int, c_gpqa: int, aime_c_mode: str,
                       aime_c_fixed) -> dict:
    """Re-derive per-cell held-out case-id sets, exactly as
    kappa_rival_dispersion.py does (var_cases in sorted case_id order,
    rng_split = default_rng(seed+1), first half = fit, rest = eval)."""
    args = argparse.Namespace(seed=seed, min_wrong=1, c_gpqa=c_gpqa,
                              aime_c_mode=aime_c_mode, aime_c_fixed=aime_c_fixed)
    mp = cases.drop_duplicates(["axis", "condition", "model", "prompt"])
    dist = dist.merge(mp[["axis", "condition", "model", "prompt"]],
                      on=["axis", "condition"], how="left")
    dist["_wrong"] = ~dist["majority_is_correct"].astype(bool)
    out = {}
    for (model, benchmark, prompt), _ in cases.groupby(
            ["model", "benchmark", "prompt"], dropna=False):
        dsub = dist[(dist["model"] == model) &
                    (dist["benchmark"] == benchmark) &
                    (dist["prompt"] == prompt)]
        case_agg = {cid: _aggregate_labels(g["answer_counts"])
                    for cid, g in dsub.groupby("case_id")}
        var_cases = []
        for cid, g in dsub.groupby("case_id"):
            w = g[g["_wrong"]]
            if len(w) >= 3:
                gt = str(g["ground_truth"].iloc[0])
                q = _subtract(case_agg[cid], {"": 0.0}, gt)
                var_cases.append((cid, q))
        rng_split = np.random.default_rng(seed + 1)
        order = rng_split.permutation(len(var_cases))
        n_fit = len(var_cases) // 2
        eval_ids = [var_cases[i][0] for i in order[n_fit:]]
        out[(model, benchmark, prompt)] = eval_ids
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-cases", required=True)
    ap.add_argument("--input-dist", required=True)
    ap.add_argument("--dm", required=True,
                    help="the DM same-set run (seed 42) whose held-out "
                         "halves define the shared test subset")
    ap.add_argument("--raw-dir", default="results")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    cases = pd.read_parquet(a.input_cases)
    dist = pd.read_parquet(a.input_dist)
    dm = json.load(open(a.dm))
    dm_args = dm["args"]
    expected = derive_eval_halves(
        cases, dist, seed=dm_args["seed"], c_gpqa=dm_args["c_gpqa"],
        aime_c_mode=dm_args["aime_c_mode"], aime_c_fixed=dm_args.get("aime_c_fixed"))

    cells_out = []
    inputs = []
    for (model, benchmark, prompt) in CELLS:
        safe = f"{model.replace('-', '_')}_{benchmark}_{prompt}"
        raw_path = os.path.join(a.raw_dir,
                                f"p1_pref_sameset_nsim1e5_{safe}.json")
        raw = json.load(open(raw_path))
        inputs.append(os.path.relpath(raw_path))

        # self-check 1: recorded restrict == re-derived held-out half
        rec = raw["args"].get("restrict_case_ids") or ""
        rec_set = set(rec.split(",")) if rec else set()
        exp_set = set(expected[(model, benchmark, prompt)])
        assert rec_set == exp_set, (
            f"{model}/{benchmark}/{prompt}: restrict_case_ids in raw run "
            f"!= re-derived DM held-out half "
            f"({len(rec_set ^ exp_set)} symmetric-difference ids)")

        # self-check 2: target cell present with a valid test population
        tgt = [c for c in raw["cells"]
               if (c["model"], c["benchmark"], c["prompt"])
               == (model, benchmark, prompt)]
        assert len(tgt) == 1, f"target cell missing in {raw_path}"
        tgt = tgt[0]
        assert tgt.get("n_test_runs", 0) > 0, f"empty test population in {raw_path}"
        assert np.isfinite(tgt["share_explained_mech"]), f"no finite phi in {raw_path}"

        c = dict(tgt)
        c["restrict_case_ids"] = sorted(exp_set)
        cells_out.append(c)

    out = {
        "schema_version": "1.0",
        "generated_by": "make_pref_sameset.py",
        "inputs": inputs,
        "note": ("Fixed-preference null re-run on each cell's DM held-out "
                 "half (the identical case subset used by the DM reference "
                 "in the --dm file), so Table 11 compares the two "
                 "references on the same evaluation subset. One restricted "
                 "run per cell (kappa_rival_preference.py "
                 "--restrict-case-ids = held-out half); case_ids are shared "
                 "across models, so a single global restrict list would "
                 "contaminate cells. Restrict sets re-derived from the raw "
                 "data with the DM run's seed and asserted equal to the "
                 "args recorded in each raw run."),
        "cells": cells_out,
    }
    json.dump(out, open(a.output, "w"), indent=1)
    print(f"wrote {a.output} ({len(cells_out)} cells)")


if __name__ == "__main__":
    main()
