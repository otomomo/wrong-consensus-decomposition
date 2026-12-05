#!/usr/bin/env python3
"""E1 Branch-B sensitivity: multinomial vs without-replacement (hypergeometric)
subsample model, MEASURED on the 4 E1 cells.

Deviation under audit: design spec (v11_addendum L21, prereg v2.2 L68) said
without-replacement (multivariate hypergeometric); the code
(c6_k_subsample._subsample_counts) uses multinomial (with-replacement). This
driver measures the actual effect of that deviation on the E1 K=32 prediction:
phi_mean and the subsample SD_sub, under BOTH models, same seeds/data/n_sim.

Method (single variable): import c6_decomposition (whose _compute_decomposition
is the E1 prediction engine) and swap its module-level _subsample_counts between
the multinomial original and a true without-replacement variant. Everything else
(LOO preference, MC null, winner, K') is identical, so the ONLY difference is the
subsample model. Both calls use the same seed, so the MC null (seed+1 stream) is
paired across the two models (tighter delta_phi). The analytic tol bound lives in
e1_tol_sensitivity_analytic.py (boot_SE dominates, so this only needs to confirm
the actual SD ratio is < 1, near the FPC 0.606).

No re-freeze: this is a sensitivity readout, not a change to the frozen
prediction (experiments/decomposition/c6_decomposition_v2.json).

Farm mode (many-core): one process per (cell, seed), then merge.
    job:   e1_subsample_sensitivity.py --only-cell C --only-seed S --output chunks/c_S.json
    merge: e1_subsample_sensitivity.py --merge --chunk-dir chunks --output e1_subsample_sensitivity.json

Usage (single machine, all cells):
    python3 analysis/e1_subsample_sensitivity.py \
        --input-cases data/raw/case_results_deid.parquet \
        --input-dist  data/raw/answer_distributions_deid.parquet \
        --output experiments/attribution/e1_subsample_sensitivity.json --seeds 20 --n-sim 100000
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import c6_decomposition as C6  # noqa: E402

E1_CELLS = [
    "gpt-4.1|aime|zero_shot",
    "gpt-4.1|gpqa_diamond|zero_shot",
    "gpt-4.1-mini|aime|zero_shot",
    "gpt-4.1-mini|gpqa_diamond|zero_shot",
]


def _subsample_counts_hyper(counts: dict, K_prime: int, rng) -> dict:
    """True without-replacement (multivariate hypergeometric) subsample.

    Expand the per-run tally into its K individual votes, draw K_prime of them
    without replacement, recount. This is the design-spec model; it differs from
    the code's multinomial only in the with/without-replacement draw.
    """
    K = sum(int(v) for v in counts.values())
    if K_prime >= K:
        return dict(counts)
    votes: list = []
    for lab, cnt in counts.items():
        if cnt and int(cnt) > 0:
            votes.extend([lab] * int(cnt))
    idx = rng.choice(len(votes), size=K_prime, replace=False)
    new: dict = {}
    for i in idx:
        lab = votes[i]
        new[lab] = new.get(lab, 0) + 1
    return new


def _load(args):
    case = pd.read_parquet(args.input_cases)
    dist = pd.read_parquet(args.input_dist)
    mp = case.drop_duplicates(["axis", "condition", "model", "prompt"])[
        ["axis", "condition", "model", "prompt"]]
    dist = dist.merge(mp, on=["axis", "condition"], how="left")
    dist["cell"] = dist["model"] + "|" + dist["benchmark"] + "|" + dist["prompt"]
    cfg = argparse.Namespace(c_fixed=None, c_gpqa=4,
                             aime_c_mode="mean_distinct", aime_c_fixed=None)
    return dist, cfg


def _one(cell: str, seed: int, args, dist, cfg) -> dict:
    dsub = dist[dist["cell"] == cell].reset_index(drop=True)
    if dsub.empty:
        return {"cell": cell, "seed": seed, "error": "cell not found"}
    K_orig = int(dsub["K"].iloc[0])
    c = C6._C_for(None, dsub["benchmark"].iloc[0], dsub, cfg)
    if c <= 1:
        c = 2.0
    rec = {"cell": cell, "seed": seed, "k_prime": args.k_prime, "n_sim": args.n_sim}

    orig = C6._subsample_counts
    try:
        # multinomial (original code)
        C6._subsample_counts = orig
        r_m = C6._compute_decomposition(
            dsub, args.k_prime, c, args.n_sim, seed=seed,
            K_orig=K_orig, orig_winners=None)
        rec["phi_multinomial"] = r_m.get("phi")
        rec["k_emp_multinomial"] = r_m.get("k_emp")
        rec["k_rival_multinomial"] = r_m.get("k_rival")
        # without-replacement (hypergeometric)
        C6._subsample_counts = _subsample_counts_hyper
        r_h = C6._compute_decomposition(
            dsub, args.k_prime, c, args.n_sim, seed=seed,
            K_orig=K_orig, orig_winners=None)
        rec["phi_hyper"] = r_h.get("phi")
        rec["k_emp_hyper"] = r_h.get("k_emp")
        rec["k_rival_hyper"] = r_h.get("k_rival")
    finally:
        C6._subsample_counts = orig  # restore regardless

    for key in ("phi_multinomial", "phi_hyper",
                "k_emp_multinomial", "k_emp_hyper",
                "k_rival_multinomial", "k_rival_hyper"):
        v = rec.get(key)
        if v is not None and isinstance(v, float):
            rec[key] = round(v, 6) if np.isfinite(v) else None
    return rec


def _sd(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.std(vals, ddof=1)) if len(vals) >= 2 else None


def _do_merge(args):
    chunks = sorted(glob.glob(os.path.join(args.chunk_dir, "chunk_*.json")))
    bycell: dict = {}
    for ch in chunks:
        d = json.load(open(ch))
        for r in d.get("records", []):
            bycell.setdefault(r["cell"], {})[r["seed"]] = r
    cells = {}
    for cell in E1_CELLS:
        m = bycell.get(cell, {})
        seeds = sorted(m)
        if not seeds:
            cells[cell] = {"error": "no valid seeds"}
            continue
        ph_m = [m[s].get("phi_multinomial") for s in seeds]
        ph_h = [m[s].get("phi_hyper") for s in seeds]
        fin_m = [v for v in ph_m if v is not None and np.isfinite(v)]
        fin_h = [v for v in ph_h if v is not None and np.isfinite(v)]
        rec = {
            "n_seeds": len(seeds),
            "n_valid_multinomial": len(fin_m),
            "n_valid_hyper": len(fin_h),
            "n_sim": (m[seeds[0]].get("n_sim")),
            "k_prime": (m[seeds[0]].get("k_prime")),
            "phi_mean_multinomial": round(float(np.mean(fin_m)), 6) if fin_m else None,
            "phi_mean_hyper": round(float(np.mean(fin_h)), 6) if fin_h else None,
            "sd_multinomial": round(_sd(fin_m), 6) if len(fin_m) >= 2 else None,
            "sd_hyper": round(_sd(fin_h), 6) if len(fin_h) >= 2 else None,
        }
        if rec["phi_mean_multinomial"] is not None and rec["phi_mean_hyper"] is not None:
            rec["delta_phi_hyper_minus_multinomial"] = round(
                rec["phi_mean_hyper"] - rec["phi_mean_multinomial"], 6)
        if rec["sd_multinomial"] and rec["sd_hyper"] is not None:
            rec["sd_ratio_hyper_over_multinomial"] = round(rec["sd_hyper"] / rec["sd_multinomial"], 5)
        cells[cell] = rec
    out = {
        "schema_version": "1.0",
        "generated_by": "e1_subsample_sensitivity.py --merge",
        "purpose": (
            "Branch-B deviation sensitivity: phi and subsample SD under the "
            "design-spec without-replacement (hypergeometric) model vs the "
            "implemented multinomial model, same seeds/data/n_sim. Confirms the "
            "SD ratio is < 1 (near FPC 0.606) and the point prediction is "
            "unaffected; the tol impact is bounded by e1_tol_sensitivity_analytic.json."
        ),
        "n_chunks": len(chunks),
        "FPC": round((50 - 32) / (50 - 1), 5),
        "FPC_SD_ratio_bound": round(((50 - 32) / (50 - 1)) ** 0.5, 5),
        "cells": cells,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {args.output} ({len(chunks)} chunks)")
    for cell in E1_CELLS:
        c = cells.get(cell, {})
        print(f"  {cell}: phi_m={c.get('phi_mean_multinomial')} phi_h={c.get('phi_mean_hyper')} "
              f"sd_m={c.get('sd_multinomial')} sd_h={c.get('sd_hyper')} "
              f"ratio={c.get('sd_ratio_hyper_over_multinomial')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-cases", required=True)
    ap.add_argument("--input-dist", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n-sim", type=int, default=100000)
    ap.add_argument("--k-prime", type=int, default=32)
    ap.add_argument("--only-cell", default=None)
    ap.add_argument("--only-seed", type=int, default=None)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--chunk-dir", default=None)
    args = ap.parse_args()

    if args.merge:
        if not args.chunk_dir:
            ap.error("--merge requires --chunk-dir")
        _do_merge(args)
        return

    dist, cfg = _load(args)
    if args.only_cell is not None:
        if args.only_seed is None:
            ap.error("--only-cell requires --only-seed in farm mode")
        recs = [_one(args.only_cell, args.only_seed, args, dist, cfg)]
    else:
        recs = [_one(cell, s, args, dist, cfg) for cell in E1_CELLS for s in range(args.seeds)]
    out = {"records": recs, "args": vars(args)}
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {args.output} ({len(recs)} records)")


if __name__ == "__main__":
    main()
