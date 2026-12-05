#!/usr/bin/env python3
"""E1 tolerance-band input: empirical SD_sub of phi across K-subsample replicates.

The E1 prereg tolerance band is 1.96*sqrt(SD_sub^2 + boot_SE^2). The v2.1 prereg
used SD_sub=0.015 with no provenance. This script gives it a source: it reuses the
same deterministic _compute_decomposition(...) that produced the E1 predictions
(c6_decomposition.py at K=32), runs it across 20 seeds, and reports the per-cell
sample SD of phi.

Why a separate script: c6_decomposition.py stores only the 20-seed MEAN (phi_mean),
not the per-seed phi or the SD, and it always computes every K target for every
cell. We only need K=32 for the 4 E1 cells, and we do not want to regenerate (and
possibly perturb) the prediction artifact experiments/decomposition/c6_decomposition_v2.json

phi is a pure function of (dsub, K_prime, c, n_sim, seed); it does not depend on
orig_winners (that only feeds winner_flip_rate), so we pass None.

Sanity: run with --n-sim 100000 (the value recorded in c6_decomposition_v2.json)
and the phi_mean column reproduces that artifact's K=32 phi_mean
(0.788506 / 0.942929 / 0.61648 / 0.812652) to rounding.

Farm mode (for a many-core box): one process per (cell, seed), then merge.
  single job:  e1_sdsub.py --only-cell C --only-seed S --output chunks/c_S.json
  merge:       e1_sdsub.py --merge --chunk-dir chunks --output e1_sdsub.json

Reads:  data/raw/case_results_deid.parquet, data/raw/answer_distributions_deid.parquet
Output: e1_sdsub.json  (per-cell phi_per_seed, phi_mean, phi_sd, n_seeds, n_sim)
"""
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

from c6_decomposition import _compute_decomposition, _C_for  # noqa: E402

E1_CELLS = [
    "gpt-4.1|aime|zero_shot",
    "gpt-4.1|gpqa_diamond|zero_shot",
    "gpt-4.1-mini|aime|zero_shot",
    "gpt-4.1-mini|gpqa_diamond|zero_shot",
]

PURPOSE = (
    "E1 tolerance-band input: SD_sub = sample SD of phi across the C6 "
    "K-subsample replicates (c6_decomposition at K=32, seeds 0..N-1). "
    "phi is a pure function of (dsub, K', c, n_sim, seed); orig_winners "
    "(flip tracking only) is omitted. Noise-accounting input, NOT a paper "
    "number; the predictions come from experiments/decomposition/c6_decomposition_v2.json and "
    "are unchanged."
)


def _load_dist(args):
    case = pd.read_parquet(args.input_cases)
    dist = pd.read_parquet(args.input_dist)
    mp = case.drop_duplicates(
        ["axis", "condition", "model", "prompt"])[
        ["axis", "condition", "model", "prompt"]]
    dist = dist.merge(mp, on=["axis", "condition"], how="left")
    dist["cell"] = dist["model"] + "|" + dist["benchmark"] + "|" + dist["prompt"]
    cfg = argparse.Namespace(c_fixed=None, c_gpqa=4,
                             aime_c_mode="mean_distinct", aime_c_fixed=None)
    return dist, cfg


def _one_cell_seed(cell, seed, args, dist, cfg):
    dsub = dist[dist["cell"] == cell].reset_index(drop=True)
    if dsub.empty:
        return {"cell": cell, "seed": seed, "phi": None, "error": "cell not found"}
    K_orig = int(dsub["K"].iloc[0])
    c = _C_for(None, dsub["benchmark"].iloc[0], dsub, cfg)
    if c <= 1:
        c = 2.0
    r = _compute_decomposition(
        dsub, args.k_prime, c, args.n_sim,
        seed=seed, K_orig=K_orig, orig_winners=None)
    phi = r.get("phi", np.nan)
    return {"cell": cell, "seed": seed,
            "k_prime": args.k_prime, "n_sim": args.n_sim,
            "phi": round(float(phi), 6) if np.isfinite(phi) else None}


def _sd(vals):
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.std(vals, ddof=1)) if len(vals) >= 2 else None


def _do_merge(args):
    chunks = sorted(glob.glob(os.path.join(args.chunk_dir, "chunk_*.json")))
    bycell = {}
    for ch in chunks:
        d = json.load(open(ch))
        for rec in d.get("records", []):
            bycell.setdefault(rec["cell"], {})[rec["seed"]] = rec.get("phi")
    cells = {}
    for cell in E1_CELLS:
        m = bycell.get(cell, {})
        seeds = sorted(m)
        phis = [m[s] for s in seeds if m[s] is not None]
        if not phis:
            cells[cell] = {"error": "no valid seeds"}
            continue
        phis_f = [float(p) for p in phis]
        cells[cell] = {
            "n_seeds": len(seeds),
            "n_valid": len(phis_f),
            "n_sim": None,
            "phi_per_seed": [m[s] for s in seeds],
            "phi_mean": round(float(np.mean(phis_f)), 6),
            "phi_sd": round(_sd(phis_f), 6),
        }
    # record n_sim from any chunk
    n_sim = None
    if chunks:
        n_sim = json.load(open(chunks[0])).get("args", {}).get("n_sim")
    for cell in cells:
        cells[cell]["n_sim"] = n_sim
    out = {
        "schema_version": "1.0",
        "generated_by": "e1_sdsub.py --merge",
        "purpose": PURPOSE,
        "n_chunks": len(chunks),
        "args": {k: getattr(args, k, None) for k in
                 ("n_sim", "k_prime", "seeds", "chunk_dir")},
        "cells": cells,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {args.output} ({len(chunks)} chunks)")
    for cell in E1_CELLS:
        cc = cells.get(cell, {})
        print(f"  {cell}: sd={cc.get('phi_sd')} mean={cc.get('phi_mean')} "
              f"n_valid={cc.get('n_valid')}/{cc.get('n_seeds')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-cases", required=True)
    ap.add_argument("--input-dist", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n-sim", type=int, default=100000,
                    help="MC draws per replicate; 100000 matches c6_decomposition_v2.json "
                         "and reproduces the prediction mean (sanity check).")
    ap.add_argument("--k-prime", type=int, default=32)
    ap.add_argument("--only-cell", default=None, help="farm: single cell")
    ap.add_argument("--only-seed", type=int, default=None, help="farm: single seed")
    ap.add_argument("--merge", action="store_true",
                    help="merge chunk_*.json from --chunk-dir into the final artifact")
    ap.add_argument("--chunk-dir", default=None,
                    help="farm: directory of chunk_*.json files")
    args = ap.parse_args()

    if args.merge:
        if not args.chunk_dir:
            ap.error("--merge requires --chunk-dir")
        _do_merge(args)
        return

    dist, cfg = _load_dist(args)
    if args.only_cell is not None:
        if args.only_seed is None:
            ap.error("--only-cell requires --only-seed in farm mode")
        recs = [_one_cell_seed(args.only_cell, args.only_seed, args, dist, cfg)]
    else:
        recs = []
        for cell in E1_CELLS:
            for s in range(args.seeds):
                recs.append(_one_cell_seed(cell, s, args, dist, cfg))
    out = {"records": recs, "args": vars(args), "purpose": PURPOSE}
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    byc = {}
    for r in recs:
        byc.setdefault(r["cell"], []).append(r.get("phi"))
    for cell in byc:
        ps = [p for p in byc[cell] if p is not None]
        if ps:
            print(f"  {cell}: {len(ps)} seeds, phi_mean={float(np.mean(ps)):.6f}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
