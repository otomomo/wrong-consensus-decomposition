#!/usr/bin/env python3
"""Aggregate the 8 genuine fixed-pipeline FROZEN-q bootstrap runs into a single
cascade table, cross-checked against the fixed canonical (results/kappa_rival_preference.json).

Emits experiments/frozen_bootstrap/c2_frozen_fixed/cascade_FIXED_frozen.json with, per cell:
  point (frozen run), canonical (fixed canonical), ci=[lo,hi], boot_se(sd),
  ci_center, within_ci, d_canon, and a contrast to the OLD (copied re-fit) CI.

This is the fix artifact for the C2 "CI = copied re-fit" mismatch: the CIs here
are genuine frozen-q bootstrap intervals centered on the fixed point, NOT the
byte-identical copy of the buggy re-fit CI that c2_cascade_FIXED.json carried.
"""
import argparse, glob, json, os, sys

CELLS = [
    "gpt-4.1|aime|zero_shot",
    "gpt-4.1|gpqa_diamond|zero_shot",
    "gpt-4.1-mini|aime|zero_shot",
    "gpt-4.1-mini|gpqa_diamond|zero_shot",
    "gpt-4.1-mini|aime|chain_of_thought",
    "gpt-4.1-mini|gpqa_diamond|chain_of_thought",
    "gpt-4.1-nano|aime|zero_shot",
    "gpt-4.1-nano|gpqa_diamond|zero_shot",
]
# OLD (copied re-fit) CI that c2_cascade_FIXED.json carried, for contrast only.
OLD_REFIT_CI = {
    "gpt-4.1|aime|zero_shot": [0.7334, 0.8389],
    "gpt-4.1|gpqa_diamond|zero_shot": [0.8773, 0.9518],
    "gpt-4.1-mini|aime|zero_shot": [0.5772, 0.6554],
    "gpt-4.1-mini|gpqa_diamond|zero_shot": [0.7666, 0.8423],
    "gpt-4.1-mini|aime|chain_of_thought": [0.7248, 0.8660],
    "gpt-4.1-mini|gpqa_diamond|chain_of_thought": [0.8690, 0.9768],
    "gpt-4.1-nano|aime|zero_shot": [0.8070, 0.9115],
    "gpt-4.1-nano|gpqa_diamond|zero_shot": [0.8509, 0.9223],
}


def _canon_map(path):
    d = json.load(open(path))
    m = {}
    for c in d["cells"]:
        key = "%s|%s|%s" % (c["model"], c["benchmark"], c["prompt"])
        m[key] = {"phi": c["share_explained_mech"], "n_test": c["n_test_runs"]}
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="verify/c2_frozen_fixed")
    ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--canonical", default="results/kappa_rival_preference.json")
    args = ap.parse_args()

    canon = _canon_map(args.canonical)
    rows, missing = [], []
    for cell in CELLS:
        safe = cell.replace("|", "_").replace("/", "_")
        f = os.path.join(args.out_dir, "c2frozen_%s_B%d.json" % (safe, args.B))
        if not (os.path.exists(f) and os.path.getsize(f) > 0):
            missing.append(cell)
            continue
        o = json.load(open(f))
        pe = o["point_estimate"]
        fb = o["frozen_bootstrap"]
        point = pe["phi"]
        lo, hi = fb["lo_2.5"], fb["hi_97.5"]
        c = canon[cell]
        rows.append({
            "cell": cell,
            "point": round(point, 6),
            "canonical": round(c["phi"], 6),
            "d_canon": round(point - c["phi"], 6),
            "n_test": pe["n_test"],
            "ci": [round(lo, 6), round(hi, 6)],
            "ci_center": round(fb.get("ci_center", (lo + hi) / 2), 6),
            "boot_se_sd": round(fb["sd"], 6),
            "within_ci": bool(lo <= point <= hi),
            "old_refit_ci": OLD_REFIT_CI.get(cell),
        })

    within = sum(1 for r in rows if r["within_ci"])
    out = {
        "schema_version": "1.0",
        "purpose": ("Genuine fixed-pipeline FROZEN-q bootstrap CI (B=%d, n_sim=5000, seed 0). "
                    "Fix for the C2 'CI = copied re-fit' mismatch: CIs are centered on the "
                    "fixed point, not the byte-identical copy of the buggy re-fit CI."
                    % args.B),
        "supersedes": "experiments/frozen_bootstrap/c2_cascade_FIXED.json (carried copied re-fit CIs)",
        "n_pass": within,
        "n_cells": len(rows),
        "all_within_ci": within == len(CELLS) and len(rows) == len(CELLS),
        "max_abs_d_canon": max((abs(r["d_canon"]) for r in rows), default=None),
        "missing": missing,
        "cells": rows,
    }
    outpath = os.path.join(args.out_dir, "cascade_FIXED_frozen.json")
    with open(outpath, "w") as f:
        json.dump(out, f, indent=2)

    print("cell | point | canon | d_canon | CI | within | (old re-fit CI)")
    for r in rows:
        old = r["old_refit_ci"]
        print("%-42s %.4f %.4f %+.4f [%.4f,%.4f] %s  (old %s)" % (
            r["cell"], r["point"], r["canonical"], r["d_canon"],
            r["ci"][0], r["ci"][1], "OK" if r["within_ci"] else "FAIL",
            ("[%.4f,%.4f]" % (old[0], old[1])) if old else "?"))
    print("\n%d/%d within CI, max|d_canon|=%s, missing=%s" % (
        within, len(CELLS), out["max_abs_d_canon"], missing))
    print("wrote %s" % outpath)
    if missing:
        sys.exit(2)


if __name__ == "__main__":
    main()
