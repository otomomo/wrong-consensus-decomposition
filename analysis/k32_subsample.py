#!/usr/bin/env python3
"""Build K=32 subsampled input tables for the canonical phi pipeline.

For every run row (axis, condition, case_id, student_id) in BOTH input tables,
subsample the recorded K=50 votes down to K_SUB=32 without replacement
(seed=0, row order = parquet order), then recompute every derived column the
canonical script (kappa_rival_preference.py) consumes:

  answer_counts (dict, sum=32), total=32, K=32,
  majority_answer   = argmax count, ties -> lexicographically smallest label
  majority_is_correct = (majority_answer == ground_truth)
  C = max(counts)/32,  A = counts[gt]/32,
  n_unparseable = counts.get('_UNPARSEABLE_', 0),
  n_distinct_answers = len(counts)

The subsample is keyed by the full row key so the cases and dist tables stay
consistent. All other columns are copied unchanged.

Usage:
  python3 analysis/k32_subsample.py \
    --input-cases data/raw/case_results_deid.parquet \
    --input-dist  data/raw/answer_distributions_deid.parquet \
    --out-cases   /tmp/k32/cases_k32.parquet \
    --out-dist    /tmp/k32/dist_k32.parquet \
    --k-sub 32 --seed 0
"""
import argparse
import ast
import json

import numpy as np
import pandas as pd

UNPARSEABLE = "_UNPARSEABLE_"


def subsample_counts(counts: dict, k_sub: int, rng: np.random.Generator) -> dict:
    """Draw k_sub votes without replacement from a {label: count} dict."""
    labels = list(counts.keys())
    total = int(sum(counts.values()))
    if total <= k_sub:
        return dict(counts)
    # expand to a label list, draw k_sub distinct positions
    flat = np.repeat(labels, [int(c) for c in counts.values()])
    idx = np.sort(rng.choice(len(flat), size=k_sub, replace=False))
    out = {}
    for lab in flat[idx]:
        out[lab] = out.get(lab, 0) + 1
    return out


def recompute(counts: dict, gt, k: int):
    total = sum(counts.values())
    mx = max(counts.values())
    majority = sorted(l for l, c in counts.items() if c == mx)[0]
    return {
        "answer_counts": json.dumps(counts),
        "total": int(total),
        "K": int(k),
        "majority_answer": majority,
        "majority_is_correct": bool(str(majority) == str(gt)),
        "C": float(mx) / total,
        "A": float(counts.get(str(gt), 0)) / total,
        "n_unparseable": int(counts.get(UNPARSEABLE, 0)),
        "n_distinct_answers": int(len(counts)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-cases", required=True)
    ap.add_argument("--input-dist", required=True)
    ap.add_argument("--out-cases", required=True)
    ap.add_argument("--out-dist", required=True)
    ap.add_argument("--k-sub", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cases = pd.read_parquet(args.input_cases)
    dist = pd.read_parquet(args.input_dist)
    assert len(cases) == len(dist), "row count mismatch between input tables"

    k_orig = int(dist["K"].mode().iloc[0])
    assert (dist["K"] == k_orig).all(), "non-uniform K in dist input"
    assert (cases["K"] == k_orig).all(), "non-uniform K in cases input"
    if k_orig < args.k_sub:
        raise SystemExit(f"k-sub {args.k_sub} >= original K {k_orig}; nothing to do")

    # align the two tables on the full row key (same order guaranteed: both are
    # 5300 rows with unique keys; merge to be safe and preserve dist order)
    key = ["axis", "condition", "case_id", "student_id"]
    ck = cases.set_index(key).loc[dist.set_index(key).index]
    assert (ck["ground_truth"].values == dist["ground_truth"].values).all()

    rng = np.random.default_rng(args.seed)
    n_tie = 0
    new_rows = []
    for i in range(len(dist)):
        counts = ast.literal_eval(dist["answer_counts"].iloc[i])
        sub = subsample_counts(counts, args.k_sub, rng)
        assert sum(sub.values()) == min(k_orig, args.k_sub)
        gt = dist["ground_truth"].iloc[i]
        if gt is not None and not pd.isna(gt):
            gt = str(gt)
        rec = recompute(sub, gt, args.k_sub)
        if max(sub.values()) and list(sub.values()).count(max(sub.values())) > 1:
            n_tie += 1
        new_rows.append(rec)

    newdf = pd.DataFrame(new_rows, index=dist.index)

    out_cases = cases.drop(columns=[c for c in newdf.columns if c in cases.columns])
    out_cases = pd.concat([out_cases, newdf], axis=1)
    out_cases = out_cases.reset_index() if cases.index.name else out_cases
    out_dist = dist.drop(columns=[c for c in newdf.columns if c in dist.columns])
    out_dist = pd.concat([out_dist, newdf], axis=1)

    # ---- invariants -------------------------------------------------------
    for name, df in (("cases", out_cases), ("dist", out_dist)):
        assert (df["total"] == args.k_sub).all(), f"{name}: total != k_sub"
        assert (df["K"] == args.k_sub).all(), f"{name}: K != k_sub"
        assert df["answer_counts"].apply(
            lambda s: sum(ast.literal_eval(s).values())).eq(args.k_sub).all(), \
            f"{name}: answer_counts do not sum to k_sub"
        assert len(df) == len(dist), f"{name}: row count changed"
        assert df[key].duplicated().sum() == 0, f"{name}: duplicate row keys"

    import os
    for path, df in ((args.out_cases, out_cases), (args.out_dist, out_dist)):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        df.to_parquet(path, index=False)

    print(json.dumps({
        "rows": int(len(dist)),
        "K_original": k_orig,
        "K_subsampled": args.k_sub,
        "seed": args.seed,
        "tie_rows": int(n_tie),
        "out_cases": args.out_cases,
        "out_dist": args.out_dist,
    }, indent=2))


if __name__ == "__main__":
    main()
