#!/usr/bin/env python3
"""Per-unit gap on bridge data: split-half within-run shared-bias test.

Bridge protocol: one model, one prompt per case, 4 runs × 32 votes.
No "runner" dimension. The within-run equivalent = correlation between
votes within a single run (same model, same prompt, same batch of 32).

Design (v2 protocol, 2026-11-14):
  For each (case idx, run r):
    K=32 votes → random split into half1 (16) and half2 (16), S splits.
    pi_hat_s = empirical freq of half1 (the run's own marginal)
    realized_s = mode share of half2 = max_count / 16
    null_s = E[mode share | multinomial(16, pi_hat_s)], n_sim draws
  Aggregate: phi_SH = mean(null) / mean(realized)
    phi_SH ≈ 1 → votes i.i.d. within run → no within-run excess
    phi_SH < 1 → within-run correlation exists in single-prompt protocol

Output: results/bridge_per_unit_gap.json

Usage:
  python analysis/bridge_per_unit_gap.py \
      --data-dir data/sampled/gpt41 \
      --output results/bridge_per_unit_gap.json \
      --n-sim 20000 --n-splits 30 --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np


def _mode_share(votes: list, K_half: int) -> float:
    """Mode share = max count / K_half."""
    counts = Counter(votes)
    return max(counts.values()) / K_half


def _multinomial_mode_share(pi: np.ndarray, n: int, n_sim: int, rng: np.random.Generator) -> float:
    """E[mode share | multinomial(n, pi)] via Monte Carlo."""
    draws = rng.multinomial(n, pi, size=n_sim)
    modes = draws.max(axis=1)
    return float(modes.mean() / n)


def _cell_per_unit_gap(
    rows: list[dict],
    n_sim: int,
    n_splits: int,
    seed: int,
) -> dict:
    """Compute phi_SH for one cell (model+benchmark)."""
    rng = np.random.default_rng(seed)

    all_realized = []
    all_null = []

    for row in rows:
        votes = row["votes"]
        K = len(votes)
        if K < 4:
            continue  # insufficient votes for split-half
        K_half = K // 2
        if K_half < 1:
            continue
        options = row["options"]
        if options:
            label_to_idx = {opt: i for i, opt in enumerate(options)}
            n_labels_row = len(options)
        else:
            # Open-ended (AIME): label space = distinct votes
            distinct = sorted(set(votes))
            label_to_idx = {v: i for i, v in enumerate(distinct)}
            n_labels_row = len(distinct)
        if n_labels_row < 2:
            continue  # degenerate: all votes identical

        realized_sum = 0.0
        null_sum = 0.0

        for _ in range(n_splits):
            perm = rng.permutation(K)
            half1 = [votes[perm[i]] for i in range(K_half)]
            half2 = [votes[perm[i]] for i in range(K_half, K)]

            # pi_hat from half1
            counts_h1 = Counter(half1)
            pi = np.zeros(n_labels_row)
            for label, cnt in counts_h1.items():
                if label in label_to_idx:
                    pi[label_to_idx[label]] = cnt / K_half
            # normalize
            pi_sum = pi.sum()
            if pi_sum <= 0:
                pi = np.ones(n_labels_row) / n_labels_row
            else:
                pi = pi / pi_sum

            # realized: mode share of half2
            realized_sum += _mode_share(half2, K_half)

            # null: E[mode share | multinomial(K_half, pi)]
            null_sum += _multinomial_mode_share(pi, K_half, n_sim, rng)

        all_realized.append(realized_sum / n_splits)
        all_null.append(null_sum / n_splits)

    mean_realized = float(np.mean(all_realized))
    mean_null = float(np.mean(all_null))
    phi_SH = mean_null / mean_realized if mean_realized > 0 else float("nan")

    # Per-case values for bootstrap
    case_phi = np.array([n / r if r > 0 else np.nan for n, r in zip(all_null, all_realized)])
    case_phi = case_phi[~np.isnan(case_phi)]

    # Case-level bootstrap CI (cluster = valid unit)
    n_units = len(all_realized)
    n_boot = 10000
    boot_rng = np.random.default_rng(seed + 1)
    boot_phis = []
    for _ in range(n_boot):
        idxs = boot_rng.integers(0, n_units, size=n_units)
        b_real = float(np.mean([all_realized[i] for i in idxs]))
        b_null = float(np.mean([all_null[i] for i in idxs]))
        if b_real > 0:
            boot_phis.append(b_null / b_real)
    ci_lo = float(np.percentile(boot_phis, 2.5))
    ci_hi = float(np.percentile(boot_phis, 97.5))

    return {
        "n_cases": len(rows),
        "n_valid_units": n_units,
        "n_runs_per_case": len(set(r.get("run", 0) for r in rows)),
        "K_votes_per_run": K,
        "phi_SH": round(phi_SH, 6),
        "ci_95": [round(ci_lo, 6), round(ci_hi, 6)],
        "mean_realized": round(mean_realized, 6),
        "mean_null": round(mean_null, 6),
        "gap": round(phi_SH - 1.0, 6),
        "gap_interpretation": (
            "phi_SH ≈ 1: votes i.i.d. within run, no within-run excess"
            if abs(phi_SH - 1.0) < 0.01
            else "phi_SH < 1: within-run correlation detected"
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/sampled/gpt41")
    ap.add_argument("--output", default="results/bridge_per_unit_gap.json")
    ap.add_argument("--n-sim", type=int, default=20000)
    ap.add_argument("--n-splits", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    cells = {}
    for fname in sorted(os.listdir(args.data_dir)):
        if not fname.endswith(".jsonl"):
            continue
        path = os.path.join(args.data_dir, fname)
        with open(path) as f:
            rows = [json.loads(line) for line in f]
        # cell name from filename: gpt41_gpt-4.1_gpqa.jsonl → gpt-4.1_gpqa
        cell_name = fname.replace("gpt41_", "").replace(".jsonl", "")
        cells[cell_name] = _cell_per_unit_gap(rows, args.n_sim, args.n_splits, args.seed)
        print(f"  {cell_name}: phi_SH = {cells[cell_name]['phi_SH']:.4f} "
              f"CI [{cells[cell_name]['ci_95'][0]:.4f}, {cells[cell_name]['ci_95'][1]:.4f}]")

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "protocol": "split-half within-run, bridge data (1 model, 4 runs/case, K=32)",
        "n_sim": args.n_sim,
        "n_splits": args.n_splits,
        "seed": args.seed,
        "cells": cells,
        "elapsed_s": round(time.time() - t0, 1),
    }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nDone in {result['elapsed_s']}s → {args.output}")


if __name__ == "__main__":
    main()
