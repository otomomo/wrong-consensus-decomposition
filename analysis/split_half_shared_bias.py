#!/usr/bin/env python3
"""Split-half within-run shared-bias test — DONOR-FREE (the project's first
shared-bias measurement free of donor structure).

Problem with any external-donor null (cross or within v1): it carries only ONE
conditioning dimension, so under H0 (true pi_rj = question-structure x runner-structure)
the donor pool is mechanically flatter than the single-question true marginal -> phi<1
arises WITHOUT shared bias. A pooled/within donor null has no discriminative power.

Split-half design (per user Point-5 fix, 2026-11-09). For each (runner r, question j):
  - K votes (answer_counts). Random split into half1 (K/2) and half2 (K/2); repeat S splits.
  - pi_hat_s = half1_s empirical frequency over ITS OWN labels (the runner's own marginal
    on THIS question -> no cross-question label mixing, no difficulty confound, no
    heterogeneity confound: same runner, same question).
  - realized_s = mode share of half2_s = max_count / (K/2).
  - null_s     = E[mode share | multinomial(K/2, pi_hat_s)]  (n_sim draws).
  - realized(r,j) = mean_s(realized_s);  null(r,j) = mean_s(null_s).

Aggregate over (r,j):
  phi_SH = mean(null(r,j)) / mean(realized(r,j)).
    phi_SH < 1  -> realized MORE concentrated than i.i.d.-from-own-marginal -> shared bias.
    phi_SH ~ 1  -> mechanical (votes are i.i.d. from the runner's own marginal).
Runner-clustered bootstrap CI on phi_SH (cluster = runner).

Built-in negative control: E1 cells are mechanical-dominant BY CONSTRUCTION
(RATIO ~ 1.01, no shared bias). A valid instrument gives phi_SH(E1) ~ 1; a flawed one
gives phi_SH(E1) < 1 (like the dead v1 within-arm). C6 < 1 with E1 ~ 1 = mechanism A
(protocol creates real within-run correlation). C6 ~ 1 = mechanism B (phi<1 = mechanical
pooled-donor comparison; rewrite reading, headline number unchanged).

Usage:
  python analysis/split_half_shared_bias.py \
      --input-dist data/raw/answer_distributions_deid.parquet \
      --output results/split_half_<cell>.json --n-sim 20000 --n-splits 30 --seed 0
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd


def _parse_counts(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def _expand(counts):
    votes = []
    for lab, c in counts.items():
        c = int(c)
        if c > 0:
            votes.extend([lab] * c)
    return votes


def _null_mode_share_point(pi: dict, K2: int, n_sim: int, rng) -> float:
    """E[mode share | multinomial(K2, pi)] with pi a POINT estimate (the biased v1 null)."""
    labels = list(pi.keys())
    probs = np.array([max(pi[l], 0.0) for l in labels], dtype=float)
    s = probs.sum()
    if s <= 0:
        return 0.0
    probs = probs / s
    L = len(labels)
    draws = rng.choice(L, size=(n_sim * K2), p=probs).reshape(n_sim, K2)
    idx = draws + np.arange(n_sim)[:, None] * L
    cnt = np.bincount(idx.ravel(), minlength=n_sim * L).reshape(n_sim, L)
    return float((cnt.max(axis=1) / K2).mean())


def _null_mode_share_bayes(c_half1: dict, L_full: list, alpha0: float,
                           K2: int, n_sim: int, rng) -> float:
    """Bayes-consistent null: E_P[E[mode share | multinomial(K2, P)] | half1].

    Prior P ~ Dirichlet(alpha0 * 1_{L_full}); posterior P | half1 ~ Dirichlet(alpha0*1 + c_half1).
    Integrating over the posterior shrinks the max-label frequency toward the mean,
    removing the upward bias of the point-estimate (max-frequency) null.
    """
    L = len(L_full)
    alpha = np.full(L, alpha0, dtype=float)
    for i, lab in enumerate(L_full):
        alpha[i] += c_half1.get(lab, 0)
    tot = 0.0
    for _ in range(n_sim):
        P = rng.dirichlet(alpha)
        draws = rng.multinomial(K2, P)
        tot += draws.max() / K2
    return tot / n_sim


def _one_unit(votes: list, K2: int, n_splits: int, n_sim: int, alpha0: float,
              use_bayes: bool, rng) -> tuple[float, float]:
    real_s, null_s = [], []
    L_full = sorted(set(votes))
    for _ in range(n_splits):
        perm = rng.permutation(len(votes))
        h1, h2 = perm[:K2], perm[K2:]
        c1, c2 = {}, {}
        for i in h1:
            c1[votes[i]] = c1.get(votes[i], 0) + 1
        for i in h2:
            c2[votes[i]] = c2.get(votes[i], 0) + 1
        real_s.append(max(c2.values()) / K2)
        if use_bayes:
            null_s.append(_null_mode_share_bayes(c1, L_full, alpha0, K2, n_sim, rng))
        else:
            pi = {l: c / K2 for l, c in c1.items()}
            null_s.append(_null_mode_share_point(pi, K2, n_sim, rng))
    return float(np.mean(real_s)), float(np.mean(null_s))


def _ensure_cell(d: pd.DataFrame, cases_path: str | None, need_cell: bool) -> pd.DataFrame:
    if "cell" in d.columns or not need_cell:
        return d
    if cases_path is None:
        raise SystemExit("dist has no 'cell' column and --cases not provided")
    case = pd.read_parquet(cases_path)
    mp = case.drop_duplicates(["axis", "condition", "model", "prompt"])[
        ["axis", "condition", "model", "prompt"]]
    d = d.merge(mp, on=["axis", "condition"], how="left")
    d["cell"] = d["model"] + "|" + d["benchmark"] + "|" + d["prompt"]
    return d


def run(input_dist: str, cases_path: str | None, cell: str | None,
        n_sim: int, n_splits: int, seed: int, min_K: int,
        alpha0: float = 1.0, use_bayes: bool = True) -> dict:
    """Compute phi_SH for a cell (or whole dist) with runner-clustered bootstrap CI.

    Sampling conventions (rule-19a): the per-vote null draws live in
    _null_mode_share_point (multinomial, WITH replacement) and _null_mode_share_bayes
    (Dirichlet posterior + multinomial, WITH replacement). The bootstrap at the end
    resamples RUNNERS (not votes) WITH replacement (cluster bootstrap) -- a different
    object than the vote draws, named here so the lint gate can distinguish it.
    """
    d = _ensure_cell(pd.read_parquet(input_dist), cases_path, need_cell=(cell is not None))
    if cell is not None:
        d = d[d["cell"] == cell]
    d = d.reset_index(drop=True)
    cell_label = cell if cell is not None else "WHOLE_DIST"
    _empty = {"cell": cell_label, "n_units": 0, "n_runners": 0, "phi_sh": None}
    if d.empty:
        return _empty
    rng_base = np.random.default_rng(seed)
    realized_list, null_list, runner_ids, case_ids = [], [], [], []
    k2_vals = []
    n_skipped_degenerate = 0
    for (rid, cid), g in d.groupby(["student_id", "case_id"]):
        counts = _parse_counts(g.iloc[0]["answer_counts"])
        K = sum(int(c) for c in counts.values())
        K2 = K // 2
        if K < min_K or K2 < 2:
            # degenerate row (e.g. K=1 anomaly) -> skip; do NOT silently pad
            n_skipped_degenerate += 1
            continue
        votes = _expand(counts)
        if len(votes) != K:
            n_skipped_degenerate += 1
            continue
        rng = np.random.default_rng(rng_base.integers(0, 2**31))
        real, nul = _one_unit(votes, K2, n_splits, n_sim, alpha0, use_bayes, rng)
        realized_list.append(real)
        null_list.append(nul)
        k2_vals.append(K2)
        runner_ids.append(rid)
        case_ids.append(cid)
    if not realized_list:
        return {**_empty, "n_skipped_degenerate": n_skipped_degenerate}
    realized = np.array(realized_list)
    null = np.array(null_list)
    phi_sh = float(np.mean(null) / np.mean(realized))
    # runner-clustered bootstrap
    uniq_r = sorted(set(runner_ids))
    byr = {r: {"real": [], "null": []} for r in uniq_r}
    for r, re, nu, rid in zip(runner_ids, realized_list, null_list, runner_ids):
        byr[rid]["real"].append(re)
        byr[rid]["null"].append(nu)
    rngb = np.random.default_rng(seed + 1000)
    boots = np.empty(5000)
    for b in range(5000):
        samp = rngb.choice(uniq_r, size=len(uniq_r), replace=True)
        re = np.concatenate([byr[r]["real"] for r in samp])
        nu = np.concatenate([byr[r]["null"] for r in samp])
        boots[b] = nu.mean() / re.mean()
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return {
        "cell": cell_label,
        "K2": int(round(float(np.mean(k2_vals)))),
        "phi_sh": phi_sh, "ci_clustered": ci,
        "mean_realized": float(realized.mean()), "mean_null": float(null.mean()),
        "excess_concentration": float(realized.mean() - null.mean()),
        "n_units": len(realized_list), "n_runners": len(uniq_r),
        "n_skipped_degenerate": n_skipped_degenerate,
        "n_sim": n_sim, "n_splits": n_splits, "seed": seed,
        "null": "bayes_dirichlet" if use_bayes else "point_maxfreq",
        "alpha0": alpha0 if use_bayes else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dist", required=True)
    ap.add_argument("--cases", default=None,
                    help="optional cases parquet (to build the cell column via axis/condition merge)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--cell", default=None,
                    help="cell key (model|benchmark|prompt); omit to use the whole dist (E1 per-cell files)")
    ap.add_argument("--n-sim", type=int, default=20000)
    ap.add_argument("--n-splits", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-K", type=int, default=8)
    ap.add_argument("--null", choices=["bayes", "point"], default="bayes",
                    help="bayes = Dirichlet posterior null (clean); point = max-frequency null (v1, biased)")
    ap.add_argument("--alpha0", type=float, default=1.0,
                    help="Dirichlet prior mass per label for the bayes null (uniform prior)")
    args = ap.parse_args()

    t0 = time.time()
    res = run(args.input_dist, args.cases, args.cell, args.n_sim, args.n_splits,
              args.seed, args.min_K, alpha0=args.alpha0,
              use_bayes=(args.null == "bayes"))
    res.update({"script": "analysis/split_half_shared_bias.py",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "wall_s": round(time.time() - t0, 1)})
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    phi = res["phi_sh"]
    phi_s = f"{phi:.4f}" if phi is not None else "NA"
    ci = res.get("ci_clustered")
    ci_s = f"[{ci[0]:.4f},{ci[1]:.4f}]" if ci else "NA"
    print(f"[{res['cell']}] phi_SH={phi_s} CI={ci_s} n={res['n_units']} "
          f"runners={res['n_runners']} ({res['wall_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
