#!/usr/bin/env python3
"""Matched-marginal placebo for the split-half within-run shared-bias instrument.

Why a placebo (the concentration-regime hole, 2026-11-09).
  The split-half instrument (split_half_shared_bias.py) has a residual bias that is
  CONCENTRATION-DEPENDENT: the Bayes-null under-prediction of realized mode-share grows
  with the peakedness of the marginal (winner's-curse headroom). E1 (the negative control)
  is calibrated in a DISPERSED marginal regime (max share ~0.3); C6 runs are CONCENTRATED
  (max share 0.4-0.7). The E1-calibrated bias level does NOT auto-transfer to C6's regime.
  If the miscalibration grows with concentration, C6 AIME's gap is the signature of
  miscalibration, not clustering -- and the E1 control structurally cannot exclude that
  (E1 has no C6 concentration spectrum).

The matched-marginal placebo closes that channel. Per (runner r, question j), resample a
pseudo-run IID from the SAME marginal as the real run (own-marginal) or from the case-pooled
marginal (pooled-case, a second concentration calibration point), run the EXACT same
split-half pipeline, and take the paired difference:

    d_own    = phi_SH(real) - phi_SH(pseudo_own)      [same concentration, zero within-run corr by construction]
    d_pooled = phi_SH(real) - phi_SH(pseudo_pooled)   [second concentration point]

The pseudo shares the real's concentration regime point-by-point but has ZERO within-run
correlation (iid resampling). So the concentration miscalibration is DIFFERENCED OUT and the
residual is the pure within-run correlation (shared-bias) signal.

Pre-registered decision (d_own primary, d_pooled cross-check):
  d_own CI excludes 0 (negative) -> tail REAL (within-run correlation).
  d_own CI contains 0            -> pure mechanical (deficit = concentration miscalibration).
  d_own positive                 -> reverse clustering (report it, do not force a verdict).
  own vs pooled split            -> informative: the miscalibration is concentration-dependent.

Placebo self-null check: for the E1 no-bias cells, d_own MUST land at 0 (real and pseudo both
have zero within-run correlation -> no excess). If E1 d_own != 0, the placebo is itself biased.

Replacement-model conventions (rule-19a lint gate applies):
  - real thinning (matched-K): WITHOUT replacement -- a fixed subset of the actual votes,
    preserving their within-run structure (hypergeometric-like).
  - pseudo draw: WITH replacement -- a fresh iid sample from the empirical marginal
    (multinomial). This is the null that BREAKS within-run correlation.

Usage:
  python analysis/split_half_placebo.py \
      --input-dist data/raw/answer_distributions_deid.parquet \
      --cases data/raw/case_results_deid.parquet \
      --cell gpt-4.1-mini|aime|zero_shot \
      --output results/split_half_placebo_<cell>.json --n-sim 20000 --n-splits 30 --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from split_half_shared_bias import (
    _parse_counts, _expand, _ensure_cell,
    _null_mode_share_bayes, _null_mode_share_point,
)


def _resample_with_replacement(counts: dict, K: int, rng) -> list:
    """Draw K votes IID WITH replacement from the empirical frequency `counts` (multinomial).

    Replacement model: multinomial (WITH replacement). This is the NULL draw -- a fresh iid
    sample from the marginal that has ZERO within-run correlation by construction."""
    labels = [l for l, c in counts.items() if int(c) > 0]
    if not labels:
        return []
    probs = np.array([int(counts[l]) for l in labels], dtype=float)
    probs = probs / probs.sum()
    idx = rng.choice(len(labels), size=K, p=probs)
    return [labels[i] for i in idx]


def _thin_without_replacement(votes: list, K: int, rng) -> list:
    """Select K of the actual votes WITHOUT replacement (a fixed subset, hypergeometric-like).

    Replacement model: WITHOUT replacement. Preserves the real votes' within-run structure
    (no iid resampling), so the matched-K real arm keeps any within-run correlation while
    matching E1's K. Used only when len(votes) >= K."""
    K = min(K, len(votes))
    idx = rng.choice(len(votes), size=K, replace=False)
    return [votes[i] for i in idx]


def _one_unit_phi(votes: list, K2: int, n_splits: int, n_sim: int, alpha0: float,
                  use_bayes: bool, rng) -> tuple[float, float] | None:
    """Return (mean_s(realized_s), mean_s(null_s)); None if degenerate.

    Aggregation is done by the caller (per-unit ratio vs pooled ratio) so both can be
    self-null-checked against the no-bias E1 control."""
    if K2 < 2 or len(votes) < 2 * K2:
        return None
    L_full = sorted(set(votes))
    real_s, null_s = [], []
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
    re, nu = float(np.mean(real_s)), float(np.mean(null_s))
    if re <= 0 or nu <= 0:
        return None
    return re, nu


def _pooled_phi(real_list, null_list):
    s_re, s_nu = sum(real_list), sum(null_list)
    return (s_nu / s_re) if s_re > 0 else None


def _cluster_ci(deltas: list, runners: list, seed: int, B: int = 5000) -> list:
    """Runner-clustered bootstrap CI on the mean of paired deltas."""
    uniq_r = sorted(set(runners))
    byr = {r: [] for r in uniq_r}
    for d, r in zip(deltas, runners):
        byr[r].append(d)
    rng = np.random.default_rng(seed + 777)
    boots = np.empty(B)
    for b in range(B):
        samp = rng.choice(uniq_r, size=len(uniq_r), replace=True)
        if samp.size == 0:
            boots[b] = 0.0
            continue
        vals = np.concatenate([byr[r] for r in samp])
        boots[b] = vals.mean()
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def _process_chunk(units, params):
    """Worker: compute the per-unit (realized, null) lists for a chunk of units.

    Top-level + picklable so ProcessPoolExecutor can dispatch chunks across cores.
    Each unit's arms (real / own / pooled / matchedK real / matchedK pseudo) are computed
    with the SAME per-unit seed (aligned split structure); arms are independent across units.
    """
    n_sim, n_splits, alpha0, use_bayes, K_matched = params
    out = {"runners": [], "R_real": [], "N_real": [], "R_own": [], "N_own": [],
           "R_pooled": [], "N_pooled": [], "R_mk": [], "N_mk": [], "R_mk_p": [],
           "N_mk_p": [], "n_matched_used": 0}
    for (rid, cid, counts, K, K2, pooled_counts, seed_unit) in units:
        votes_real = _expand(counts)
        real_rn = _one_unit_phi(votes_real, K2, n_splits, n_sim, alpha0, use_bayes,
                                np.random.default_rng(seed_unit))
        if real_rn is None:
            continue
        out["runners"].append(rid)
        out["R_real"].append(real_rn[0]); out["N_real"].append(real_rn[1])

        votes_own = _resample_with_replacement(counts, K, np.random.default_rng(seed_unit))
        own_rn = _one_unit_phi(votes_own, K2, n_splits, n_sim, alpha0, use_bayes,
                               np.random.default_rng(seed_unit))
        if own_rn is not None:
            out["R_own"].append(own_rn[0]); out["N_own"].append(own_rn[1])

        votes_pooled = _resample_with_replacement(pooled_counts, K,
                                                  np.random.default_rng(seed_unit))
        pooled_rn = _one_unit_phi(votes_pooled, K2, n_splits, n_sim, alpha0, use_bayes,
                                  np.random.default_rng(seed_unit))
        if pooled_rn is not None:
            out["R_pooled"].append(pooled_rn[0]); out["N_pooled"].append(pooled_rn[1])

        if K_matched and K >= K_matched and K_matched // 2 >= 2:
            Km2 = K_matched // 2
            real_thin = _thin_without_replacement(votes_real, K_matched,
                                                  np.random.default_rng(seed_unit))
            mk_rn = _one_unit_phi(real_thin, Km2, n_splits, n_sim, alpha0, use_bayes,
                                  np.random.default_rng(seed_unit))
            pseudo_km = _resample_with_replacement(counts, K_matched,
                                                   np.random.default_rng(seed_unit))
            mkp_rn = _one_unit_phi(pseudo_km, Km2, n_splits, n_sim, alpha0, use_bayes,
                                   np.random.default_rng(seed_unit))
            if mk_rn is not None and mkp_rn is not None:
                out["R_mk"].append(mk_rn[0]); out["N_mk"].append(mk_rn[1])
                out["R_mk_p"].append(mkp_rn[0]); out["N_mk_p"].append(mkp_rn[1])
                out["n_matched_used"] += 1
    return out


def run(input_dist: str, cases_path: str | None, cell: str | None,
        n_sim: int, n_splits: int, seed: int, min_K: int,
        alpha0: float = 1.0, use_bayes: bool = True,
        K_matched: int | None = 32, n_jobs: int = 1) -> dict:
    d = _ensure_cell(pd.read_parquet(input_dist), cases_path, need_cell=(cell is not None))
    if cell is not None:
        d = d[d["cell"] == cell]
    d = d.reset_index(drop=True)
    cell_label = cell if cell is not None else "WHOLE_DIST"
    if d.empty:
        return {"cell": cell_label, "n_units": 0, "note": "empty"}

    # case-pooled empirical marginal (union of all runs' labels for that case)
    pooled_by_case: dict = {}
    for cid, g in d.groupby("case_id"):
        tot: dict = {}
        for _, row in g.iterrows():
            for lab, c in _parse_counts(row["answer_counts"]).items():
                tot[lab] = tot.get(lab, 0) + int(c)
        pooled_by_case[cid] = tot

    # build the unit list (one row per runner x case)
    rng_base = np.random.default_rng(seed)
    units = []
    n_skipped = 0
    for (rid, cid), g in d.groupby(["student_id", "case_id"]):
        counts = _parse_counts(g.iloc[0]["answer_counts"])
        K = sum(int(c) for c in counts.values())
        if K < min_K or K // 2 < 2:
            n_skipped += 1
            continue
        votes_real = _expand(counts)
        if len(votes_real) != K:
            n_skipped += 1
            continue
        seed_unit = int(rng_base.integers(0, 2**31))
        units.append((rid, cid, counts, K, K // 2, pooled_by_case[cid], seed_unit))

    n_jobs = max(1, int(n_jobs))
    params = (n_sim, n_splits, alpha0, use_bayes, K_matched)
    if n_jobs > 1 and len(units) >= 2:
        from concurrent.futures import ProcessPoolExecutor
        from functools import partial
        chunk = max(1, (len(units) + n_jobs - 1) // n_jobs)
        chunks = [units[i:i + chunk] for i in range(0, len(units), chunk)]
        with ProcessPoolExecutor(max_workers=min(n_jobs, len(chunks))) as ex:
            results = list(ex.map(partial(_process_chunk, params=params), chunks))
    else:
        results = [_process_chunk(units, params)]

    runners = []
    n_matched_used = 0
    R_real, N_real = [], []
    R_own, N_own = [], []
    R_pooled, N_pooled = [], []
    R_mk, N_mk = [], []
    R_mk_p, N_mk_p = [], []
    for res in results:
        runners.extend(res["runners"])
        n_matched_used += res["n_matched_used"]
        R_real += res["R_real"]; N_real += res["N_real"]
        R_own += res["R_own"]; N_own += res["N_own"]
        R_pooled += res["R_pooled"]; N_pooled += res["N_pooled"]
        R_mk += res["R_mk"]; N_mk += res["N_mk"]
        R_mk_p += res["R_mk_p"]; N_mk_p += res["N_mk_p"]

    out = {
        "cell": cell_label,
        "n_units": len(runners),
        "n_runners": len(set(runners)),
        "n_skipped_degenerate": n_skipped,
        "null": "bayes_dirichlet" if use_bayes else "point_maxfreq",
        "alpha0": alpha0 if use_bayes else None,
        "n_sim": n_sim, "n_splits": n_splits, "seed": seed,
        "K_matched": K_matched, "n_matched_used": n_matched_used,
    }

    # pooled-ratio phi per arm (the original instrument's aggregation)
    def _phi(R, N):
        return (sum(N) / sum(R)) if R and sum(R) > 0 else None
    out["phi_real_pooled"] = _phi(R_real, N_real)
    out["phi_own_pooled"] = _phi(R_own, N_own)
    out["phi_pooledcase_pooled"] = _phi(R_pooled, N_pooled)

    # d_own two ways: (a) pooled-ratio difference, (b) per-unit-ratio difference
    pr_real, pr_own = _phi(R_real, N_real), _phi(R_own, N_own)
    if pr_real is not None and pr_own is not None:
        out["d_own_pooled"] = pr_real - pr_own
    # per-unit ratio (needs equal-length R_real/R_own; align by min length)
    m = min(len(R_real), len(R_own))
    if m:
        per_unit = np.array([N_real[i] / R_real[i] - N_own[i] / R_own[i] for i in range(m)])
        out["d_own_perunit"] = float(per_unit.mean())
        out["d_own_perunit_ci"] = _cluster_ci(list(per_unit), runners[:m], seed)

    # pooled-ratio d for pooled-case and matched-K (pooled aggregation, single CI via refit)
    pr_pc = _phi(R_pooled, N_pooled)
    if pr_real is not None and pr_pc is not None:
        out["d_pooledcase_pooled"] = pr_real - pr_pc
    if n_matched_used:
        mk_real = _phi(R_mk, N_mk); mk_pseudo = _phi(R_mk_p, N_mk_p)
        if mk_real is not None and mk_pseudo is not None:
            out["phi_real_matchedK"] = mk_real
            out["phi_pseudo_matchedK"] = mk_pseudo
            out["d_matched_pooled"] = mk_real - mk_pseudo
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dist", required=True)
    ap.add_argument("--cases", default=None)
    ap.add_argument("--output", required=True)
    ap.add_argument("--cell", default=None)
    ap.add_argument("--n-sim", type=int, default=20000)
    ap.add_argument("--n-splits", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-K", type=int, default=8)
    ap.add_argument("--null", choices=["bayes", "point"], default="bayes")
    ap.add_argument("--alpha0", type=float, default=1.0)
    ap.add_argument("--K-matched", type=int, default=32,
                    help="matched-K thinning target (0 to disable)")
    ap.add_argument("--n-jobs", type=int, default=1,
                    help="parallel processes over (runner,case) units (1 = serial)")
    args = ap.parse_args()

    t0 = time.time()
    res = run(args.input_dist, args.cases, args.cell, args.n_sim, args.n_splits,
              args.seed, args.min_K, alpha0=args.alpha0, use_bayes=(args.null == "bayes"),
              K_matched=(args.K_matched or None), n_jobs=args.n_jobs)
    res.update({"script": "analysis/split_half_placebo.py",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "wall_s": round(time.time() - t0, 1)})
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    def _f(x):
        return "NA" if not isinstance(x, (int, float)) else f"{x:+.4f}"
    def _p(x):
        return "NA" if not isinstance(x, (int, float)) else f"{x:.4f}"
    print(f"[{res['cell']}] n={res['n_units']} runners={res['n_runners']}", flush=True)
    print(f"   phi_real={_p(res.get('phi_real_pooled'))}  phi_own={_p(res.get('phi_own_pooled'))}"
          f"  phi_pooledcase={_p(res.get('phi_pooledcase_pooled'))}", flush=True)
    du = res.get("d_own_perunit"); du_ci = res.get("d_own_perunit_ci")
    cis = f" CI=[{du_ci[0]:+.4f},{du_ci[1]:+.4f}]" if du_ci else ""
    print(f"   d_own(pooled)   = {_f(res.get('d_own_pooled'))}", flush=True)
    print(f"   d_own(per-unit) = {_f(du)}{cis}", flush=True)
    print(f"   d_pooledcase    = {_f(res.get('d_pooledcase_pooled'))}", flush=True)
    print(f"   d_matchedK      = {_f(res.get('d_matched_pooled'))} "
          f"(real={_p(res.get('phi_real_matchedK'))} pseudo={_p(res.get('phi_pseudo_matchedK'))})",
          flush=True)
    print(f"   ({res['wall_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
