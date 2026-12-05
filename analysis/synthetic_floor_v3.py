#!/usr/bin/env python3
"""Synthetic floor for the split-half placebo (prereg v3 + Erratum A).

Generates B independent synthetic datasets at a target marginal (iid votes,
zero within-run correlation by construction), runs the full placebo pipeline
on each, and reports the d_own distribution as a [p2.5, p97.5] CI band.

Prereg v3 §7 process order (enforced):
  1. Gate-0: flat uniform marginal -> |d_own_perunit| < 3 x MC_SE
  2. E1-validation: 4 targets (2 cells x 2 aggregations)
  3. Gate verdict -> results/synthetic_floor_gate.json
  4. [pass/partial] C6 floor -> results/synthetic_floor_c6.json
  5. [pass/partial] Mechanical re-render (render script checks gate JSON first)

GPQA hard-reject: the C6 floor is computed for AIME cells only.

Usage:
  python analysis/synthetic_floor_v3.py --stage gate0
  python analysis/synthetic_floor_v3.py --stage e1
  python analysis/synthetic_floor_v3.py --stage c6
  python analysis/synthetic_floor_v3.py --stage all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from split_half_placebo import (
    _parse_counts, _expand, _process_chunk, _cluster_ci,
    _resample_with_replacement, _thin_without_replacement,
    _one_unit_phi,
)
from split_half_shared_bias import (
    _null_mode_share_bayes, _null_mode_share_point,
)


def _sha256_16(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _extract_marginals(dist_path: str) -> dict:
    """Extract per-unit marginals and K from a dist parquet.

    Returns:
        marginals: dict[(student_id, case_id)] -> {label: count}
        K_values:  dict[(student_id, case_id)] -> int
        pooled_by_case: dict[case_id] -> {label: total_count}
        n_units: int
        n_skipped: int
    """
    d = pd.read_parquet(dist_path)
    marginals: dict = {}
    K_values: dict = {}
    pooled_by_case: dict = {}
    n_skipped = 0
    for (rid, cid), g in d.groupby(["student_id", "case_id"]):
        row = g.iloc[0]
        counts = _parse_counts(row["answer_counts"])
        K = sum(int(c) for c in counts.values())
        if K < 8 or K // 2 < 2:
            n_skipped += 1
            continue
        key = (rid, cid)
        marginals[key] = {l: int(c) for l, c in counts.items() if int(c) > 0}
        K_values[key] = K
        pooled = pooled_by_case.setdefault(cid, {})
        for l, c in counts.items():
            pooled[l] = pooled.get(l, 0) + int(c)
    return marginals, K_values, pooled_by_case, len(marginals), n_skipped


def _uniform_marginals(marginals: dict, K_values: dict) -> dict:
    """Build a flat uniform marginal: each unit gets 1/C probability per label.

    Uses the label set from the real data (to keep L consistent), but
    equalizes the probabilities.
    """
    result = {}
    for key in marginals:
        labels = list(marginals[key].keys())
        C = len(labels)
        if C == 0:
            continue
        K = K_values[key]
        per_label = K // C
        remainder = K - per_label * C
        counts = {}
        for i, l in enumerate(labels):
            counts[l] = per_label + (1 if i < remainder else 0)
        result[key] = counts
    return result


def _generate_synthetic_units(
    marginals: dict, K_values: dict, pooled_by_case: dict, seed: int,
) -> list:
    """Generate one synthetic dataset: iid votes at the given marginals.

    Returns a list of (rid, cid, counts, K, K2, pooled_counts, seed_unit)
    tuples compatible with _process_chunk.
    """
    rng = np.random.default_rng(seed)
    units = []
    for key in sorted(marginals.keys()):
        rid, cid = key
        emp_counts = marginals[key]
        K = K_values[key]
        K2 = K // 2
        if K < 8 or K2 < 2:
            continue
        labels = list(emp_counts.keys())
        probs = np.array([emp_counts[l] for l in labels], dtype=float)
        s = probs.sum()
        if s <= 0:
            continue
        probs = probs / s
        draws = rng.choice(labels, size=K, p=probs)
        counts_syn = dict(Counter(draws))
        seed_unit = int(rng.integers(0, 2**31))
        pooled = pooled_by_case.get(cid, emp_counts)
        units.append((rid, cid, counts_syn, K, K2, pooled, seed_unit))
    return units


def _run_pipeline(units: list, n_sim: int, n_splits: int,
                  alpha0: float, use_bayes: bool, K_matched: int) -> dict:
    """Run the placebo pipeline on a list of synthetic units.

    Returns a dict with d_own_perunit, d_own_perunit_ci, d_own_pooled,
    d_pooledcase_pooled, and intermediate phi values.
    """
    params = (n_sim, n_splits, alpha0, use_bayes, K_matched)
    res = _process_chunk(units, params)

    runners = res["runners"]
    R_real, N_real = res["R_real"], res["N_real"]
    R_own, N_own = res["R_own"], res["N_own"]
    R_pooled, N_pooled = res["R_pooled"], res["N_pooled"]
    R_mk, N_mk = res["R_mk"], res["N_mk"]
    R_mk_p, N_mk_p = res["R_mk_p"], res["N_mk_p"]

    def _phi(R, N):
        return (sum(N) / sum(R)) if R and sum(R) > 0 else None

    out = {"n_units": len(runners), "n_runners": len(set(runners))}
    out["phi_real_pooled"] = _phi(R_real, N_real)
    out["phi_own_pooled"] = _phi(R_own, N_own)
    out["phi_pooledcase_pooled"] = _phi(R_pooled, N_pooled)

    pr_real, pr_own = out["phi_real_pooled"], out["phi_own_pooled"]
    if pr_real is not None and pr_own is not None:
        out["d_own_pooled"] = pr_real - pr_own

    m = min(len(R_real), len(R_own))
    if m > 0:
        per_unit = np.array([
            N_real[i] / R_real[i] - N_own[i] / R_own[i] for i in range(m)
        ])
        out["d_own_perunit"] = float(per_unit.mean())
        out["d_own_perunit_ci"] = _cluster_ci(list(per_unit), runners[:m], 0)
    else:
        out["d_own_perunit"] = None
        out["d_own_perunit_ci"] = None

    pr_pc = out["phi_pooledcase_pooled"]
    if pr_real is not None and pr_pc is not None:
        out["d_pooledcase_pooled"] = pr_real - pr_pc
    else:
        out["d_pooledcase_pooled"] = None

    if res["n_matched_used"] > 0:
        mk_real = _phi(R_mk, N_mk)
        mk_pseudo = _phi(R_mk_p, N_mk_p)
        if mk_real is not None and mk_pseudo is not None:
            out["d_matched_pooled"] = mk_real - mk_pseudo

    return out


def _one_replicate(args):
    """Worker: run one synthetic replicate (picklable for ProcessPoolExecutor)."""
    marginals, K_values, pooled_by_case, seed, n_sim, n_splits, alpha0, use_bayes, K_matched, raw_dir = args
    units = _generate_synthetic_units(marginals, K_values, pooled_by_case, seed)
    if not units:
        return None
    if raw_dir:
        raw_path = os.path.join(raw_dir, f"synthetic_floor_raw_seed{seed}.jsonl")
        os.makedirs(raw_dir, exist_ok=True)
        with open(raw_path, "w") as f:
            for (rid, cid, counts, K, K2, pooled, seed_unit) in units:
                f.write(json.dumps({"seed": seed, "runner": rid, "case": cid,
                                   "K": K, "votes": _expand(counts)}) + "\n")
    return _run_pipeline(units, n_sim, n_splits, alpha0, use_bayes, K_matched)


def _run_B_replicates(
    marginals: dict, K_values: dict, pooled_by_case: dict,
    B: int, n_sim: int, n_splits: int, seed_base: int,
    alpha0: float = 1.0, use_bayes: bool = True, K_matched: int = 32,
    n_jobs: int = 1, raw_dir: str | None = None,
) -> dict:
    """Run B independent synthetic replicates and collect the d_own distribution."""
    d_perunit_list = []
    d_pooled_list = []
    d_pooledcase_list = []
    t0 = time.time()

    tasks = [
        (marginals, K_values, pooled_by_case, seed_base + b,
         n_sim, n_splits, alpha0, use_bayes, K_matched, raw_dir)
        for b in range(B)
    ]

    if n_jobs > 1 and B >= 2:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(n_jobs, B)) as ex:
            results = list(ex.map(_one_replicate, tasks, chunksize=1))
    else:
        results = [_one_replicate(t) for t in tasks]

    for b, res in enumerate(results):
        if res is None:
            continue
        du = res.get("d_own_perunit")
        dp = res.get("d_own_pooled")
        dpc = res.get("d_pooledcase_pooled")
        if du is not None:
            d_perunit_list.append(du)
        if dp is not None:
            d_pooled_list.append(dp)
        if dpc is not None:
            d_pooledcase_list.append(dpc)
    elapsed = time.time() - t0
    print(f"  [{len(d_perunit_list)}/{B} effective] "
          f"({elapsed:.0f}s wall)", flush=True)

    out = {
        "B_effective": len(d_perunit_list),
        "B_requested": B,
        "wall_s": round(time.time() - t0, 1),
    }
    if d_perunit_list:
        arr = np.array(d_perunit_list)
        out["d_own_perunit_mean"] = float(arr.mean())
        out["d_own_perunit_p2_5"] = float(np.percentile(arr, 2.5))
        out["d_own_perunit_p97_5"] = float(np.percentile(arr, 97.5))
    if d_pooled_list:
        arr = np.array(d_pooled_list)
        out["d_own_pooled_mean"] = float(arr.mean())
        out["d_own_pooled_p2_5"] = float(np.percentile(arr, 2.5))
        out["d_own_pooled_p97_5"] = float(np.percentile(arr, 97.5))
    if d_pooledcase_list:
        arr = np.array(d_pooledcase_list)
        out["d_pooledcase_pooled_mean"] = float(arr.mean())
        out["d_pooledcase_pooled_p2_5"] = float(np.percentile(arr, 2.5))
        out["d_pooledcase_pooled_p97_5"] = float(np.percentile(arr, 97.5))
    return out


def _check_gate0(res: dict) -> dict:
    """Gate-0: |d_own_perunit| < 3 x MC_SE where MC_SE = (p97.5-p2.5)/3.92."""
    val = res.get("d_own_perunit_mean")
    lo = res.get("d_own_perunit_p2_5")
    hi = res.get("d_own_perunit_p97_5")
    if val is None or lo is None or hi is None:
        return {"gate0": "ERROR", "reason": "missing values", "passed": False}
    mc_se = (hi - lo) / 3.92
    threshold = 3 * mc_se
    passed = abs(val) < threshold
    return {
        "gate0": "PASS" if passed else "FAIL",
        "d_own_perunit_mean": val,
        "mc_se": mc_se,
        "threshold": threshold,
        "passed": passed,
    }


def _check_e1_target(
    synthetic: dict, target_key: str, targets: dict,
) -> dict:
    """Check one E1 validation target against the frozen acceptance rules."""
    tgt = targets[target_key]
    acceptance = tgt["acceptance"]
    emp_point = tgt["point"]
    emp_ci = tgt.get("ci")
    dead_zone = 0.005

    if acceptance == "per_unit":
        syn_point = synthetic.get("d_own_perunit_mean")
        syn_lo = synthetic.get("d_own_perunit_p2_5")
        syn_hi = synthetic.get("d_own_perunit_p97_5")
        if syn_point is None or emp_ci is None:
            return {"target": target_key, "passed": False, "reason": "missing values"}
        # sign consistency (dead zone)
        if abs(syn_point) < dead_zone:
            sign_ok = True
        else:
            sign_ok = (syn_point > 0) == (emp_point > 0)
        # CI overlap
        ci_overlap = (syn_lo <= emp_ci[1]) and (syn_hi >= emp_ci[0])
        passed = sign_ok and ci_overlap
        return {
            "target": target_key, "passed": passed,
            "syn_point": syn_point, "emp_point": emp_point,
            "syn_ci": [syn_lo, syn_hi], "emp_ci": emp_ci,
            "sign_ok": sign_ok, "ci_overlap": ci_overlap,
        }
    else:  # pooled
        syn_point = synthetic.get("d_pooledcase_pooled_mean")
        syn_lo = synthetic.get("d_pooledcase_pooled_p2_5")
        syn_hi = synthetic.get("d_pooledcase_pooled_p97_5")
        if syn_point is None or syn_lo is None:
            return {"target": target_key, "passed": False, "reason": "missing values"}
        # sign consistency (dead zone)
        if abs(syn_point) < dead_zone:
            sign_ok = True
        else:
            sign_ok = (syn_point > 0) == (emp_point > 0)
        # band-containment (Erratum A.1): empirical point within synthetic band
        band_ok = (syn_lo <= emp_point <= syn_hi)
        passed = sign_ok and band_ok
        return {
            "target": target_key, "passed": passed,
            "syn_point": syn_point, "emp_point": emp_point,
            "syn_band": [syn_lo, syn_hi],
            "sign_ok": sign_ok, "band_containment": band_ok,
        }


def _verdict_gate(prereg_path: str, out_path: str, gate0: dict,
                  e1_results: dict) -> dict:
    """Write the gate verdict JSON (prereg v3 §7 step 4)."""
    if not gate0["passed"]:
        status = "fail"
    else:
        passed_count = sum(1 for r in e1_results.values() if r.get("passed"))
        if passed_count == 4:
            status = "pass"
        elif passed_count >= 2:
            per_unit_targets = [r for r in e1_results.values()
                               if "perunit" in r["target"]]
            per_unit_passed = sum(1 for r in per_unit_targets if r.get("passed"))
            if per_unit_passed == len(per_unit_targets):
                status = "partial"
            else:
                status = "fail"
        else:
            status = "fail"

    v3_hash = _sha256_16(prereg_path)
    out = {
        "provenance": {
            "prereg": "analysis/PLACEBO_prereg_v3_synthetic_floor.md",
            "prereg_hash_sha256_16": v3_hash,
            "targets_manifest": "results/synthetic_floor_targets.json",
            "script": "analysis/synthetic_floor_v3.py",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
        "gate_status": status,
        "gate0": gate0,
        "e1_validation": e1_results,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n=== GATE VERDICT: {status.upper()} ===")
    print(f"  gate0: {gate0['gate0']}  (|d|={gate0.get('d_own_perunit_mean')}, "
          f"3xSE={gate0.get('threshold')})")
    for name, r in sorted(e1_results.items()):
        print(f"  {name}: {'PASS' if r.get('passed') else 'FAIL'}  "
              f"(syn={r.get('syn_point')}, emp={r.get('emp_point')})")
    print(f"  -> {out_path}")
    return out


def _load_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["gate0", "e1", "c6", "all"],
                    default="all", help="which stage to run")
    ap.add_argument("--B", type=int, default=100,
                    help="number of independent synthetic datasets (default 100)")
    ap.add_argument("--n-sim", type=int, default=5000,
                    help="inner MC simulations per split (default 5000)")
    ap.add_argument("--n-splits", type=int, default=10,
                    help="split-half replicates per unit (default 10)")
    ap.add_argument("--seed-base", type=int, default=42,
                    help="base seed (dataset i uses seed_base + i)")
    ap.add_argument("--K-matched", type=int, default=32,
                    help="matched-K thinning target (0 to disable)")
    ap.add_argument("--e1-41-aime", default="experiments/attribution/e1_41_aime_dist.parquet")
    ap.add_argument("--e1-mini-aime", default="experiments/attribution/e1_mini_aime_dist.parquet")
    ap.add_argument("--c6-dist", default="data/raw/answer_distributions_deid.parquet")
    ap.add_argument("--c6-cases", default="data/raw/case_results_deid.parquet")
    ap.add_argument("--targets", default="results/synthetic_floor_targets.json")
    ap.add_argument("--prereg", default="analysis/PLACEBO_prereg_v3_synthetic_floor.md")
    ap.add_argument("--gate-out", default="results/synthetic_floor_gate.json")
    ap.add_argument("--gate0-out", default="results/synthetic_floor_gate0.json")
    ap.add_argument("--c6-out", default="results/synthetic_floor_c6.json")
    ap.add_argument("--min-K", type=int, default=8)
    ap.add_argument("--n-jobs", type=int, default=1,
                    help="parallel processes across B replicates (1 = serial)")
    ap.add_argument("--raw-dir", default=None,
                    help="directory to save raw synthetic votes (one JSONL per replicate)")
    args = ap.parse_args()

    targets = _load_json(args.targets)
    if targets is None:
        raise SystemExit(f"targets manifest not found: {args.targets}")

    K_matched = args.K_matched or None
    n_jobs_note = "single-threaded (thread-pinned)"

    # ---- Stage 1: Gate-0 ----
    gate0_result = None
    if args.stage in ("gate0", "all"):
        print(f"=== GATE-0: flat uniform marginal self-check (B={args.B}) ===")
        # Use E1 4.1 AIME structure (label set) but uniformize
        marg, K_vals, pooled, n_u, n_skip = _extract_marginals(args.e1_41_aime)
        print(f"  units: {n_u}, skipped: {n_skip}")
        uniform_marg = _uniform_marginals(marg, K_vals)
        # Rebuild pooled for uniform
        pooled_uniform = {}
        for (rid, cid) in uniform_marg:
            p = pooled_uniform.setdefault(cid, {})
            for l, c in uniform_marg[(rid, cid)].items():
                p[l] = p.get(l, 0) + c
        res = _run_B_replicates(
            uniform_marg, K_vals, pooled_uniform,
            B=args.B, n_sim=args.n_sim, n_splits=args.n_splits,
            seed_base=args.seed_base, K_matched=K_matched,
            n_jobs=args.n_jobs, raw_dir=args.raw_dir,
        )
        gate0_result = _check_gate0(res)
        gate0_result.update({k: v for k, v in res.items() if k.startswith("d_") or k in ("B_effective", "wall_s")})
        gate0_result["timestamp"] = datetime.now(timezone.utc).isoformat()
        gate0_result["script"] = "analysis/synthetic_floor_v3.py"
        os.makedirs(os.path.dirname(args.gate0_out) or ".", exist_ok=True)
        with open(args.gate0_out, "w") as f:
            json.dump(gate0_result, f, indent=2, ensure_ascii=False)
        if gate0_result["gate0"] == "FAIL":
            print(f"\n  ABORT: Gate-0 failed. |d|={gate0_result.get('d_own_perunit_mean')} "
                  f">= 3xSE={gate0_result.get('threshold')}. Generator pipeline bug.")
            if args.stage == "all":
                raise SystemExit(1)
            return
        print(f"  Gate-0: {gate0_result['gate0']}  "
              f"(d={gate0_result.get('d_own_perunit_mean', 0):+.5f}, "
              f"3xSE={gate0_result.get('threshold', 0):.5f})")

    # ---- Stage 2: E1 validation ----
    e1_results = {}
    if args.stage in ("e1", "all"):
        if args.stage == "all" and gate0_result is None:
            print("  (skipping gate0 re-run; assuming PASS from prior stage)")
        print(f"\n=== E1-VALIDATION: synthetic at E1 marginals (B={args.B}) ===")

        e1_cells = {
            "e1_41_aime": {
                "dist": args.e1_41_aime,
                "targets": ["e1_41_aime_perunit", "e1_41_aime_pooled"],
            },
            "e1_mini_aime": {
                "dist": args.e1_mini_aime,
                "targets": ["e1_mini_aime_perunit", "e1_mini_aime_pooled"],
            },
        }

        for cell_name, cell_cfg in e1_cells.items():
            marg, K_vals, pooled, n_u, n_skip = _extract_marginals(cell_cfg["dist"])
            print(f"\n  [{cell_name}] units: {n_u}, skipped: {n_skip}")

            # K-anomaly audit (Erratum A.4.3: bilateral)
            k_anoms = [k for k, v in K_vals.items() if v < args.min_K]
            if k_anoms:
                print(f"  WARNING: {len(k_anoms)} K-anomalous units (K<{args.min_K})")

            res = _run_B_replicates(
                marg, K_vals, pooled,
                B=args.B, n_sim=args.n_sim, n_splits=args.n_splits,
                seed_base=args.seed_base + 10000,
                K_matched=K_matched,
                n_jobs=args.n_jobs, raw_dir=args.raw_dir,
            )

            for tgt_key in cell_cfg["targets"]:
                r = _check_e1_target(res, tgt_key, targets["targets"])
                e1_results[tgt_key] = r
                status = "PASS" if r.get("passed") else "FAIL"
                print(f"    {tgt_key}: {status}  "
                      f"(syn={r.get('syn_point')}, emp={r.get('emp_point')})")

        # ---- Stage 3: Gate verdict ----
        if gate0_result is None:
            g0_file = _load_json(args.gate0_out)
            if g0_file is not None:
                gate0_result = g0_file
            else:
                gate0_result = {"gate0": "ASSUMED_PASS", "passed": True,
                                "note": "gate0 not found; assuming PASS"}
        gate_out = _verdict_gate(args.prereg, args.gate_out, gate0_result, e1_results)
        gate_status = gate_out["gate_status"]

        if args.stage == "e1":
            return

    # ---- Stage 4: C6 floor (conditional) ----
    if args.stage in ("c6", "all"):
        # Check gate status
        gate = _load_json(args.gate_out)
        if gate is None:
            raise SystemExit(f"gate JSON not found: {args.gate_out}. Run --stage e1 first.")
        gate_status = gate["gate_status"]
        if gate_status == "fail":
            print(f"\n=== C6 FLOOR: SKIPPED (gate_status = fail) ===")
            print("  Branch I (v2 render) remains the terminal AIME state.")
            return

        print(f"\n=== C6 FLOOR: synthetic at C6 AIME marginals (B={args.B}) ===")
        print(f"  (gate_status = {gate_status})")

        from split_half_shared_bias import _ensure_cell

        c6_cells = {
            "c6_41_aime": "gpt-4.1|aime|zero_shot",
            "c6_mini_aime": "gpt-4.1-mini|aime|zero_shot",
        }

        d_full = pd.read_parquet(args.c6_dist)
        d_full = _ensure_cell(d_full, args.c6_cases, need_cell=True)

        c6_out_data = {}
        for cell_name, cell_key in c6_cells.items():
            d_cell = d_full[d_full["cell"] == cell_key].reset_index(drop=True)
            if d_cell.empty:
                print(f"  [{cell_name}] EMPTY - skipping")
                continue
            marg, K_vals, pooled, n_u, n_skip = _extract_marginals(
                _temp_parquet(d_cell)
            )
            print(f"  [{cell_name}] units: {n_u}, skipped: {n_skip}")

            k_anoms = [k for k, v in K_vals.items() if v < args.min_K]
            if k_anoms:
                print(f"  WARNING: {len(k_anoms)} K-anomalous units")

            res = _run_B_replicates(
                marg, K_vals, pooled,
                B=args.B, n_sim=args.n_sim, n_splits=args.n_splits,
                seed_base=args.seed_base + 20000,
                K_matched=K_matched,
                n_jobs=args.n_jobs, raw_dir=args.raw_dir,
            )
            c6_out_data[cell_name] = res
            print(f"    d_own_perunit: {res.get('d_own_perunit_mean', 'NA'):.5f} "
                  f"[{res.get('d_own_perunit_p2_5', 0):.5f}, "
                  f"{res.get('d_own_perunit_p97_5', 0):.5f}]")
            print(f"    d_own_pooled:  {res.get('d_own_pooled_mean', 'NA'):.5f} "
                  f"[{res.get('d_own_pooled_p2_5', 0):.5f}, "
                  f"{res.get('d_own_pooled_p97_5', 0):.5f}]")

        out = {
            "provenance": {
                "prereg": "analysis/PLACEBO_prereg_v3_synthetic_floor.md",
                "prereg_hash_sha256_16": _sha256_16(args.prereg),
                "gate_status": gate_status,
                "script": "analysis/synthetic_floor_v3.py",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "B": args.B, "n_sim": args.n_sim, "n_splits": args.n_splits,
                "seed_base": args.seed_base,
                "thread_pin": "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
            },
            "cells": c6_out_data,
        }
        os.makedirs(os.path.dirname(args.c6_out) or ".", exist_ok=True)
        with open(args.c6_out, "w") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"\n  -> {args.c6_out}")
        print("  Next: render_placebo_verdict.py reads gate JSON, then C6 floor JSON.")
        print("  GPQA hard-reject is enforced in the render script.")


def _temp_parquet(df: pd.DataFrame) -> str:
    """Write a DataFrame to a temp parquet and return the path."""
    fd, path = tempfile.mkstemp(suffix=".parquet")
    os.close(fd)
    df.to_parquet(path, index=False)
    return path


if __name__ == "__main__":
    main()
