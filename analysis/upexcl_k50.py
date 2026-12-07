#!/usr/bin/env python3
"""K=50 UP-exclusion contrast on the RIVAL-CASE (main-table) scale.

Letter robustness ("conservative convention"): the main pipeline reports the
INCL convention (stored winner, unparseable-plurality runs kept as wrong). The
claim is that EXCLUDING unparseable (argmax over parseable labels, drop
no-valid-plurality runs) RAISES phi, so the reported deficit is conservative.

results/three_arm.json already has this contrast but on the IID-PERQ null scale
(k_iid/kemp), which is NOT the main-table null. This script recomputes the
INCL-vs-EXCL phi on the RIVAL-CASE (per-case answer-preference) null, at K=50,
reusing the exact main-pipeline machinery (iid_mc_plurality_pref, _subtract,
_aggregate_labels) so that phi_incl reproduces the headline by construction.

Conventions (match frozen_conventions.json arms):
  stored (arm1, canonical): winner = stored majority (majority_is_correct),
                            alpha = stored C; unparseable-plurality kept (INCL).
  argmax_excl (arm3):       winner = argmax over parseable labels (drop UP),
                            smallest-label tie-break; no-valid-plurality runs
                            (all-UP) EXCLUDED from the pool.

phi = kappa_rival_case / kappa_emp_subset (R1: same test-run population both
sides), exactly as the main pipeline's share_explained_mech.

Farm mode: --cell for a single cell (both conventions), --merge to combine.
Reads:  data/raw/case_results_deid.parquet, data/raw/answer_distributions_deid.parquet
Output: upexcl_k50.json  (per-cell phi_incl, phi_excl, delta_phi, pools, headline)
"""
import argparse
import ast
import json
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from kappa_rival_preference import (  # noqa: E402
    iid_mc_plurality_pref, _subtract, _aggregate_labels, _C_for)

UP = "_UNPARSEABLE_"


def _parse_counts(x):
    if isinstance(x, dict):
        return x
    d = ast.literal_eval(x)
    return d if d else {}


def _argmax_parseable(counts):
    pool = {k: v for k, v in counts.items() if k != UP and v > 0}
    if not pool:
        return None
    return min(pool, key=lambda k: (-pool[k], k))


def _load(args):
    df = pd.read_parquet(args.input_cases)
    df["majority_is_correct"] = df["majority_is_correct"].astype(bool)
    df["A"] = df["A"].astype(float)
    df["C"] = df["C"].astype(float)
    mp = df.drop_duplicates(["axis", "condition", "model", "prompt"])[
        ["axis", "condition", "model", "prompt"]]
    dist = pd.read_parquet(args.input_dist).merge(
        mp, on=["axis", "condition"], how="left")
    return df, dist


def _phi_for_cell(sub, dsub, K, c, n_sim, seed, conv):
    p = float(sub["A"].mean())
    denom = (1.0 - p) / (c - 1)
    if denom <= 0:
        return None
    # key by (student_id, case_id): a student does many cases in a cell, so
    # student_id alone is NOT a valid run key (collides across cases). This
    # matches the headline's per-(student_id, case_id) lookup.
    ac_map = {(str(sid), cid): ac for sid, cid, ac in zip(
        dsub["student_id"], dsub["case_id"], dsub["answer_counts"])}
    gt_map = {(str(sid), cid): str(gt) for sid, cid, gt in zip(
        dsub["student_id"], dsub["case_id"], dsub["ground_truth"])}
    case_agg = {cid: _aggregate_labels(grp["answer_counts"])
                for cid, grp in dsub.groupby("case_id")}
    n_runs_per_case = dsub.groupby("case_id").size()
    case_A_sum = sub.groupby("case_id")["A"].sum()

    # per-run: (case_id, correct, alpha, counts, gt, A_test)  [correct None = no-valid]
    runs = []
    for _, r in sub.iterrows():
        sid = str(r["student_id"])
        cid = r["case_id"]
        counts = _parse_counts(ac_map.get((sid, cid), "{}"))
        gt = gt_map.get((sid, cid), "")
        A_test = float(r["A"])
        if conv == "stored":
            runs.append((cid, bool(r["majority_is_correct"]), float(r["C"]),
                         counts, gt, A_test))
        else:
            w = _argmax_parseable(counts)
            if w is None:
                runs.append((cid, None, None, counts, gt, A_test))
            else:
                runs.append((cid, (w == gt), float(counts[w]) / K,
                             counts, gt, A_test))

    # usable: cases with >=2 runs and >=1 (valid) wrong run; pool = those wrong runs
    wrong_by_case = {}
    for (cid, correct, alpha, counts, gt, A_test) in runs:
        if correct is False:
            wrong_by_case.setdefault(cid, []).append(
                (cid, correct, alpha, counts, gt, A_test))
    usable = []
    for cid, wl in wrong_by_case.items():
        if int(n_runs_per_case.get(cid, 0)) >= 2 and len(wl) >= 1:
            usable.extend(wl)
    if not usable:
        return None

    rng = np.random.default_rng(seed)
    k_rival_draws = []
    k_emp_alphas = []
    n_nv = sum(1 for (cid, correct, alpha, *_) in runs if correct is None)
    for (cid, correct, alpha, counts, gt, A_test) in usable:
        n_case = int(n_runs_per_case[cid])
        p_lopo = float(np.clip(
            (float(case_A_sum[cid]) - A_test) / (n_case - 1), 1e-6, 1.0 - 1e-6))
        q_case = _subtract(case_agg[cid], counts, gt)
        if not q_case:
            continue
        # empirical alpha is on the got_case (preference-support) basis,
        # decoupled from MC-draw validity -- exactly the headline's k_emp_subset
        # basis (kappa_rival_preference.py lines 473-475) so phi_incl reproduces
        # the headline; only k_rival is conditioned on a valid (n_wrong>0) draw.
        k_emp_alphas.append(alpha)
        mc = iid_mc_plurality_pref(
            p_lopo, int(c), K, n_sim, q_case, gt, rng, tie_break="argmin")
        e_w = mc["E_alpha_given_wrong"]
        if np.isfinite(e_w) and mc["n_wrong"] > 0:
            k_rival_draws.append(e_w)
    if not k_rival_draws:
        return None
    k_rival = float(np.mean(k_rival_draws)) / denom
    k_emp = float(np.mean(k_emp_alphas)) / denom
    phi = k_rival / k_emp if k_emp > 0 else np.nan
    return {"phi": float(phi), "k_rival": k_rival, "k_emp": k_emp,
            "n_test": len(k_rival_draws), "n_wrong_pool": len(usable),
            "n_no_valid": n_nv}


def _one_cell(cell, args, df, dist):
    model, benchmark, prompt = cell.split("|")
    sub = df[(df["model"] == model) & (df["benchmark"] == benchmark) &
             (df["prompt"] == prompt)]
    dsub = dist[(dist["model"] == model) & (dist["benchmark"] == benchmark) &
                (dist["prompt"] == prompt)]
    if sub.empty or dsub.empty:
        return {"cell": cell, "error": "not found"}
    K = int(sub["K"].iloc[0])
    cfg = argparse.Namespace(c_fixed=None, c_gpqa=4,
                             aime_c_mode="mean_distinct", aime_c_fixed=None)
    c = _C_for(None, benchmark, sub, cfg)
    if c <= 1:
        c = 2.0
    inc = _phi_for_cell(sub, dsub, K, c, args.n_sim, args.seed, "stored")
    exc = _phi_for_cell(sub, dsub, K, c, args.n_sim, args.seed, "argmax_excl")
    out = {"cell": cell, "K": K, "C": c,
           "n_sim": args.n_sim, "seed": args.seed}
    if inc:
        out.update({"phi_incl": inc["phi"], "n_test_incl": inc["n_test"],
                    "n_wrong_pool_incl": inc["n_wrong_pool"]})
    if exc:
        out.update({"phi_excl": exc["phi"], "n_test_excl": exc["n_test"],
                    "n_wrong_pool_excl": exc["n_wrong_pool"],
                    "n_no_valid_excl": exc["n_no_valid"]})
    if inc and exc:
        out["delta_phi_excl_minus_incl"] = exc["phi"] - inc["phi"]
    return out


def _merge(args):
    import glob
    recs = {}
    for ch in sorted(glob.glob(os.path.join(args.chunk_dir, "chunk_*.json"))):
        d = json.load(open(ch))
        recs[d["cell"]] = d
    cells = [recs[k] for k in sorted(recs)]
    # attach headline phi (INCL) for sanity
    try:
        head = json.load(open(args.headline))
        hp = {c["model"] + "|" + c["benchmark"] + "|" + c.get("prompt", ""):
              c.get("share_explained_mech") for c in head["cells"]}
    except Exception:
        hp = {}
    for r in cells:
        r["headline_phi_incl"] = hp.get(r["cell"])
    out = {
        "schema_version": "1.0",
        "generated_by": "upexcl_k50.py --merge",
        "purpose": ("K=50 UP-exclusion contrast on the rival-case (main-table) "
                    "scale: phi_incl (stored/INCL, canonical) vs phi_excl "
                    "(argmax-parseable, no-valid excluded); delta_phi_excl_minus_incl "
                    "= the 'conservative convention' margin. Reuses the main-pipeline "
                    "rival null so phi_incl reproduces the headline."),
        "args": {k: getattr(args, k, None) for k in
                 ("n_sim", "seed", "chunk_dir")},
        "cells": cells,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {args.output}")
    for r in cells:
        d = r.get("delta_phi_excl_minus_incl")
        print(f"  {r['cell']}: incl={r.get('phi_incl')} excl={r.get('phi_excl')} "
              f"delta={d if d is None else round(d, 4)} "
              f"headline={r.get('headline_phi_incl')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-cases", required=True)
    ap.add_argument("--input-dist", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--n-sim", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cell", default=None,
                    help="farm: single cell (model|benchmark|prompt)")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--chunk-dir", default=None)
    ap.add_argument("--headline", default=None,
                    help="merge: headline json (results/kappa_rival_preference.json)")
    args = ap.parse_args()
    if args.merge:
        if not args.chunk_dir:
            ap.error("--merge requires --chunk-dir")
        _merge(args)
        return
    df, dist = _load(args)
    if args.cell is not None:
        res = _one_cell(args.cell, args, df, dist)
    else:
        res = {}
        for (m, b, pr) in sorted(df.groupby(
                ["model", "benchmark", "prompt"]).groups.keys()):
            res[f"{m}|{b}|{pr}"] = _one_cell(f"{m}|{b}|{pr}", args, df, dist)
        out = {"schema_version": "1.0", "generated_by": "upexcl_k50.py",
               "purpose": "K=50 UP-exclusion contrast on rival-case scale",
               "args": vars(args), "cells": list(res.values())}
        os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".",
                    exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)
        for r in out["cells"]:
            d = r.get("delta_phi_excl_minus_incl")
            print(f"  {r['cell']}: incl={r.get('phi_incl')} excl={r.get('phi_excl')} "
                  f"delta={d if d is None else round(d, 4)}")
        print(f"Wrote {args.output}")
        return
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"cell": res["cell"], "args": vars(args), **{
            k: v for k, v in res.items() if k != "cell"}}, f, indent=2)
    d = res.get("delta_phi_excl_minus_incl")
    print(f"  {res['cell']}: incl={res.get('phi_incl')} excl={res.get('phi_excl')} "
          f"delta={d if d is None else round(d, 4)}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
