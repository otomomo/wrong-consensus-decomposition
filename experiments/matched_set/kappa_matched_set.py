#!/usr/bin/env python3
"""C1 (R3-Q1): the denominator / eligible (matched) test set under the frozen
D4-EXCL convention.

This is the SELECTION-FUNNEL half of C1 (C1a): for each cell it reports which
cases/runs are excluded at each stage and the selection-rate weight table. The
matched-set phi vs full-sample phi (C1b) is a separate, MC-backed step.

Frozen convention (verify/frozen_conventions.json, C4c = D4-EXCL):
  * winner   = raw-count argmax over PARSEABLE labels; tie-break = smallest
               label (rule 19 argmin).
  * a run with NO parseable vote > 0 has NO VALID PLURALITY and is EXCLUDED
               (not a wrong run, not donor support).
  * C4b AIME canonicalization is a verified no-op, so raw-label argmax and
               value-argmax coincide here.

Selection funnel per cell (a "wrong run" = a valid-plurality run whose
D4-EXCL winner is not the ground truth):
  stage-1  exclude cases with < 2 runs            (cannot do leave-one-run-out)
  stage-2  exclude no-valid-plurality runs        (the D4-EXCL "excluded" bucket)
  stage-3  exclude inextractable wrong runs       (LOO p_hat_i == 1, or the
                                                   leave-one-run-out wrong
                                                   support is empty) -> reported
                                                   separately, NOT assigned a value
  matched  the remaining (extractable) wrong runs = the test set that feeds phi

The extractability test reuses the validated kappa_rival_preference helpers
(_aggregate_labels, _subtract) and mirrors decompose_cell's usable-set logic, so
C1a's matched set is the same set the decomposition already holds out.

Reads:  data/raw/answer_distributions_deid.parquet
        data/raw/case_results_deid.parquet       (cell = model|bench|prompt map)
        verify/frozen_conventions.json           (gate + anchors)
Output: experiments/matched_set/kappa_matched_set.json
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

from kappa_decompose import iid_mc_plurality_perq_sample  # noqa: E402
from kappa_rival_preference import _C_for, _aggregate_labels, _subtract  # noqa: E402

UP = "_UNPARSEABLE_"


def _winner_parseable(d):
    """D4-EXCL winner: argmax over parseable labels, smallest-label tie-break.

    Returns None when no parseable label has count > 0 (no valid plurality).
    """
    pool = {k: v for k, v in d.items() if k != UP and v > 0}
    if not pool:
        return None
    mx = max(pool.values())
    return min(k for k, v in pool.items() if v == mx)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dist", required=True)
    ap.add_argument("--input-cases", required=True)
    ap.add_argument("--frozen", required=True,
                    help="verify/frozen_conventions.json (gate + anchors)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--mc", action="store_true",
                    help="also compute matched-set phi vs full-sample phi (C1b)")
    ap.add_argument("--n-sim", type=int, default=100000,
                    help="i.i.d.-MC draws for the C1b null (default 1e5)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    frozen = json.load(open(args.frozen))
    if not frozen.get("gate_closed"):
        sys.exit("frozen_conventions.json gate_closed != True; refusing C1")

    dist = pd.read_parquet(args.input_dist)
    cases = pd.read_parquet(args.input_cases)

    # ---- cell map: (axis, condition) -> (model, prompt) ----
    mp = (cases.groupby(["axis", "condition"])
           .agg(model=("model", "first"), prompt=("prompt", "first")))
    mp = mp.reset_index()
    mpm = {(r.axis, r.condition): (r.model, r.prompt)
           for r in mp.itertuples()}
    dist = dist.copy()
    dist["cell"] = [f"{mpm[(r.axis, r.condition)][0]}|{r.benchmark}|"
                    f"{mpm[(r.axis, r.condition)][1]}"
                    for r in dist.itertuples()]

    # ---- per-run D4-EXCL convention ----
    winners, no_valid, correct_d4 = [], [], []
    for ac, gt in zip(dist["answer_counts"], dist["ground_truth"]):
        d = ast.literal_eval(ac)
        w = _winner_parseable(d)
        winners.append(w)
        no_valid.append(w is None)
        correct_d4.append((w == gt) if w is not None else False)
    dist["d4excl_winner"] = winners
    dist["no_valid_plurality"] = no_valid
    dist["d4excl_correct"] = correct_d4
    # a wrong run = valid plurality AND not correct (excluded runs are not wrong)
    dist["is_wrong"] = (~dist["no_valid_plurality"]) & (~dist["d4excl_correct"])

    dist = dist.reset_index(drop=True)

    # ---- funnel per cell (case = cell x question; all aggregates WITHIN cell) ----
    funnel = {}
    c1b = {}          # per-cell C1b inputs (C of wrong runs + case sets for p_i)
    for cell, g in dist.groupby("cell"):
        # per-(cell, question) aggregates: a "case" for leave-one-run-out is a
        # question within ONE cell, not pooled across models
        case_n = g.groupby("case_id").size()
        case_A_sum = g.groupby("case_id")["A"].sum()
        case_gt = g.groupby("case_id")["ground_truth"].first()
        case_agg = {cid: _aggregate_labels(sub["answer_counts"])
                    for cid, sub in g.groupby("case_id")}
        case_ids = sorted(case_n.index)
        n_cases_total = len(case_ids)
        n_runs_total = int(len(g))

        s1_cases = s1_runs = 0
        s2_runs = 0
        valid_wrong = 0
        s3_inextract = 0
        matched = 0
        matched_case_ids = set()
        # C1b data: C (plurality share) of wrong runs, per set
        cell_wrong_C = []
        cell_matched_C = []

        for cid in case_ids:
            rows = g[g["case_id"] == cid]
            n_case = int(case_n[cid])
            gt = str(case_gt[cid])
            if n_case < 2:                       # stage-1
                s1_cases += 1
                s1_runs += n_case
                continue
            agg = case_agg[cid]
            A_sum = float(case_A_sum[cid])
            for r in rows.itertuples():
                if bool(r.no_valid_plurality):  # stage-2
                    s2_runs += 1
                    continue
                if not bool(r.is_wrong):        # correct run: not a test run
                    continue
                valid_wrong += 1
                # stage-3 extractability (mirror decompose_cell usable logic)
                A_test = float(r.A)
                p_lopo = (A_sum - A_test) / (n_case - 1)
                counts = ast.literal_eval(r.answer_counts)
                q_case = _subtract(agg, counts, gt)
                # C1b: plurality share under the D4-EXCL winner
                w = r.d4excl_winner
                c_d4 = (float(counts[w]) / float(r.total)) if w is not None else np.nan
                cell_wrong_C.append(c_d4)
                if (p_lopo < 1.0) and (len(q_case) > 0):
                    matched += 1
                    matched_case_ids.add(cid)
                    cell_matched_C.append(c_d4)
                else:
                    s3_inextract += 1

        funnel[cell] = {
            "n_cases_total": n_cases_total,
            "n_runs_total": n_runs_total,
            "stage1_excluded_cases_runs_eq_1": s1_cases,
            "stage1_excluded_runs": s1_runs,
            "stage2_excluded_runs_no_valid_plurality": s2_runs,
            "valid_wrong_runs": valid_wrong,
            "stage3_inextractable_wrong_runs": s3_inextract,
            "matched_test_runs": matched,
            "matched_cases": int(len(matched_case_ids)),
            # ---- weight table (selection rates) ----
            "run_selection_rate": matched / n_runs_total,
            "case_selection_rate_matched_over_total":
                int(len(matched_case_ids)) / n_cases_total,
        }
        c1b[cell] = {
            "wrong_C": cell_wrong_C,
            "matched_C": cell_matched_C,
            "all_case_ids": list(case_n.index),
            "matched_case_ids": sorted(matched_case_ids),
        }

    # ---- C1b: matched-set phi vs full-sample phi (D4-EXCL), MC null ----
    # phi = E[alpha_iid | wrong] / E[alpha_emp | wrong]; the (1-p)/(c-1) denom
    # cancels in the ratio, so it is reported per cell for reference only.
    phi_block = None
    if args.mc:
        import numpy as _np
        from types import SimpleNamespace
        cfg = SimpleNamespace(c_fixed=None, c_gpqa=4, aime_c_mode="mean_distinct",
                              aime_c_fixed=None)
        rng = np.random.default_rng(args.seed)
        phi_block = {}
        for cell, g in dist.groupby("cell"):
            d = c1b[cell]
            benchmark = str(g["benchmark"].iloc[0])
            K = int(g["K"].iloc[0])
            c = _C_for(None, benchmark, g, cfg)
            if c <= 1:
                c = 2.0
            p_all = float(g.groupby("case_id")["A"].mean().mean())
            denom = (1.0 - p_all) / (c - 1)
            if not d["wrong_C"]:
                phi_block[cell] = {"degraded": "no wrong runs"}
                continue
            mean_wrong = float(np.mean(d["wrong_C"]))
            mean_matched = (float(np.mean(d["matched_C"]))
                            if d["matched_C"] else np.nan)
            p_i_full = g.groupby("case_id")["A"].mean().to_numpy(dtype=float)
            sub_m = g[g["case_id"].isin(d["matched_case_ids"])]
            p_i_matched = (sub_m.groupby("case_id")["A"].mean().to_numpy(dtype=float)
                           if len(sub_m) else np.array([p_all]))
            r_full = iid_mc_plurality_perq_sample(
                p_i_full, int(c), K, args.n_sim, rng)
            r_matched = iid_mc_plurality_perq_sample(
                p_i_matched, int(c), K, args.n_sim, rng)
            e_full = r_full["E_alpha_given_wrong"]
            e_matched = r_matched["E_alpha_given_wrong"]
            k_iid_full = r_full["kappa_iid"]
            k_iid_matched = r_matched["kappa_iid"]
            k_emp_full = mean_wrong / denom if denom > 0 else np.nan
            k_emp_matched = (mean_matched / denom
                             if (mean_matched > 0 and denom > 0) else np.nan)
            phi_full = (k_iid_full / k_emp_full
                        if (np.isfinite(k_iid_full) and np.isfinite(k_emp_full)
                            and k_emp_full > 0) else np.nan)
            phi_matched = (k_iid_matched / k_emp_matched
                           if (np.isfinite(k_iid_matched) and np.isfinite(k_emp_matched)
                               and k_emp_matched > 0) else np.nan)
            phi_block[cell] = {
                "benchmark": benchmark, "K": K, "c_options": c,
                "p_all": p_all, "denom_emp": denom,
                "n_wrong_runs_full": len(d["wrong_C"]),
                "n_matched_runs": len(d["matched_C"]),
                "E_alpha_emp_wrong_full": mean_wrong,
                "E_alpha_emp_wrong_matched": mean_matched,
                "E_alpha_iid_wrong_full": e_full,
                "E_alpha_iid_wrong_matched": e_matched,
                "kappa_empirical_full": k_emp_full,
                "kappa_empirical_matched": k_emp_matched,
                "kappa_iid_full": k_iid_full,
                "kappa_iid_matched": k_iid_matched,
                "phi_full": phi_full,
                "phi_matched": phi_matched,
                "phi_delta_matched_minus_full": (phi_matched - phi_full
                                                 if np.isfinite(phi_matched)
                                                 and np.isfinite(phi_full)
                                                 else np.nan),
            }

    # ---- convention totals (cell-structure-INDEPENDENT; authoritative) ----
    # These depend only on the frozen D4-EXCL convention, not on the case
    # grouping, so they must match the frozen anchors exactly.
    total_all_unparseable = int(dist["no_valid_plurality"].sum())
    total_wrong_runs = int(dist["is_wrong"].sum())
    frozen_excl = (frozen.get("c1_eligibility", {})
                   .get("anchor_numbers", {})
                   .get("no_valid_plurality_runs"))
    frozen_pool = (frozen.get("c1_eligibility", {})
                   .get("anchor_numbers", {})
                   .get("d4_excl_wrong_pool"))
    cross = {
        "total_all_unparseable": total_all_unparseable,
        "frozen_no_valid_plurality": frozen_excl,
        "all_unparseable_matches_frozen": frozen_excl is None
        or total_all_unparseable == frozen_excl,
        "total_wrong_runs_d4_excl": total_wrong_runs,
        "frozen_d4_excl_wrong_pool": frozen_pool,
        "wrong_runs_match_frozen_pool": frozen_pool is None
        or total_wrong_runs == frozen_pool,
        "note": ("the funnel's stage-2 / valid_wrong are subsets of these "
                 "(wrong runs and all-unparseable runs that also live in "
                 "runs>=2 cases); the convention totals above are the "
                 "authoritative anchors"),
    }

    # ---- funnel totals (per-cell decomposition, for the selection rates) ----
    n_cases_total = sum(f["n_cases_total"] for f in funnel.values())
    n_runs_total = sum(f["n_runs_total"] for f in funnel.values())
    n_matched_runs = sum(f["matched_test_runs"] for f in funnel.values())
    n_matched_cases = sum(f["matched_cases"] for f in funnel.values())
    tot = {
        "n_cases_total": n_cases_total,
        "n_runs_total": n_runs_total,
        "stage1_excluded_cases": sum(f["stage1_excluded_cases_runs_eq_1"]
                                     for f in funnel.values()),
        "stage1_excluded_runs": sum(f["stage1_excluded_runs"]
                                    for f in funnel.values()),
        "stage2_excluded_runs": sum(f["stage2_excluded_runs_no_valid_plurality"]
                                    for f in funnel.values()),
        "valid_wrong_runs_in_eligible": sum(f["valid_wrong_runs"]
                                            for f in funnel.values()),
        "stage3_inextractable": sum(f["stage3_inextractable_wrong_runs"]
                                    for f in funnel.values()),
        "matched_test_runs": n_matched_runs,
        "matched_cases": n_matched_cases,
        "run_selection_rate": n_matched_runs / n_runs_total,
        "case_selection_rate": n_matched_cases / n_cases_total,
    }

    out = {
        "schema_version": "1.0",
        "generated_by": "kappa_matched_set.py",
        "args": vars(args),
        "note": ("C1a selection funnel (R3-Q1 denominator) under the frozen "
                 "D4-EXCL convention. Evidence only -- not a paper number. The "
                 "matched-set phi vs full-sample phi (C1b) is a separate MC "
                 "step. 'inextractable' wrong runs (LOO p_hat_i==1 or empty "
                 "leave-one-run-out wrong support) are reported separately and "
                 "NOT assigned a value, per plan Step 1.1."),
        "convention": frozen.get("effective_main_convention"),
        "funnel_per_cell": funnel,
        "totals": tot,
        "cross_check_vs_frozen": cross,
        "phi_matched_vs_full": phi_block,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)

    print(f"wrote {args.output}")
    print(f"{'cell':42s} {'cases':>5} {'runs':>5} {'s1c':>4} {'s2r':>4} "
          f"{'vwr':>4} {'s3x':>4} {'match':>5} {'mcase':>5} {'run%':>6}")
    for c, f in sorted(funnel.items()):
        print(f"{c:42s} {f['n_cases_total']:5d} {f['n_runs_total']:5d} "
              f"{f['stage1_excluded_cases_runs_eq_1']:4d} "
              f"{f['stage2_excluded_runs_no_valid_plurality']:4d} "
              f"{f['valid_wrong_runs']:4d} {f['stage3_inextractable_wrong_runs']:4d} "
              f"{f['matched_test_runs']:5d} {f['matched_cases']:5d} "
              f"{f['run_selection_rate']:6.3f}")
    print(f"\nFUNNEL TOTALS: cases={tot['n_cases_total']} runs={tot['n_runs_total']}")
    print(f"  stage1 (runs=1 cases): {tot['stage1_excluded_cases']} cases "
          f"/ {tot['stage1_excluded_runs']} runs")
    print(f"  stage2 (no-valid-plurality, in eligible cases): "
          f"{tot['stage2_excluded_runs']} runs")
    print(f"  wrong runs in eligible cases: {tot['valid_wrong_runs_in_eligible']}")
    print(f"  stage3 (inextractable): {tot['stage3_inextractable']}")
    print(f"  matched: {tot['matched_test_runs']} runs / "
          f"{tot['matched_cases']} cases")
    print(f"  run selection rate={tot['run_selection_rate']:.3f} "
          f"case selection rate={tot['case_selection_rate']:.3f}")
    print(f"convention cross-check: all-unparseable={total_all_unparseable} "
          f"== frozen({frozen_excl}): {cross['all_unparseable_matches_frozen']}; "
          f"wrong_runs={total_wrong_runs} == frozen_pool({frozen_pool}): "
          f"{cross['wrong_runs_match_frozen_pool']}")
    if phi_block is not None:
        print(f"\nC1b matched-phi vs full-phi (D4-EXCL, n_sim={args.n_sim}):")
        print(f"{'cell':42s} {'k_emp_f':>8s} {'k_emp_m':>8s} "
              f"{'k_iid_f':>8s} {'k_iid_m':>8s} {'phi_full':>9s} {'phi_match':>9s} {'delta':>8s}")
        for c, b in sorted(phi_block.items()):
            if b.get("degraded"):
                print(f"{c:42s} {b['degraded']}")
                continue
            print(f"{c:42s} {b['kappa_empirical_full']:8.4f} "
                  f"{b['kappa_empirical_matched']:8.4f} "
                  f"{b['kappa_iid_full']:8.4f} {b['kappa_iid_matched']:8.4f} "
                  f"{b['phi_full']:9.4f} {b['phi_matched']:9.4f} "
                  f"{b['phi_delta_matched_minus_full']:+8.4f}")


if __name__ == "__main__":
    main()
