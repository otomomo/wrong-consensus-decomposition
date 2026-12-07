#!/usr/bin/env python3
"""Render the split-half placebo verdict from the frozen rule (PLACEBO_prereg_v2.md).

Pure rule-rendering — NO narrative, NO number-fitting. Reads the 8 full-precision
`placebo_full_*.json` cells (4 C6 real + 4 E1 no-bias controls), applies the
frozen branch rule per (benchmark, model) against the benchmark-specific floor,
and reports the M/T/R branch + robustness rider + reopen-clause flags.

Frozen rule (analysis/PLACEBO_prereg_v2.md):
  - PRIMARY = d_own_perunit (ratio-then-average, runner-cluster CI)  [§2]
  - floor(B) = E1[B] d_own_perunit band, BENCHMARK-SPECIFIC, no cross-B transfer [§3]
  - branch [§4]:
        M  : CI(C6) overlaps floor(E1)
        T  : CI(C6) entirely BELOW floor (negative exclusion, d_own<0)  -> real within-run clustering
        R  : CI(C6) entirely ABOVE floor (positive exclusion, d_own>0)  -> benign dispersion, no forced verdict
  - rider [§4]: d_pooledcase / d_matchedK should point same direction as d_own
  - reopen [§5]: AIME branch T; rider flips sign; E1 AIME floor outside smoke [0.030,0.051]

Model-matched pairing (defensible refinement of the per-benchmark rule):
  gpt-4.1     <-> e1_41 ;  gpt-4.1-mini <-> e1_mini ;  gpqa_diamond <-> gpqa
Read-only: never writes to the running farm's inputs.
"""
import argparse
import json
import os


# (label, benchmark, model) -> (c6_filename, e1_filename)
PAIRS = [
    ("AIME / 4.1",     "aime", "gpt-4.1",      "placebo_full_c6_gpt-4.1_aime.json",           "placebo_full_e1_41_aime.json"),
    ("AIME / mini",    "aime", "gpt-4.1-mini", "placebo_full_c6_gpt-4.1-mini_aime.json",      "placebo_full_e1_mini_aime.json"),
    ("GPQA / 4.1",     "gpqa", "gpt-4.1",      "placebo_full_c6_gpt-4.1_gpqa_diamond.json",   "placebo_full_e1_41_gpqa.json"),
    ("GPQA / mini",    "gpqa", "gpt-4.1-mini", "placebo_full_c6_gpt-4.1-mini_gpqa_diamond.json", "placebo_full_e1_mini_gpqa.json"),
]

SMOKE_AIME_FLOOR = (0.030, 0.051)  # §5 reopen condition 3 (E1 AIME smoke band)


def _load(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _resolve(base_dir, name):
    """Return the first existing candidate path for `name` under base_dir.

    Tolerates the launch-script double-prefix naming for E1 controls:
    launch_placebo_full.sh builds out="placebo_full_e1_${f}.json" with
    f in {e1_41_aime, e1_mini_aime, e1_41_gpqa, e1_mini_gpqa}, i.e. the
    actual file is placebo_full_e1_e1_<x>.json, while the canonical name
    here is placebo_full_e1_<x>.json. Try both so the render works whether
    the farm used the double prefix or a re-launched clean single prefix.
    """
    head, sep, rest = name.partition("placebo_full_")
    candidates = [name]
    if sep:
        candidates.append(head + "placebo_full_e1_" + rest)  # double-prefix variant
    for cand in candidates:
        p = os.path.join(base_dir, cand)
        if os.path.exists(p):
            return p
    return os.path.join(base_dir, name)  # canonical; _load will return None


def _branch(c6_ci, floor_ci):
    """Frozen branch rule (§4): below=T (clustering), above=R (reverse), overlap=M.

    Sign theorem: d_own negative => real clustering (T); d_own positive => reverse (R).
    C6 below E1 floor => more clustering than control => T.
    C6 above E1 floor => less clustering (dispersion) => R.
    """
    if not c6_ci or not floor_ci or len(c6_ci) != 2 or len(floor_ci) != 2:
        return "INDETERMINATE"
    lo, hi = c6_ci
    flo, fhi = floor_ci
    if hi < flo:
        return "T"
    if lo > fhi:
        return "R"
    return "M"


def _finite(x):
    return isinstance(x, (int, float)) and x == x


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="results", help="dir holding placebo_full_*.json")
    ap.add_argument("--out", default="results/placebo_verdict.json",
                    help="committed verdict JSON output")
    a = ap.parse_args()

    verdict = []
    any_aime_t = False
    any_rider_flip = False
    e1_aime_floor_out_of_smoke = False

    for label, bench, model, c6fn, e1fn in PAIRS:
        c6_path = _resolve(a.dir, c6fn)
        e1_path = _resolve(a.dir, e1fn)
        c6 = _load(c6_path)
        e1 = _load(e1_path)
        rec = {
            "label": label, "benchmark": bench, "model": model,
            "c6_file": os.path.basename(c6_path), "e1_file": os.path.basename(e1_path),
            "c6_loaded": c6 is not None, "e1_loaded": e1 is not None,
        }
        if c6 is None or e1 is None:
            rec["branch"] = "PENDING"
            rec["doc_branch"] = "PENDING (cell not landed yet — farm still running)"
            rec["note"] = "cell not landed yet (farm still running)"
            verdict.append(rec)
            continue

        d = c6.get("d_own_perunit")
        ci = c6.get("d_own_perunit_ci")
        fl = e1.get("d_own_perunit")
        fci = e1.get("d_own_perunit_ci")

        rec.update({
            "c6_d_own_perunit": d, "c6_ci": ci,
            "floor_e1_d_own_perunit": fl, "floor_e1_ci": fci,
            "branch": _branch(ci, fci),
        })

        # robustness rider (point estimates, CI-less) — same direction as d_own?
        d_pc = c6.get("d_pooledcase_pooled")
        d_mk = c6.get("d_matched_pooled")
        rider = {}
        for name, val in (("d_pooledcase", d_pc), ("d_matchedK", d_mk)):
            if _finite(val) and _finite(d):
                rider[name] = {"value": val, "same_sign_as_primary": (val > 0) == (d > 0)}
            else:
                rider[name] = {"value": val, "same_sign_as_primary": None}
        rec["rider"] = rider

        # reopen flags (§5) + doc_branch (which pre-written paragraph to copy)
        if bench == "aime":
            pair_rider_flip = any(r.get("same_sign_as_primary") is False for r in rider.values())
            pair_floor_out = False
            if fci and _finite(fl):
                flo, fhi = fci
                in_smoke = (SMOKE_AIME_FLOOR[0] <= flo and fhi <= SMOKE_AIME_FLOOR[1])
                overlaps_smoke = (flo <= SMOKE_AIME_FLOOR[1] and fhi >= SMOKE_AIME_FLOOR[0])
                pair_floor_out = not in_smoke and not overlaps_smoke
            blocking = pair_rider_flip or pair_floor_out
            if blocking:
                rec["doc_branch"] = "I  [§5.2/§5.3 BLOCKING: floor invalid — park, re-take/re-freeze floor BEFORE any C6 AIME verdict]"
            elif rec["branch"] == "T":
                rec["doc_branch"] = "T  [§5.1: select branch-T verbatim]"
            elif rec["branch"] == "M":
                rec["doc_branch"] = "M"
            else:  # R
                rec["doc_branch"] = "I  [§4 R reverse — report, do not force; fallback INDETERMINATE]"
            if rec["branch"] == "T":
                any_aime_t = True
            if pair_rider_flip:
                any_rider_flip = True
            if pair_floor_out:
                e1_aime_floor_out_of_smoke = True
        else:  # gpqa
            rec["doc_branch"] = f"GPQA-{rec['branch']}"

        verdict.append(rec)

    out = {
        "provenance": {
            "rule": "analysis/PLACEBO_prereg_v2.md (FROZEN 2026-11-09)",
            "primary": "d_own_perunit (runner-cluster CI)", "floor": "E1 no-bias control, benchmark-specific",
            "input_dir": a.dir,
            "note": "PURE rule-rendering; branch selected by §4 overlap/exclusion, not narrative",
        },
        "verdict": verdict,
        "reopen_flags": {
            "aime_branch_T": any_aime_t,
            "rider_sign_flip": any_rider_flip,
            "e1_aime_floor_outside_smoke": e1_aime_floor_out_of_smoke,
            "any_reopen": any_aime_t or any_rider_flip or e1_aime_floor_out_of_smoke,
        },
        "all_landed": all(r["c6_loaded"] and r["e1_loaded"] for r in verdict),
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)

    # compact console table
    print(f"{'pair':<14} {'branch':<5} {'d_own':>9} {'CI':>20} {'floor':>9} {'floorCI':>20}")
    for r in verdict:
        if not (r.get("c6_loaded") and r.get("e1_loaded")):
            print(f"{r['label']:<14} {r.get('branch','PENDING'):<5}  (pending)")
            continue
        ci = r.get("c6_ci") or [None, None]
        fci = r.get("floor_e1_ci") or [None, None]
        cis = f"[{ci[0]:+.4f},{ci[1]:+.4f}]"
        fcs = f"[{fci[0]:+.4f},{fci[1]:+.4f}]"
        print(f"{r['label']:<14} {r['branch']:<5} {r['c6_d_own_perunit']:+.4f} {cis:>20} "
              f"{r['floor_e1_d_own_perunit']:+.4f} {fcs:>20}")
    print("\n=== doc_branch (which pre-written paragraph to copy) ===")
    for r in verdict:
        print(f"  {r['label']:<14} -> {r.get('doc_branch', 'N/A')}")
    print("\nreopen flags:", json.dumps(out["reopen_flags"]))
    print("all_landed:", out["all_landed"])


if __name__ == "__main__":
    main()
