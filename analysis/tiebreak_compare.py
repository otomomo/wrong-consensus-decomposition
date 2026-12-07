#!/usr/bin/env python3
"""Random-vs-argmin tie-break sensitivity for the headline phi (closes #18).

Compares the per-case plurality share phi under the two plurality tie-break
rules, per cell:

  * argmin   : smallest-label tie-break  (the FROZEN headline, rule 19)
  * random   : uniform among tied labels (sensitivity), fixed --tie-seed

Both runs come from the SAME canonical pipeline (analysis/kappa_rival_preference.py),
differing ONLY in --tie-break. phi = share_explained_mech =
kappa_rival_case / kappa_empirical_subset. The reported quantity is
delta_phi = phi_random - phi_argmin per cell, and max |delta_phi|.

Interpretation: a small |delta_phi| (<< the C2 bootstrap SE, ~0.009-0.050) means
the headline conclusion is NOT an artifact of the argmin small-label tie-break;
a large or direction-flipping |delta_phi| would mean the tie-break rule matters
and must be disclosed.

Pure post-hoc: reads two committed pipeline outputs, does NO Monte Carlo.

Usage:
    python3 analysis/tiebreak_compare.py \
        --random results/tb_random.json \
        --argmin results/kappa_rival_preference.json \
        --out results/tiebreak_sensitivity.json
"""
from __future__ import annotations

import argparse
import json
import os


def _phi_map(path: str) -> dict[str, dict]:
    with open(path) as f:
        d = json.load(f)
    m: dict[str, dict] = {}
    for row in d.get("cells", []):
        cell = row.get("cell") or (
            f"{row.get('model')}|{row.get('benchmark')}|{row.get('prompt')}"
        )
        phi = row.get("share_explained_mech")
        if cell is None or phi is None:
            continue
        m[cell] = {
            "phi": phi,
            "kappa_rival_case": row.get("kappa_rival_case"),
            "kappa_empirical_subset": row.get("kappa_empirical_subset"),
            "n_test_runs": row.get("n_test_runs"),
        }
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--random", required=True,
                    help="kappa_rival_preference.py --tie-break random output (all 8 cells)")
    ap.add_argument("--argmin", required=True,
                    help="kappa_rival_preference.py --tie-break argmin output (the headline)")
    ap.add_argument("--out", default="results/tiebreak_sensitivity.json")
    ap.add_argument("--se-tol", type=float, default=0.0,
                    help="optional: compare |delta| to a per-cell bootstrap SE if supplied")
    args = ap.parse_args()

    rand = _phi_map(args.random)
    amin = _phi_map(args.argmin)
    cells = sorted(set(rand) | set(amin))

    out_cells = []
    for cell in cells:
        r, a = rand.get(cell), amin.get(cell)
        if r is None or a is None:
            out_cells.append({"cell": cell, "error": "missing in one of the two runs"})
            continue
        delta = r["phi"] - a["phi"]
        out_cells.append({
            "cell": cell,
            "phi_argmin": a["phi"],
            "phi_random": r["phi"],
            "delta_phi_random_minus_argmin": delta,
            "abs_delta": abs(delta),
            "kappa_rival_case_argmin": a.get("kappa_rival_case"),
            "kappa_rival_case_random": r.get("kappa_rival_case"),
        })

    ok = [c for c in out_cells if "error" not in c]
    max_abs = max((c["abs_delta"] for c in ok), default=None)
    any_flip = any(
        (c["phi_argmin"] < 1.0) != (c["phi_random"] < 1.0) for c in ok
    ) if ok else False
    out = {
        "schema_version": "1.0",
        "generated_by": "tiebreak_compare.py (post-hoc, no MC)",
        "purpose": (
            "Tie-break sensitivity: phi under random vs argmin plurality "
            "tie-break, same canonical pipeline, differ only in --tie-break. "
            "Closes issue #18. Small |delta_phi| (<< C2 "
            "bootstrap SE) => headline is not an argmin-tie-break artifact."
        ),
        "inputs": {"random": args.random, "argmin": args.argmin},
        "n_cells": len(ok),
        "max_abs_delta_phi": max_abs,
        "any_phi_gt1_flip": any_flip,
        "cells": out_cells,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    print("\n=== tie-break sensitivity (phi_random vs phi_argmin) ===")
    print(f"{'cell':45} {'argmin':>8} {'random':>8} {'delta':>8} {'|d|':>7}")
    for c in out_cells:
        if "error" in c:
            print(f"{c['cell']:45}  {c['error']}")
            continue
        print(
            f"{c['cell']:45} {c['phi_argmin']:8.4f} {c['phi_random']:8.4f} "
            f"{c['delta_phi_random_minus_argmin']:+8.4f} {c['abs_delta']:7.4f}"
        )
    if max_abs is not None:
        print(f"\nmax |delta_phi| = {max_abs:.4f}; any phi>1 flip = {any_flip}")


if __name__ == "__main__":
    main()
