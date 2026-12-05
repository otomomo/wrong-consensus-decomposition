#!/usr/bin/env python3
"""8-cell Spearman matrix: phi (C-invariant) AND Gamma_emp (kappa_empirical)
vs difficulty (p), answer-space size (C), and open/closed indicator.

Revision forensic evidence (written under verify/), NOT a new paper number.
Extends the committed phi_association.py (phi-only) by adding Gamma_emp, so the
Appendix-C rewrite (T3) rests on one committed source.

Reads:  results/kappa_rival_preference.json (canonical 8 cells)
Output: results/appendix_c_corr.json
"""
import argparse
import json
import os

import numpy as np
from scipy import stats


def _sp(a, b):
    r = stats.spearmanr(a, b)
    return {"rho": float(r.correlation), "p": float(r.pvalue)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True,
                    help="canonical 8-cell table (kappa_rival_preference.json)")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    d = json.load(open(args.input))
    cells = d["cells"]
    phi = np.array([c["share_explained_mech"] for c in cells])
    gamma = np.array([c["kappa_empirical"] for c in cells])  # Gamma_emp
    p = np.array([c["p"] for c in cells])
    C = np.array([c["C_options"] for c in cells])
    open_flag = np.array([0 if c["benchmark"] == "gpqa_diamond" else 1
                          for c in cells])
    phi_rank = stats.rankdata(phi, method="average")
    gamma_rank = stats.rankdata(gamma, method="average")
    p_rank = stats.rankdata(p, method="average")
    C_rank = stats.rankdata(C, method="average")

    out = {
        "schema_version": "1.0",
        "generated_by": "appendix_c_corr.py",
        "args": vars(args),
        "note": ("Descriptive Spearman over the 8 cells (n=8, observational; the "
                 "three candidate drivers are mutually confounded). "
                 "phi = share_explained_mech (C-invariant); "
                 "gamma_emp = kappa_empirical = E[alpha|wrong]/((1-p)/(C-1)), "
                 "whose dimension depends on C (hence not comparable across C)."),
        "n_cells": int(len(cells)),
        "labels": [f"{c['model']}|{c['benchmark']}|{c['prompt']}" for c in cells],
        "phi": [float(x) for x in phi],
        "gamma_emp": [float(x) for x in gamma],
        "p": [float(x) for x in p],
        "C": [float(x) for x in C],
        "open": [int(x) for x in open_flag],
        "open_definition": ("open=1 for aime (open-ended numeric answer), "
                            "open=0 for gpqa_diamond (4-choice MCQ). Defined ONLY "
                            "in appendix_c_corr.py; the V2 donor script "
                            "(runs_per_case_hist.py) has no open metric, so no "
                            "cross-script sign conflict is possible."),
        "phi_rank": [float(x) for x in phi_rank],
        "gamma_emp_rank": [float(x) for x in gamma_rank],
        "p_rank": [float(x) for x in p_rank],
        "C_rank": [float(x) for x in C_rank],
        "mirror_check": {
            "claim": ("phi-open = -0.8728716 vs gamma-open = +0.8728716 (exact "
                      "magnitude mirror) is a GENUINE mirror, not a sign bug"),
            "sign_flip_ruled_out": ("both correlations use the identical open_flag "
                                    "in this single script; a sign-convention bug "
                                    "would flip BOTH (giving -0.87/-0.87), never "
                                    "produce a mirror"),
            "phi_open_groups": {
                "aime_open_mean": float(phi[open_flag == 1].mean()),
                "gpqa_closed_mean": float(phi[open_flag == 0].mean()),
                "direction": "phi LOWER on open (aime) cells -> rho(phi,open) < 0",
            },
            "gamma_open_groups": {
                "aime_open_mean": float(gamma[open_flag == 1].mean()),
                "gpqa_closed_mean": float(gamma[open_flag == 0].mean()),
                "direction": ("gamma HIGHER on open (aime) cells -> "
                              "rho(gamma,open) > 0"),
            },
            "theory": ("phi is C-invariant coverage (lower on high-C/open cells); "
                       "gamma_emp = kappa_empirical scales with C (higher on "
                       "high-C/open cells); opposite open-direction is expected."),
            "exact_value": ("abs(rho) = 4/sqrt(21) = 0.8728716, the clean "
                            "rank-biserial for this 5-open/3-closed split -> "
                            "structural, not a convention artifact"),
        },
        "spearman": {
            "phi_vs_p": _sp(phi, p),
            "phi_vs_C": _sp(phi, C),
            "phi_vs_open": _sp(phi, open_flag),
            "gamma_emp_vs_p": _sp(gamma, p),
            "gamma_emp_vs_C": _sp(gamma, C),
            "gamma_emp_vs_open": _sp(gamma, open_flag),
        },
    }
    out["paper_attribution_finding"] = {
        "issue": ("paper Appendix C currently attributes 'r_s = -0.76 with "
                  "answer-space size C' to Gamma_emp; the value -0.761 is actually the "
                  "phi_vs_C correlation (phi is the C-invariant coverage). The true "
                  "Gamma_emp vs C correlation is +0.913 (gamma_emp_vs_C), not -0.76."),
        "phi_vs_C": float(out["spearman"]["phi_vs_C"]["rho"]),
        "gamma_emp_vs_C": float(out["spearman"]["gamma_emp_vs_C"]["rho"]),
        "fix": ("T3 should cite phi_vs_C = -0.76 (phi lower on high-C/open cells) and, if a "
                "Gamma_emp/C figure is kept, gamma_emp_vs_C = +0.91 (Gamma_emp higher on "
                "high-C cells). Do not attach -0.76 to Gamma_emp."),
    }
    out["coefficient_naming"] = ("the three 'rank correlations' are scipy.stats.spearmanr "
                                 "over the 8 cells; with the binary open indicator this is "
                                 "the tie-corrected rank-biserial, here at the n=8 structural "
                                 "ceiling 4/sqrt(21)=0.87 (perfect separation). In T3 these "
                                 "are labeled 'rank correlation r_s' and marked "
                                 "'descriptive only' (n=8, mutually confounded drivers, not "
                                 "a causal claim).")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.output}")
    s = out["spearman"]
    print(f"phi_vs_p        rho={s['phi_vs_p']['rho']:+.3f}  p={s['phi_vs_p']['p']:.4f}   (expect +)")
    print(f"gamma_emp_vs_p  rho={s['gamma_emp_vs_p']['rho']:+.3f}  p={s['gamma_emp_vs_p']['p']:.4f}   (expect -)")
    print(f"gamma_emp values: {[round(x, 3) for x in out['gamma_emp']]}")
    mc = out["mirror_check"]
    print(f"MIRROR CHECK: phi open-ame={mc['phi_open_groups']['aime_open_mean']:.4f} "
          f"gpqa={mc['phi_open_groups']['gpqa_closed_mean']:.4f}")
    print(f"             gamma open-ame={mc['gamma_open_groups']['aime_open_mean']:.4f} "
          f"gpqa={mc['gamma_open_groups']['gpqa_closed_mean']:.4f}")
    print(f"             phi_rank={out['phi_rank']}")
    print(f"             gamma_rank={out['gamma_emp_rank']}")
    print(f"             4/sqrt(21)={4/np.sqrt(21):.7f}  "
          f"(matches abs(rho)={abs(s['phi_vs_open']['rho']):.7f})")


if __name__ == "__main__":
    main()
