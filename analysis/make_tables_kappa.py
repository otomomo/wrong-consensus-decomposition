#!/usr/bin/env python3
"""Regenerate the Table 2 / Table 3 LaTeX rows from the canonical JSON.

Evidence contract: every table number is traceable to the
committed evidence file; the table is regenerated, never hand-edited.

Reads:  results/kappa_rival_preference.json  (canonical P1-1 artifact)
Writes: stdout — LaTeX rows for tab:samples (cases/runs/wrong/test runs),
        tab:kappa (p, kappa_emp, kappa_rival, phi, clustered CI, mc-miss)
        and the kappa_iid footnote list.

Usage:
  python3 analysis/make_tables_kappa.py --input results/kappa_rival_preference.json
"""
import argparse
import json

CELL_ORDER = [
    ("gpt-4.1", "aime", "zero_shot", "4.1", "AIME-ZS"),
    ("gpt-4.1", "gpqa_diamond", "zero_shot", "4.1", "GPQA-ZS"),
    ("gpt-4.1-mini", "aime", "chain_of_thought", "4.1-mini", "AIME-CoT"),
    ("gpt-4.1-mini", "aime", "zero_shot", "4.1-mini", "AIME-ZS"),
    ("gpt-4.1-mini", "gpqa_diamond", "chain_of_thought", "4.1-mini", "GPQA-CoT"),
    ("gpt-4.1-mini", "gpqa_diamond", "zero_shot", "4.1-mini", "GPQA-ZS"),
    ("gpt-4.1-nano", "aime", "zero_shot", "4.1-nano", "AIME-ZS"),
    ("gpt-4.1-nano", "gpqa_diamond", "zero_shot", "4.1-nano", "GPQA-ZS"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results/kappa_rival_preference.json")
    args = ap.parse_args()
    d = json.load(open(args.input))
    by_key = {(c["model"], c["benchmark"], c["prompt"]): c for c in d["cells"]}

    print("% tab:samples rows (Model & Prompt & cases & runs & wrong runs & test runs)")
    for m, b, p, mlab, plab in CELL_ORDER:
        c = by_key[(m, b, p)]
        print(f"\\texttt{{{mlab}}} & {plab} & {c['n_cases']} & {c['n_runs']} & "
              f"{c['n_wrong']} & {c['n_test_runs']} \\\\")

    print()
    print("% tab:kappa rows (Model & Prompt & p & k_emp & k_rival & phi & phi CI & mc-miss)")
    for m, b, p, mlab, plab in CELL_ORDER:
        c = by_key[(m, b, p)]
        lo, hi = c["share_explained_mech_ci_clustered"]
        print(f"\\texttt{{{mlab}}} & {plab} & {c['p']:.3f} & "
              f"{c['kappa_empirical']:.2f} & {c['kappa_rival_case']:.2f} & "
              f"{c['share_explained_mech']:.3f} & [{lo:.3f}, {hi:.3f}] & "
              f"{c['n_mc_miss']}/{c['n_test_all_q_definable']} \\\\")

    print()
    iid = ", ".join(f"{by_key[(m,b,p)]['kappa_iid_perq']:.2f}"
                    for m, b, p, _, _ in CELL_ORDER)
    print(f"% iid footnote: {iid}")

    print()
    gpqa = [by_key[k]["share_explained_mech"] for k, *_ in
            ((k,) for k in by_key) if by_key[k]["benchmark"] == "gpqa_diamond"]
    aime = [by_key[k]["share_explained_mech"] for k, *_ in
            ((k,) for k in by_key) if by_key[k]["benchmark"] == "aime"]
    print(f"% ranges: GPQA [{min(gpqa):.3f}, {max(gpqa):.3f}]  "
          f"AIME [{min(aime):.3f}, {max(aime):.3f}]")
    print(f"% percent: GPQA {min(gpqa)*100:.0f}--{max(gpqa)*100:.0f}%  "
          f"AIME {min(aime)*100:.0f}--{max(aime)*100:.0f}%")


if __name__ == "__main__":
    main()
