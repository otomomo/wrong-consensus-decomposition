#!/usr/bin/env python3
"""E2: Counterexample showing φ > 1 is structurally possible.

NULL DECLARATION (required per null_specification):
  This counterexample uses the IID null (κ_iid / κ_emp).
  The rival null is not applicable here (single case, no other runs for LOO).
  The purpose is to show φ is unbounded above under ANY null,
  not to compute the headline rival-null φ.

SETUP:
  C=3 options: A (correct), B, C (two wrong).
  N=2 votes per run.
  Model behavior: ALWAYS produces exactly {B:1, C:1} (deterministic 50/50 split).
  Tie-break: argmin (smallest label → B wins ties).

CLOSED-FORM ENUMERATION (exact, no MC):
  Under the i.i.d. null (each vote independently B or C with p=1/2):
    4 equiprobable outcomes (each p=1/4):
      (B,B): B wins 2/2, α=1.0, wrong
      (B,C): tie → B wins 1/2, α=0.5, wrong
      (C,B): tie → B wins 1/2, α=0.5, wrong
      (C,C): C wins 2/2, α=1.0, wrong
    E[α | wrong] = (1 + 0.5 + 0.5 + 1) / 4 = 0.75 (exact)

  Empirical (deterministic):
    Always {B:1, C:1} → tie → B → α = 1/2 = 0.5 (exact)

  φ = 0.75 / 0.5 = 3/2 (exact, not an MC estimate)

  Under uniform-over-all-3 (A, B, C each p=1/3):
    9 equiprobable outcomes (each p=1/9):
      (A,A): A wins 2/2, α=1.0, CORRECT
      (A,B): tie A:B → A wins 1/2, α=0.5, CORRECT
      (A,C): tie A:C → A wins 1/2, α=0.5, CORRECT
      (B,A): tie A:B → A wins 1/2, α=0.5, CORRECT
      (B,B): B wins 2/2, α=1.0, WRONG
      (B,C): tie B:C → B wins 1/2, α=0.5, WRONG
      (C,A): tie A:C → A wins 1/2, α=0.5, CORRECT
      (C,B): tie B:C → B wins 1/2, α=0.5, WRONG
      (C,C): C wins 2/2, α=1.0, WRONG
    Wrong outcomes: (B,B), (B,C), (C,B), (C,C) → 4/9
    E[α | wrong] = (1 + 0.5 + 0.5 + 1) / 4 = 0.75 (same as above)

  φ = 0.75 / 0.5 = 3/2 under EITHER null specification.

INTERPRETATION:
  φ > 1 is structurally possible. The empirical answer distribution
  ({B:1, C:1} deterministic) is more dispersed than the i.i.d. benchmark
  (which sometimes produces a unanimous plurality). This is a property of
  the deterministic-split + tie-break interaction, not a sampling artifact.

  Implication for the paper: φ is NOT bounded above by 1.
  Values > 1 indicate that the empirical plurality share is LOWER than
  the null-model prediction, i.e., the empirical distribution is more
  dispersed (or the tie-breaker is more damaging) than the null assumes.

Output: experiments/counterexample/e2_counterexample.json
"""
import json
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "verify", "e2_counterexample.json")


def enumerate_uniform_2():
    """Exact enumeration: i.i.d. over {B, C} only, N=2 votes."""
    # 4 outcomes, each with probability 1/4
    outcomes = [
        ("B", "B", 1.0, True),   # B wins 2/2, wrong
        ("B", "C", 0.5, True),   # tie → B, wrong
        ("C", "B", 0.5, True),   # tie → B, wrong
        ("C", "C", 1.0, True),   # C wins 2/2, wrong
    ]
    # All outcomes are wrong (A never appears)
    e_alpha_wrong = sum(alpha for _, _, alpha, wrong in outcomes if wrong) / 4
    return e_alpha_wrong  # = 0.75 exactly


def enumerate_uniform_3():
    """Exact enumeration: i.i.d. over {A, B, C}, N=2 votes."""
    # 9 outcomes, each with probability 1/9
    # (v1, v2, plurality_alpha, is_wrong)
    outcomes = [
        ("A", "A", 1.0, False),  # A wins 2/2, correct
        ("A", "B", 0.5, False),  # tie → A, correct
        ("A", "C", 0.5, False),  # tie → A, correct
        ("B", "A", 0.5, False),  # tie → A, correct
        ("B", "B", 1.0, True),   # B wins 2/2, wrong
        ("B", "C", 0.5, True),   # tie → B, wrong
        ("C", "A", 0.5, False),  # tie → A, correct
        ("C", "B", 0.5, True),   # tie → B, wrong
        ("C", "C", 1.0, True),   # C wins 2/2, wrong
    ]
    wrong = [(v1, v2, alpha) for v1, v2, alpha, w in outcomes if w]
    e_alpha_wrong = sum(alpha for _, _, alpha in wrong) / len(wrong)
    p_wrong = len(wrong) / 9
    return e_alpha_wrong, p_wrong  # (0.75, 4/9)


def main():
    # Exact values (no MC)
    k_emp = 0.5  # deterministic: always {B:1, C:1} → tie → B → α=0.5
    k_iid_2 = enumerate_uniform_2()  # 0.75 exact
    k_iid_3, p_wrong_3 = enumerate_uniform_3()  # (0.75, 4/9)

    phi = k_iid_2 / k_emp  # = 1.5 exact

    result = {
        "counterexample": "E2: φ > 1 is structurally possible (exact, closed-form)",
        "null_declaration": {
            "null_used": "iid (uniform over wrong options)",
            "rival_null_applicable": False,
            "reason": "Single case, no other runs for LOO. Purpose is to show "
                      "φ is unbounded above, not to compute headline rival-null φ.",
            "uniform_over": "Both specifications (uniform-over-2 and uniform-over-3) "
                            "give the same φ = 3/2."
        },
        "setup": {
            "C_total": 3,
            "correct": "A",
            "wrong_labels": ["B", "C"],
            "N_votes": 2,
            "model_behavior": "deterministic 50/50 split between B and C (A never appears)",
            "tie_break": "argmin (smallest label → B wins B:C tie)",
            "method": "closed-form enumeration (exact, no MC)",
        },
        "exact_values": {
            "kappa_empirical": "1/2 = 0.5",
            "kappa_iid_uniform2": "3/4 = 0.75",
            "kappa_iid_uniform3": "3/4 = 0.75 (4/9 outcomes wrong, E[α|wrong]=3/4)",
            "phi": "3/2 = 1.5 (exact)",
        },
        "enumeration_uniform2": {
            "n_outcomes": 4,
            "outcomes": [
                {"votes": "(B,B)", "plurality": "B", "alpha": 1.0, "wrong": True},
                {"votes": "(B,C)", "plurality": "B (tie→argmin)", "alpha": 0.5, "wrong": True},
                {"votes": "(C,B)", "plurality": "B (tie→argmin)", "alpha": 0.5, "wrong": True},
                {"votes": "(C,C)", "plurality": "C", "alpha": 1.0, "wrong": True},
            ],
            "p_wrong": "4/4 = 1 (A never appears under this null)",
            "E_alpha_given_wrong": "3/4",
        },
        "enumeration_uniform3": {
            "n_outcomes": 9,
            "wrong_outcomes": 4,
            "correct_outcomes": 5,
            "p_wrong": "4/9",
            "E_alpha_given_wrong": "3/4",
        },
        "phi": 1.5,
        "phi_exact_fraction": "3/2",
        "phi_exceeds_1": True,
        "interpretation": (
            "φ > 1 is structurally possible. The empirical answer distribution "
            "({B:1, C:1} deterministic) produces a lower plurality share (0.5) "
            "than the i.i.d. benchmark (0.75) because the i.i.d. null sometimes "
            "produces a unanimous plurality (α=1.0) while the deterministic "
            "split always produces a tie (α=0.5). This is a structural property "
            "of the deterministic-split + tie-break interaction."
        ),
        "paper_implication": (
            "φ is NOT bounded above by 1. Values > 1 indicate that the "
            "empirical plurality share is LOWER than the null-model prediction — "
            "the empirical distribution is more dispersed (or the tie-breaker "
            "more damaging) than the null assumes. This does NOT indicate "
            "'negative correlation' in the statistical sense; it reflects the "
            "geometry of the deterministic split + tie-break."
        ),
        "use_in_paper": (
            "T1: replace 'lies in [0,1]' with 'can exceed 1; values > 1 "
            "arise when the empirical plurality share is lower than the "
            "null prediction (e.g., deterministic tie-split + argmin tie-break). "
            "See Supplementary Note E2 for the exact counterexample.'"
        ),
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(f"κ_emp = {k_emp} (exact)")
    print(f"κ_iid = {k_iid_2} (exact, uniform-over-2)")
    print(f"κ_iid = {k_iid_3} (exact, uniform-over-3, p_wrong={p_wrong_3:.4f})")
    print(f"φ     = {phi} (= 3/2, exact)")
    print(f"φ > 1: {phi > 1.0}")
    print(f"Written: {OUT}")


if __name__ == "__main__":
    main()
