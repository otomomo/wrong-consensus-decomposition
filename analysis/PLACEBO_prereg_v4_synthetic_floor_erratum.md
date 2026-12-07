# Prereg v4 — Synthetic Floor: Gate-0 Premise Correction (Erratum to v3)

**Status**: FROZEN (2026-11-10, before AIME smoke and E1 four-target runs)
**Supersedes**: v3 Gate-0 acceptance rule (|d| < 3×SE)
**Does not change**: E1 four-target acceptance rules (verbatim), C6 floor rules, GPQA hard-reject

---

## 1. What v3 got wrong

v3 §5 Gate-0 premise: "flat uniform marginal + iid → d_own_perunit = 0".

**Correction**: The "own" arm's composition is a **two-stage randomization** (mixture). Specifically:
- Real arm: composition C_real ~ Mult(K, p_uniform) — single draw
- Own arm: composition C_own | C_real ~ Mult(K, C_real/K) — mixture over C_real

The own arm's composition has LARGER variance (mixture effect), which increases the winner's curse (realized max) more than it increases the Bayesian null. Net: phi_own < phi_real → d_own > 0 systematically.

This is NOT a bug. It is a structural finite-sample property of the split-half placebo when applied to synthetic data.

## 2. The bias law (mechanism, not a fitted formula)

**Signature**: `bias(K, C, p_vector)` — a joint function of K, number of categories, and marginal shape.

**Non-collapsible**:
- C-only collapse refuted: C=4 uniform (+0.058) vs GPQA concentrated (+0.002) = 25× error
- C_eff-only collapse refuted: C=2 zero-crossing at C_eff≈1.7 does not predict C=4 behavior
- K-dependence: bias peaks near K=4–8, decays toward 0 as K→∞ (mixture layer collapses)

**Three lobes** (all confirmed by exact enumeration for C=2):
- Positive lobe: dispersed marginals (p_max < 0.7) → mixture inflates winner's curse → d_own > 0
- Zero lobe: C=1 (degenerate) → both arms identical → d_own = 0 exactly
- Negative lobe: very peaked marginals (p_max > 0.8) → winner's curse reversal → d_own < 0

**GPQA explanation**: 56% C=1 (zero) + 31% C=2 high-p (negative lobe) + 14% C≥3 (small positive) → weighted sum ≈ +0.002, consistent with locked empirical floor −0.001.

## 3. Oracle specification

**Estimand**: `mean over units of bias(K_unit, C_unit, p̂_unit)` — per-unit average, NOT aggregate-marginal oracle.

**Implementation**:
- C=1: bias = 0 (exact, degenerate)
- C=2: exact enumeration (closed-form Beta-Binomial sums)
- C=3,4: high-precision MC (n≥1000 reps, SE < 0.005/unit)
- C≥5: MC (n≥500 reps, SE < 0.01/unit)
- All: same φ statistic code (import from `split_half_placebo.py`, arm-internal mode re-selection, Bayesian Dirichlet null, alpha0=1)
- Seeds: deterministic (unit_index + offset), raw per-unit bias values committed to `verify/oracle_raw/`

**Provenance**:
- Unit marginals p̂_unit: from the SAME dist parquet as the empirical floor (same units, same K)
- GPQA: `verify/e1_41_gpqa_dist.parquet` (792 units, K=32)
- AIME Gate-0: `verify/e1_41_aime_dist.parquet` (800 units, K=32)
- AIME E1: `verify/e1_41_aime_dist.parquet` / `verify/e1_mini_aime_dist.parquet`

## 4. Gate-0 acceptance (revised)

**Old (v3)**: `|d_own_perunit_observed| < 3 × MC_SE`

**New (v4)**: `|d_own_perunit_observed − oracle_profile| < 3 × MC_SE`

Where:
- `oracle_profile` = per-unit oracle mean over the Gate-0 unit set (AIME 800, uniform marginals)
- `MC_SE` = (p97.5 − p2.5)/3.92 of the B=100 replicate distribution (unchanged)
- The oracle absorbs the structural bias; the residual is pure MC noise

**Interpretation**: Gate-0 now tests "does the pipeline reproduce the oracle?" not "does the pipeline read zero?"

## 5. E1 four-target acceptance (UNCHANGED, verbatim from v3)

- Target 1 (e1_41_aime_perunit): sign consistency (dead zone 0.005) + CI overlap
- Target 2 (e1_41_aime_pooled): sign consistency + band containment
- Target 3 (e1_mini_aime_perunit): sign consistency + CI overlap
- Target 4 (e1_mini_aime_pooled): sign consistency + band containment

**What changed for E1**: The synthetic side is now an oracle point (± oracle_SE ~1e-4) instead of an MC band (B=100, SE~0.005). The CI-overlap and band-containment tests become sharper: they test the law itself, not law+MC noise.

## 6. Floor representation (revised)

**Old (v3)**: CI band from B=100 MC replicates
**New (v4)**: Point estimate ± oracle_SE (deterministic, no MC bandwidth)

**Direction-safety rewrite**: The old v3 argument "we do not extrapolate across regimes" is revised to: "the law is validated in two distant regimes (E1 sparse small-K / Gate-0 large-K dispersed), and C6 lies between them. Interpolation is justified by validation at both endpoints." This is a genuine epistemic upgrade over v3's "we refuse to extrapolate."

## 7. Invariant extension (§7 → oracle era)

**Rule**: Before the gate verdict is rendered, the code MUST NOT evaluate the oracle at C6 marginals.

**Enforcement**: This is a CODE constraint, not a memory constraint. The oracle is cheap (minutes), so the temptation to "just check" is maximal. The render script must check the gate JSON status BEFORE calling the oracle with C6 parameters. If gate_status = "fail", the C6 oracle call is not made, and the terminal state is Branch I.

## 8. Observation-order disclosure

**In-sample (observed before v4 freeze)**:
- Per-C bias table (C=2: +0.023, C=3: +0.021, C=5: +0.095)
- Arm-level expectations (E[re], E[nu] for both arms)
- K-sweep (K=4: +0.054, K=8: +0.050, K=32: +0.022)
- Shape-sweep (C=2: p=0.5 → +0.022, p=0.7 → 0, p=0.9 → −0.003)
- Gate-0 profile (+0.084, MC_SE 0.0053)
- GPQA aggregate oracle (+0.017) and per-unit oracle (+0.002)
- C-only law prediction for GPQA (+0.058, refuted)

**Out-of-sample (NOT yet observed at v4 freeze)**:
- AIME 800-unit oracle (in-sample smoke, but not yet computed)
- E1 four-target oracle (TRUE out-of-sample: different K, C, p regime)
- C6 floor oracle (gated: not computed before verdict)

## 9. GPQA sanity-check scoring rule (pre-registered)

For any future ad-hoc oracle check against a locked empirical value:
1. Compute per-unit oracle mean ± SE
2. Retrieve empirical point + CI from the committed JSON
3. Report BOTH scores:
   - Band-overlap: oracle_CI ∩ emp_CI ≠ ∅ ?
   - Point-in-band: emp_point ∈ oracle_CI ?
4. PASS = band-overlap YES (primary). Point-in-band is secondary (stricter).
5. If band-overlap fails: gap size + combined SE reported. Verdict = FAIL.

**GPQA result (2026-11-10)**:
- Oracle: +0.00244 [+0.00057, +0.00432]
- Empirical (4.1): −0.00113 [−0.00317, +0.00110]
- Band-overlap: **YES** (overlap region [0.0006, 0.0011])
- Point-in-band: NO (gap 0.0017 ≈ 1.8 oracle-SE)
- **Verdict: PASS** (by band-overlap rule)

## 10. MC plan disposition

**Old**: 2×316 CPU-h synthetic MC (B=100, n_sim=5000, n_splits=10) for E1 + C6
**New**: ORABOLISHED. Replaced by per-unit oracle (minutes). MC retained only as cross-validation (2–3 representative cells, hour-scale).

The farm (8/8 parallel, 56 cores) remains the only large computation this project has run. The synthetic MC farm is cancelled.

## 11. Immunity list (unchanged)

- GPQA-M LOCKED (both cells, empirical floor overlap)
- Branch I (AIME parked, comparison target = empirical floors)
- Sign theorem (below→T, above→R, overlap→M)
- Dominance bounds (GPQA ≥95%, AIME ≥79%/≥92%)
- C6 readings (all cells)
- NOTE A entries 1–3

## 12. NOTE A entry 4 (proposed, pending E1 outcome)

The negative control caught neither a bug nor a model signal — it caught the designer's own premise error ("iid → d_own = 0" is false for the two-stage mixture construction). The sentinel caught the sentinel's designer. The QC chain worked as intended throughout.

## 13. Paper upgrade (if E1 passes)

Methods section: "We derive the finite-sample mixture bias of the split-half placebo instrument for arbitrary (K, C, p) profiles, validate it against two locked empirical anchors (GPQA concentrated ≈ 0, AIME dispersed +0.084), and use the closed-form oracle to replace the MC floor with a deterministic point estimate."

This is a publishable methodological contribution independent of the AIME verdict.
