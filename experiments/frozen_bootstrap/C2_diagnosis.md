# C2 CI Pathology — Root Cause Diagnosis

**Date**: 2026-11-04
**Status**: RESOLVED — root cause identified, correct CI identified
**Evidence**: `experiments/frozen_bootstrap/c2_frozen_q_mini_aime_ZS.json`, `experiments/frozen_bootstrap/c2_frozen_q_mini_gpqa_ZS.json`

---

## Finding

The two-stage bootstrap CI (B=500) is **upward-biased for AIME cells** (4/4 AIME
cells show CI center 1.7–3.7σ above the point estimate). GPQA cells are unaffected.

**Root cause**: Jensen-type inflation from re-fitting q̂ (LOO answer-preference)
in each bootstrap replicate. When the donor pool is sparse (AIME: C≈14 distinct
answers, few wrong votes per option), the re-estimated q̂ has high variance.
Because φ = E[α|wrong] / α_emp is a ratio, the convexity of the MC simulation
in q̂ produces E[φ(q̂_boot)] > φ(q̂_point) (Jensen's inequality).

## Evidence

| Cell | Point φ | Re-fit B500 CI | Bias (σ) | Frozen B100 CI | Bias (σ) |
|---|---|---|---|---|---|
| mini/aime/ZS | 0.583 | [0.577, 0.655] | +1.7σ | [0.551, 0.600] | -0.4σ |
| mini/gpqa/ZS | 0.809 | [0.767, 0.842] | -0.3σ | [0.791, 0.819] | -0.4σ |

- **Frozen** bootstrap: resample test-run indices, use pre-computed (p̂, q̂).
  Properly centered for both AIME and GPQA.
- **Re-fit** bootstrap: resample cases+runs, re-estimate (p̂, q̂) each replicate.
  Biased upward for AIME (sparse donors), neutral for GPQA (C=4).

## Mechanism

1. In each bootstrap replicate, the case's wrong-vote distribution is re-sampled.
2. For AIME (C≈14), the per-option wrong-vote counts are small (1–3 votes per
   wrong option). Resampling changes q̂ substantially.
3. The MC simulation is convex in q̂ (concentrated q̂ → higher plurality →
   higher E[α|wrong]). By Jensen: E[MC(q̂_boot)] ≥ MC(E[q̂_boot]) = MC(q̂_point).
4. For GPQA (C=4), the wrong-vote distribution is more concentrated (fewer
   options to spread across), so re-sampling produces smaller q̂ perturbation.

## Correct CI (frozen bootstrap)

**Use the frozen bootstrap CI** (or equivalently: point estimate ± boot_se from
frozen distribution). The re-fit CI estimates a different estimand ("φ under
repeated re-estimation from finite donors") and is not the correct uncertainty
measure for "φ given the observed data."

### Recommended reporting

For each cell, report:
- φ point estimate (unchanged)
- 95% CI from frozen bootstrap (B≥500 recommended for final)
- MC SE (unchanged)
- Note: "Bootstrap CI computed with frozen per-case preference parameters
  (q̂, p̂) to avoid Jensen inflation from re-estimation. See supplement for
  derivation."

### What NOT to report

- The re-fit B500 CI (currently in `c2_*_B500.json` files) — INVALID for this
  estimand. The `boot_se` from the re-fit is still valid as an upper bound on
  total uncertainty (it includes the re-estimation variance), so the
  "boot_se >> mc_se" argument for CI width remains correct.

