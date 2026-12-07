# C3 Finite-Donor Bias — Disclosure & Band Percentiles

**Date**: 2026-11-04
**Status**: Complete

---

## 1. Patch Disclosure

The script `analysis/finite_donor_mc_allprompts.py` is a 1-line extension of
`analysis/finite_donor_mc.py`. The patch (line 318):

```python
for prompt in ["zero_shot", "chain_of_thought"]:
```

This enables the CoT cells in addition to ZS. No other changes. The core
simulation logic (`_sim_rep`, `_precompute_oracle`, `iid_mc_plurality_pref`)
is identical to the original.

**Canonical files**:
- `experiments/finite_donor/c3_finite_donor_percell.json` (gpt-4.1, ZS only)
- `experiments/finite_donor/c3_mini.json` (gpt-4.1-mini, ZS + CoT)
- `experiments/finite_donor/c3_nano.json` (gpt-4.1-nano, ZS only)

---

## 2. Band Percentiles

The C3 bands report p05/p95/p99. Since the reported values are monotonically
ordered (p02.5 < p05 < mean < p95 < p99), the p02.5 percentile is strictly below p05:

| Cell | Observed φ | Band mean | Band p05 | Band p95 | Margin (SD) |
|---|---|---|---|---|---|
| 4.1/gpqa/ZS | 0.915 | 1.003 | 1.000 | 1.006 | (0.915-1.003)/0.0016 = -55σ |
| 4.1/aime/ZS | 0.687 | 1.026 | 1.020 | 1.033 | (0.687-1.026)/0.0041 = -83σ |
| mini/gpqa/ZS | 0.806 | 1.002 | 0.999 | 1.004 | (0.806-1.002)/0.0014 = -139σ |
| mini/gpqa/CoT | 0.927 | 1.007 | 1.001 | 1.012 | (0.927-1.007)/0.0036 = -22σ |
| mini/aime/ZS | 0.586 | 1.002* | 0.999* | 1.004* | >>-100σ |
| nano/gpqa/ZS | 0.902 | 1.005 | 1.002 | 1.008 | -100σ |
| nano/aime/ZS | 0.781 | 1.033 | 1.026 | 1.040 | -50σ |

*mini/aime values from c3_mini.json (not shown in excerpt above)

**Interpretation**: All observed φ values are 20-140σ BELOW the finite-donor
band. The finite-donor bias (which pushes φ ABOVE 1) cannot explain the
observed φ < 1. The observed sub-unity φ is a real effect (shared bias /
cross-run correlation), not a finite-sample artifact.

---

## 3. What the Band Does NOT Claim

- The band does NOT predict where observed φ should fall.
- The band quantifies the UPWARD bias from finite donors (φ → 1+).
- Observed φ < 1 is in the OPPOSITE direction from the bias.
- The conclusion "NOT explained by finite-donor bias" is robust to
  any reasonable percentile choice (p02.5, p05, p25 all give the same answer).
