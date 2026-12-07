# Split-half Placebo — Pre-Registered Decision Rule v2

**Date frozen**: 2026-11-09 (BEFORE any `.35` full-precision result is read)
**Status**: FROZEN (v2). Supersedes the informal smoke-level reading in
`RESULTS_SUMMARY_for_review.md` §3g (which reported both aggregations without a
designated primary).
**Purpose**: turn the `.35` landing into a **pure rule-rendering** — the AIME/GPQA
verdict is decided by the rule below, not by narrative back-fill. Both outcome
branches are pre-written (see the Revision-6 mechanism section); the rule picks one.

**Discipline (why this is frozen now)**: the rule, the aggregation, and the
band-migration clause are all fixed **before** the `.35` numbers land. This is the
arbitration-integrity requirement — a rule written after seeing the data is not a
rule, it is a fit. The smoke (`n_sim=300–400, n_splits=2, seed=0`) is a NESTED
precursor of the full run (`n_sim=20000, n_splits=30, seed=0`); the full run
refines the smoke at the SAME seed, so no new seed is introduced at the verdict.

---

## 1. Scope (in-flight vs queued)

| arm | in `.35` run? | role in verdict |
|---|---|---|
| **own-marginal placebo** (per (r,j), iid resample from the run's OWN marginal) | [done] IN-FLIGHT (R_own/N_own, all 8 cells) | **PRIMARY** |
| **pooled-case placebo** (iid resample from the case-pooled marginal) | [done] IN-FLIGHT (R_pooled/N_pooled, all 8 cells) | **robustness rider** (second concentration point) |
| **matched-K thinning** (real thinned to K=32 without replacement, pseudo iid) | [done] IN-FLIGHT (R_mk/N_mk) | cross-check (K-matching) |
| **CoT prompt** | [FAIL] NOT in scope (the `.35` run is `zero_shot`-only, 4 cells) | **follow-up queue** — a separate prompt-effect question, NOT part of the AIME/GPQA verdict |

Cells (8): C6 4-ZS `gpt-4.1|{aime,gpqa_diamond}`, `gpt-4.1-mini|{aime,gpqa_diamond}`
(+ `gpt-4.1-nano` NOT in this placebo batch); E1 4 controls `e1_{mini,41}_{gpqa,aime}`.
`gpt-4.1|aime` is included (confirmed from the live process list).

**Consequence clause (scope)**: tonight's verdict is the **own-placebo (primary)**
with **pooled-case as a robustness rider** (both in-flight). If pooled-case later
contradicts own-placebo, the AIME slot **reopens per §5** (the dual-branch template
in the mechanism section is exactly what catches it — no narrative re-fit).

---

## 2. Aggregation freeze (FREEZE 1 — the load-bearing decision)

The placebo computes `d_own` two ways (see `split_half_placebo.py`):
- `d_own_pooled` (L280): **sum-then-ratio** — `(ΣN_real/ΣR_real) − (ΣN_own/ΣR_own)`.
  Matches the main instrument's φ_SH level aggregation
  (`split_half_shared_bias.py:177` `mean(null)/mean(realized)`). **No CI in code.**
- `d_own_perunit` (L284): **ratio-then-average** — `mean_j[(N_real/R_real)_j −
  (N_own/R_own)_j]`. **Has the runner-cluster bootstrap CI** (L286, B=5000).

**FROZEN: `d_own_perunit` is PRIMARY; `d_own_pooled` (and `d_pooledcase`,
`d_matchedK`) are SENSITIVITY.**

Justification (recorded before the data, per the anti-fit discipline):
1. **Estimand-faithful.** The within-run shared-bias is a *per-run* quantity; the
   verdict is "is the *average per-run excess* non-zero?" — that is the
   ratio-then-average (per-unit) estimand. The pooled-ratio is a re-weighting that
   lets a few high-volume runs dominate and can *mask* a per-run effect.
2. **CI-ready.** The runner-cluster bootstrap (the verdict mechanism) is
   implemented for the per-unit deltas (L286). The pooled-ratio is a point
   estimate with no CI — a verdict cannot be rendered on a number with no band.
3. **Robustness.** Per-unit weights each (runner, case) run equally; pooled-ratio
   weights by realized/null volume.

**Consistency note (dangling reference, recorded so it is not a surprise)**: the
main instrument's headline φ_SH (level) uses the pooled-ratio; the placebo's *verdict*
(difference) uses the per-unit-ratio. These are different estimands (level → pooled
is the natural "overall" quantity; per-run difference → per-unit is the natural
"average excess"). They are reported together, NOT cross-validated as the same
quantity (same discipline as §3h donor-structure).

---

## 3. The corrected floor (the "band")

The placebo self-null check **failed** on the E1 no-bias control (smoke):
- E1 AIME `d_own_perunit` = **+0.039 [0.030, 0.051]** (the placebo over-reads by +0.039).
- E1 GPQA `d_own_perunit` = **−0.009 [−0.013, −0.005]** (≈0, the placebo is clean on GPQA).

So the placebo carries a **benchmark-specific systematic bias** (concentration +
open-answer-space dependent). The **corrected floor** for a benchmark B is:

> **floor(B) = the E1 no-bias control's `d_own_perunit` band for benchmark B**
> (from the `.35` E1 control run, seed=0, n_sim=20000, n_splits=30).

This is the placebo's own error, measured in the **matched-concentration
(own-marginal)** regime — the pseudo is resampled from the run's OWN marginal, so
concentration is matched point-by-point and the residual bias is the instrument's,
not the concentration's.

**Band-migration clause (FREEZE 2 load-bearing)**: the floor is **benchmark-specific**
and is taken **at the matched-concentration regime**, NOT transferred across
benchmarks. AIME's floor (E1 AIME) is used to judge C6 AIME; GPQA's floor (E1 GPQA)
to judge C6 GPQA. **No cross-benchmark floor transfer** (the smoke already shows the
E1 AIME and E1 GPQA floors disagree in sign — +0.039 vs −0.009 — so a single shared
floor would be wrong by construction).

---

## 4. Verdict rule (per benchmark B ∈ {GPQA, AIME})

Let `d(B)` = C6[B] `d_own_perunit` (primary), `CI(B)` = its runner-cluster band.
Let `floor(B)` = E1[B] `d_own_perunit` band (corrected floor, §3).

### §4 Sign theorem (why below = T, above = R)

1. `φ_SH = mean(null) / mean(realized)` (split_half_shared_bias.py:177); φ_SH < 1 ⇒ realized MORE concentrated (clustering).
2. `d_own = φ_SH(real) − φ_SH(pseudo_own)` (split_half_placebo.py:19); d_own < 0 ⇒ real data has MORE clustering than its own-marginal pseudo.
3. C6 d_own CI entirely **BELOW** E1 floor ⇒ C6 has more clustering than the no-bias control ⇒ **T** (real within-run excess).
4. C6 d_own CI entirely **ABOVE** E1 floor ⇒ C6 has less clustering (reverse/dispersion) than the control ⇒ **R**.
5. Overlap ⇒ **M** (indistinguishable from instrument bias).

*Source: code's own prereg (split_half_placebo.py:26-29: "d_own negative → tail REAL"; "d_own positive → reverse clustering") + split_half_shared_bias.py:21 ("φ_SH < 1 → realized MORE concentrated → shared bias").*

| branch | condition | rendering |
|---|---|---|
| **M — mechanical** | `CI(B)` overlaps `floor(B)` (C6's excess is indistinguishable from the placebo's own bias, on that benchmark) | "within instrument resolution; dominant channel = protocol-induced marginal divergence; a shared-bias component **cannot be excluded** below the resolution floor" |
| **T — tail (real within-run excess)** | `CI(B)` entirely **below** `floor(B)` (negative exclusion: d_own more negative than the control's own bias → genuine within-run clustering) | "genuine within-run clustering on the [open] answer space, ordered by model strength" |
| **R — reverse** | `CI(B)` entirely **above** `floor(B)` (positive exclusion: d_own more positive than the control's own bias → dispersion, not clustering) | "reverse clustering (benign dispersion); **report, do not force a verdict**" |

**Robustness rider (does not change the branch, but must be consistent)**:
`d_pooledcase` (pooled-case arm) and `d_matchedK` should point the same direction as
`d_own` (primary) within their (CI-less) error. A rider that flips the sign is
**flagged, not silently averaged in** — and triggers §5 if it is material.

---

## 5. Reopen clause (what re-opens the AIME slot)

The AIME slot (currently pre-written as the dual-branch M/T in the mechanism
section) **reopens** if, at `.35` landing, ANY of:
1. `CI(AIME)` lands on branch **T** (tail) — the branch-T text is then selected verbatim.
2. `d_pooledcase` (rider) flips sign against `d_own` (primary) by more than its
   own error — the concentration-dependence is real and the floor must be re-taken
   at the pooled-case concentration point (band-migration clause, §3).
3. The `.35` E1 AIME floor (corrected floor) is itself outside the smoke band
   `[0.030, 0.051]` — the bias calibration moved and the floor must be re-freezed
   **before** the C6 AIME verdict is rendered (never after).

None of these is a "nudge the number" move; each is a pre-specified condition with
a pre-written rendering path.

---

## 6. What this rule does NOT do

- Does NOT pick a branch before the `.35` numbers land (both M and T are
  pre-written; the rule selects one at landing).
- Does NOT transfer a floor across benchmarks (§3 band-migration clause).
- Does NOT let the pooled-ratio (sensitivity) override the per-unit-ratio (primary)
  verdict (§2 aggregation freeze).
- Does NOT bring CoT into the AIME/GPQA verdict (it is a separate prompt-effect
  question, §1 scope).

## 7. Provenance
- Instrument: `analysis/split_half_shared_bias.py` (main, pooled-ratio level) +
  `analysis/split_half_placebo.py` (placebo, d_own per-unit primary / pooled
  sensitivity) — both rule-19a lint PASS.
- Smoke (nested precursor, seed=0): `RESULTS_SUMMARY_for_review.md` §3g table.
- Full (in-flight, seed=0): `.35` `verify/placebo_full_*.json` (8 cells).
- Aggregation source: `split_half_placebo.py` L270-298 (pooled L280, per-unit L284/286).
