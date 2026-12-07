# Split-half Placebo — Synthetic Floor Re-freeze (Pre-Registered v3)

**Date frozen**: 2026-11-10 (BEFORE any C6 synthetic-floor number is computed)
**Status**: FROZEN (v3). Extends `PLACEBO_prereg_v2.md` §5 (reopen clause triggered).
**Supersedes**: Nothing. v2 §4 verdict rule stands. This document adds a *certified
synthetic floor* path for the AIME cells only, activated by §5 reopen conditions 1+3
(both AIME cells branch T + E1 AIME floor cell-heterogeneous).
**Scope**: AIME 2 cells (gpt-4.1, gpt-4.1-mini). GPQA-M is **locked and immutable**
(this document does not re-render, re-certify, or modify GPQA in any way).

---

## 1. Why a synthetic floor

The v2 floor is an *empirical* bias measurement: run the placebo pipeline on E1
no-bias controls. The §5 reopen fired because the two E1 AIME controls disagree
(4.1: −0.003 [−0.011, +0.010]; mini: +0.032 [+0.024, +0.041]; CI-disjoint).
This means "which control applies to C6" is empirically unanswerable — the bias
is marginal-structure-dependent, and E1 (p≈0.04) is regime-mismatched to C6 AIME
(p≈0.3).

**Synthetic floor**: generate iid synthetic runs at C6's *own* empirical vote
marginals → run the full placebo pipeline → the reading is the instrument's
bias *at that marginal*, with zero within-run correlation by construction. No
extrapolation across regimes. Pure CPU simulation, hours, zero API cost.

---

## 2. Scope and non-scope

| in scope | out of scope |
|---|---|
| AIME 4.1 + mini: synthetic floor computation | GPQA (locked M, render hard-rejects synthetic floor) |
| AIME: E1-validation of the generator | Re-rendering GPQA under any condition |
| AIME: gate verdict → conditional re-render | Modifying v2 §4 verdict rule |
| 4 validation targets (2 cells × 2 aggregations) | Changing per-unit primary / pooled sensitivity convention |
| Gate-0 self-check (flat marginal → 0) | Any new branch, floor, or aggregation not in v2 |

**GPQA immutability guarantee**: `render_placebo_verdict.py` shall reject
`floor_source: synthetic_v3_certified` for any pair where `benchmark == "gpqa"`.
A GPQA re-render under synthetic floor is a **hard error** (exit 1, no output).

---

## 3. Aggregation and floor representation

- **Primary**: `d_own_perunit` (ratio-then-average, runner-cluster CI) — same as v2 §2.
- **Sensitivity**: `d_own_pooled` (sum-then-ratio, CI-less) — same as v2 §2.
- **Floor representation**: the synthetic floor enters the render as a **CI band**
  `[p2.5, p97.5]` of the synthetic `d_own` distribution (B synthetic runs), NOT a
  point estimate. The branch rule `hi_c6 < flo_synthetic` / `lo_c6 > fhi_synthetic`
  uses the synthetic band's percentiles, because the synthetic floor itself carries
  MC noise (same n_sim / n_splits as the farm).

---

## 4. Validation targets (4, not 2)

Before the synthetic floor is applied to C6, the generator must **reproduce the
empirical E1 floors** at E1's own marginals. Targets (all from landed
`placebo_full_*` JSON, `d_own_perunit_ci` and `d_pooledcase_pooled`):

| # | target | empirical value (full precision) |
|---|---|---|
| 1 | E1-4.1 AIME, per-unit | −0.0028 [−0.0107, +0.0097] |
| 2 | E1-4.1 AIME, pooled | (from JSON: `d_pooledcase_pooled`) |
| 3 | E1-mini AIME, per-unit | +0.0324 [+0.0241, +0.0408] |
| 4 | E1-mini AIME, pooled | (from JSON: `d_pooledcase_pooled`) |

**Acceptance rule (pre-written, per target)**:
- **Sign consistency**: synthetic point has the same sign as the empirical point
  (or |synthetic point| < 0.005, i.e. within the MC-noise dead zone where sign
  is uninformative).
- **CI overlap**: the synthetic CI band `[p2.5, p97.5]` overlaps the empirical CI
  band. (Point-matching is not required: both sides carry MC noise at
  n_sim=2e4 / n_splits=30.)
- All 4 targets must pass for **gate_pass**. Targets 1–2 passing but 3–4 failing
  (or vice versa) → **gate_partial**. All 4 failing → **gate_fail**.

---

## 5. Gate-0 self-check (built-in negative control)

**Before any E1-validation**, the generator is run on a **flat uniform marginal**
(each (r,j) has a uniform distribution over C labels). Under this marginal, the
synthetic runs are iid by construction AND have the same marginal as the null →
the placebo reading must be **0 within MC noise**.

**Acceptance**: `|d_own_perunit| < 3 × MC_SE` (where MC_SE is estimated from the
synthetic CI width / 2). If Gate-0 fails → the generator pipeline has a bug →
**abort, do not proceed to E1-validation**. This is the direct port of the
placebo self-null lesson (v2 §3: E1 AIME per-unit +0.039 was the instrument's
own bias, not a signal).

---

## 6. Three-way gate verdict (all pre-written)

### 6.1 gate_pass (all 4 targets pass)

The synthetic floor is **certified** at C6's own marginals. Render accepts
`floor_source: synthetic_v3_certified` for AIME cells only. Mechanical re-render:
- Compute C6 synthetic floor band `[p2.5, p97.5]` per AIME cell.
- Apply v2 §4 branch rule: `hi_c6 < flo_syn` → T; `lo_c6 > fhi_syn` → R; overlap → M.
- Re-render AIME section with the new branch + full precision numbers.
- **Both AIME cells may land on different branches** (benchmark-internal split).
  Pre-written renderings:
  - AIME-4.1 T + AIME-mini M → "model-ordered clustering: the stronger model
    (gpt-4.1) shows genuine within-run excess (~3.5pp, floor-robust, cross-aggregation
    consistent); the weaker model (mini) is mechanical. Benchmark-internal split
    by model strength."
  - AIME-4.1 T + AIME-mini T → "genuine within-run clustering on the open answer
    space in both models, ordered by model strength (4.1 > mini in magnitude)."
  - AIME-4.1 M + AIME-mini M → "within-run residual unresolvable at instrument
    resolution for both AIME models (synthetic-certified floor); dominant channel
    remains protocol-induced marginal divergence."
  - Any R → v2 §4 R text (reverse, report, do not force).

### 6.2 gate_partial (per-unit targets pass, pooled fail, or vice versa)

- **Certify the passing aggregation's floor only** (e.g., per-unit floor is
  certified; pooled is disclosed as unresolved).
- Render uses the certified floor for the branch decision.
- The failing aggregation is **disclosed** in the AIME section: "the pooled-case
  sensitivity does not reproduce the empirical floor (synthetic +0.0XX vs empirical
  +0.032); the per-unit (primary) floor is certified and used for the verdict."
- If only pooled passes (per-unit fails) → **do not certify** (per-unit is primary
  by v2 §2); fall through to gate_fail handling.

### 6.3 gate_fail (all 4 targets fail, or Gate-0 fails)

- **Park maintained.** Branch I (already rendered, already published) is the
  terminal state for this revision cycle.
- **Pre-written explanation** (goes into methods note if cited):
  > The synthetic-floor generator failed to reproduce the empirical E1 AIME floors
  > at E1's own marginals. This means the E1 AIME floor is **not purely instrument
  > bias** — the E1-mini AIME control (d_own = +0.032) may carry genuine within-run
  > clustering of its own (a model-specific signal in the "no-bias" control). This
  > is an **independent finding** (recorded as a NOTE), not a generator failure.
  > Discrimination criterion (pre-written): if the synthetic reading reproduces the
  > per-unit/pooled *crack pattern* (i.e., the relative gap between the two
  > aggregations matches the empirical crack) but not the absolute level, the bias
  > mechanism is partially correct (marginal-dependent) but the E1 control has an
  > additional signal component. If neither the level nor the crack is reproduced,
  > the bias mechanism identification is incorrect, or E1 has genuine within-run
  > structure.
- **GPQA-M is unaffected** by gate_fail: both GPQA floors are ≈0 (|bias| < 1pp),
  and the aggregation crack is small (mini pooledcase +0.5pp = noise). Whether the
  floor is instrument bias or E1 signal, M holds (CI overlap with a near-zero floor).

---

## 7. Process order (hardcoded, not memory-dependent)

The following sequence is **mandatory and enforced by the render script itself**
(not by convention, not by a human remembering to check):

```
1. prereg v3 timestamp (this file, git-committed)
2. Gate-0: flat-marginal self-check → PASS/ABORT
3. E1-validation: synthetic at E1 marginals → 4 targets → PASS/PARTIAL/FAIL
4. Gate verdict JSON written to verify/synthetic_floor_gate.json
   (contains: gate_status, 4 target results, timestamp, v3_hash)
5. ONLY IF gate_status ∈ {pass, partial}:
   a. Compute C6 synthetic floor (at C6 marginals)
   b. Write to verify/synthetic_floor_c6.json
   c. render_placebo_verdict.py accepts floor_source: synthetic_v3_certified
      for AIME cells ONLY (GPQA: hard error, exit 1)
   d. Mechanical re-render → verify/placebo_verdict_v3.json
6. If gate_status == fail:
   a. render_placebo_verdict.py REFUSES synthetic floor (exit 1)
   b. Branch I (v2 render) remains the terminal AIME state
   c. Gate-fail explanation (§6.3) available for methods note
```

**Critical invariant**: the C6 synthetic floor value (step 5a) is computed and
stored in a JSON file. It is **not printed to stdout, not logged, not viewed**
before the gate verdict (step 4) is written. The render script reads it only
after checking `gate_status`. This is the permanent fix for process flag #4
(gate not propagating with the pending list): the gate is in the render script's
code path, not in anyone's memory.

---

## 8. Script design constraints (for the implementer)

| constraint | rationale |
|---|---|
| Marginal source: C6 per (r,j) empirical vote marginal, matching eligible wrong row set (same row IDs) | No regeneration of row eligibility; same population as the farm |
| K-anomaly audit BEFORE generation (Gate 1 lesson: K=1 runs) | AIME cells: check for K=1 or K=0 anomalous runs first |
| Generator: per (r,j) iid multinomial(K votes) from the empirical marginal | Zero within-run correlation by construction; C6 concentration regime |
| Parameters: n_sim=20000, n_splits=30, B=200 synthetic runs (for CI), fresh seeds | Same spec as full-precision farm; B synthetic runs give the floor CI band |
| Raw synthetic votes SAVED to disk (not just summary) | armC lesson: don't only store the sentinel/summary; enable post-hoc re-analysis |
| Seed fixed, recorded in artifact | Reproducibility |
| rule-19a lint PASS before running | Sampling convention gate |
| Artifacts: `verify/synthetic_floor_gate.json`, `verify/synthetic_floor_c6.json`, `verify/synthetic_floor_raw_*.jsonl` | Provenance chain |
| v3 hash recorded in final verdict JSON | Audit trail |
| GPQA hard-reject in render | Lock immutability |

---

## 9. What this document does NOT do

- Does NOT modify GPQA-M (locked, immutable).
- Does NOT change v2 §4 verdict rule (below=T, above=R, overlap=M).
- Does NOT change v2 §2 aggregation freeze (per-unit primary / pooled sensitivity).
- Does NOT allow the C6 synthetic floor to be viewed before gate verdict.
- Does NOT let a gate_fail outcome be "narrative-overridden" to produce a T or M
  verdict (Branch I is terminal in that case).
- Does NOT introduce a new branch, floor, or aggregation convention.

---

## 10. Provenance

- v2 rule: `verify/PLACEBO_prereg_v2.md` (FROZEN 2026-11-09).
- Farm output (8/8): `verify/placebo_full_*.json` (landed 2026-11-10 07:36).
- Verdict (v2 render): `verify/placebo_verdict.json` (GPQA-M, AIME §5 BLOCKING).
- Sign theorem: v2 §4 (below=T, above=R; code source: split_half_placebo.py:26-29).
- This document: `verify/PLACEBO_prereg_v3_synthetic_floor.md` (FROZEN 2026-11-10).

---

## Erratum A (2026-11-10, pre-run clarification, author-approved)

*Format: preserve original text + date + attribution. These are specification
clarifications and constant corrections, NOT rule changes. The original frozen
text above remains the canonical reference; this erratum resolves three
implementability gaps that would otherwise force ad-hoc decisions at step 4.*

### Erratum A.1 — Pooled target acceptance (resolves §4 Catch 1)

**Original §4** requires "CI overlap" for all 4 targets. **Problem**: §3 states
pooled is CI-less (point estimate only), so targets 2 and 4 have no empirical CI
band to overlap against. The acceptance criterion for pooled targets is **undefined**
in the original text.

**Erratum (pre-written, binding)**:
- Pooled target acceptance = **sign consistency** (including the |value| < 0.005
  dead zone, same as per-unit) **AND** the **empirical pooled point lies within the
  synthetic [p2.5, p97.5] band** (band-containment).
- Rationale: when one side has uncertainty (synthetic band) and the other does not
  (empirical point), band-containment is the natural analogue of band-overlap.
  Mechanical, no judgment call at decision time.
- This does NOT change the per-unit acceptance rule (targets 1 and 3 remain
  "sign consistency + CI overlap" as originally written).

### Erratum A.2 — B semantics + cost reconciliation (resolves §8 Catch 2)

**Original §8** states "B=200 synthetic runs (for CI)" and "same spec as farm."
**Problem 1**: "B" is not defined — 200 independent synthetic datasets (each
run through the full split-half + placebo pipeline)? Or 200 bootstrap replicates
within one dataset? The implementer cannot proceed unambiguously.

**Problem 2**: Cost. Farm measured: ~8h wall × 56 procs for 8 cells at
n_sim=20000, n_splits=30. Per-cell ≈ 56 CPU-hours (at ~38% effective
efficiency, ≈ 19 effective CPU-hours). If B=200 means 200 independent full-pipeline
runs × 2 AIME cells = 400 cell-equivalents × ~19 CPU-h ≈ **7,600 CPU-hours**
(≈ 320 GPU-hours on 56 procs ≈ 5.7 days wall at 38% efficiency). This is
**days, not hours**.

**Erratum (binding)**:
- **B semantics**: B = number of **independent synthetic datasets**, each generated
  fresh (new seed) at the target marginal, each run through the **full** split-half
  + placebo pipeline (n_sim inner simulations + n_splits splits). The floor CI band
  [p2.5, p97.5] is taken across the B independent pipeline outputs.
- **Cost reconciliation + spec selection**: to fit within a **≤ 8h wall-clock
  budget** (matching the farm's own duration), the per-replicate internal spec is
  reduced while B is preserved:
  - B = **100** (halved from 200; still gives a stable p2.5/p97.5 band)
  - n_sim = **5000** (reduced from 20000; the inner MC noise is subsumed into the
    B=100 outer band)
  - n_splits = **10** (reduced from 30; same rationale)
  - Estimated cost: 100 × 2 cells × (5000/20000) × (10/30) × 19 CPU-h ≈
    100 × 2 × 0.25 × 0.33 × 19 ≈ **316 CPU-hours** ≈ **~5.7h wall** on 56 procs.
  - **Direction-safety argument**: reducing n_sim/n_splits increases MC noise,
    which **widens** the floor CI band. A wider band makes the branch rule
    (hi_c6 < flo / lo_c6 > fhi) **harder to satisfy** → biases toward M (park).
    The only dangerous direction is a **narrow** band creating a **false T**,
    which reducing spec **cannot cause** (it only widens). Therefore the
    reduction is conservative: it can only cost us a T (→ M/park), never gain
    a spurious T.
- **Original "same spec as farm" is superseded** by the reduced spec above.
  The reduction is disclosed in the artifact provenance.

### Erratum A.3 — Gate-0 constant correction (resolves §5 Catch 3)

**Original §5**: "Acceptance: `|d_own_perunit| < 3 × MC_SE` (where MC_SE is
estimated from the synthetic CI width / 2)."

**Problem**: CI width = p97.5 − p2.5 ≈ 3.92 × SE (for a symmetric distribution).
Therefore "CI width / 2" = 1.96 × SE, NOT SE. The threshold "3 × (CI width / 2)"
= 3 × 1.96 × SE = **5.88 × SE**, which is ~2× looser than the intended 3 × SE.

**Erratum (binding)**:
- MC_SE = (p97.5 − p2.5) / **3.92**
- Acceptance: `|d_own_perunit| < 3 × MC_SE` = 3 × (p97.5 − p2.5) / 3.92
- Rationale: Gate-0 is a plumbing check (a true bug would produce values orders
  of magnitude off); the constant precision is for document hygiene, not for
  discriminating power. But frozen-document constants must be correct.

### Erratum A.4 — Small items (non-blocking, for implementer reference)

1. **§6.3 conditional wording**: the gate_fail explanation is written for the
   all-4-fail case. For gate_partial (per-unit pass, pooled fail), the methods
   note wording should be conditional on the actual target pattern. The gate JSON
   stores all 4 target results; the methods note is written post-hoc to match.
   Add to §6.2: "The methods note text is selected from the gate JSON's actual
   pass/fail pattern, not hardcoded to the all-fail narrative."

2. **§6.1 "excess" is floor-conditional**: the pre-written text says "~3.5pp
   excess." This is `|d_own| − floor_center`, which depends on the certified
   floor value. Correct wording: "excess relative to the certified floor band"
   (do not hardcode a specific pp value in the pre-written text; fill at render).

3. **K-anomaly audit is bilateral**: check BOTH the C6 marginal source AND the
   E1 validation marginal for K=1 or K=0 anomalous runs (E1 itself had a K=1
   anomaly in Gate 1; do not only audit the C6 side).

4. **Rider disclosure preserved in re-render**: when gate_pass triggers a
   re-render, the rider disclosure paragraph from Branch I (4.1: three-aggregation
   consistent; mini: pooled flip) is **retained verbatim** in the upgraded text.
   The upgraded AIME section must disclose **at least as much** as Branch I.

5. **Generator marginal source is a parameter**: the synthetic generator takes
   the marginal as input (E1 marginal for validation, C6 marginal for the floor).
   Same code path, different inputs. This is what gives E1-validation its
   "same instrument" semantics: the generator is identical, only the marginal
   changes.
