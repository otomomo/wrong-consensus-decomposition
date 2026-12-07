# E1 Prediction Freeze — All 4 Cells

**Timestamp**: 2026-11-08 20:08:40
**Status**: FROZEN (pre-data; this timestamp is the arbitration point)
**Source**: verify/E1_preregistration_v2.2.md (FROZEN decision rule)
**Constraint**: bands computed BEFORE results exist = pre-registered; AFTER = post-hoc

**COMPUTATION NOTE (2026-11-08 22:50)**: φ = plurality agreement (α = n_majority/K)
per (question, run) with K=32 votes. This matches C6's `phi_mean`.
Earlier draft used consensus accuracy (plurality-is-correct rate) — WRONG quantity.

## Frozen Bands + Results

| Cell | Pred φ | Tol | Band | φ_E1 | p_E1 | Margin | Verdict |
|------|--------|-----|------|------|------|--------|---------|
| mini/GPQA | 0.8132 | 0.0204 | [0.7928, 0.8336] | **0.8695** | 0.4411 | +0.0563 | OUT (above) |
| mini/AIME | 0.6155 | 0.0307 | [0.5848, 0.6462] | **0.4821** | 0.0370 | −0.1334 | OUT (below) |
| 4.1/GPQA | 0.9425 | 0.0330 | [0.9095, 0.9755] | **0.8971** | 0.4462 | −0.0454 | OUT (below, near) |
| 4.1/AIME | 0.7892 | 0.0549 | [0.7343, 0.8441] | **0.4969** | 0.0500 | −0.2923 | OUT (below) |

## C6 Reference (source of predictions)

| Cell | C6 φ (K=32) | C6 p | C6 φ/p |
|------|-------------|------|--------|
| mini/GPQA ZS | 0.8127 | 0.5119 | 1.59× |
| mini/AIME ZS | 0.6165 | 0.3039 | 2.03× |
| 4.1/GPQA ZS | 0.9429 | 0.4824 | 1.95× |
| 4.1/AIME ZS | 0.7885 | 0.1542 | 5.11× |

## E1 φ/p Ratios

| Cell | E1 φ/p | vs C6 |
|------|--------|-------|
| mini/GPQA | 1.97× | ≈ C6 (1.59×) |
| mini/AIME | 13.0× | >> C6 (2.03×) |
| 4.1/GPQA | 2.01× | ≈ C6 (1.95×) |
| 4.1/AIME | 9.94× | > C6 (5.11×) |

## Pattern

**GPQA**: E1 φ close to C6 prediction (Cell 1 above, Cell 3 slightly below).
φ/p ratios similar. Bridge works for GPQA.

**AIME**: E1 φ well below C6 prediction. Driven by p cliff (E1 p=0.04 vs C6 p=0.15-0.30).
φ/p ratios much higher in E1 (votes more concentrated than i.i.d. would predict).
Model consistently converges on same wrong answer.

## Verdict Rule (unchanged from v2.2)

margin_i = |φ_E1 − pred_i|
- margin_i ≤ tol_i → K-EXPLAINED
- margin_i > tol_i → PROTOCOL-EFFECT

Aggregate:
- 4/4 K-EXPLAINED → "K explains the gap"
- 1–3 PROTOCOL-EFFECT → "partial"
- 4/4 PROTOCOL-EFFECT → "material protocol effect"

Falsified if ≥3/4 cells outside band.

## Result: 4/4 OUT → "material protocol effect" (per prereg rule)

BUT the mechanism is NOT uniform:
- GPQA: near-miss (margins 0.05-0.06, within 1 SE of prediction)
- AIME: large gap (margins 0.13-0.29), driven by p cliff not plurality failure

## Data Integrity Notes

- Cell 1 (mini/GPQA): 792/792 complete. served_model: gpt-4.1-mini-2025-04-14.
- Cell 2 (mini/AIME): 800/800 complete. served_model: gpt-4.1-mini-2025-04-14.
- Cell 3 (4.1/GPQA): 792/792 complete (10 records re-sampled 2026-11-08 22:45).
- Cell 4 (4.1/AIME): 800/800 complete. idx 51-53 EXCLUDED (cross-cell staging contamination, 187 GPQA-format votes).
- 0 unparseable votes across all cells. 0 API failures.
- GPQA question sets: 198/198 identical between C6 and E1.
- AIME gt values: 100% overlap with source CSV. Manual math verification passed.
- Tier3 cross-check: qwen3.5:122b p=0.22, gemma4:26b p=0.034 on same AIME gt.

## Attribution

See `experiments/attribution/E1_attribution_NOTE.md` for ranked candidates.
Top candidate: **AIME p-cliff** (model capability, not protocol).
GPQA cells near band → plurality mechanics transfer; AIME cells fail on p, not φ/p.

---

## [WARN] ERRATUM (2026-11-09): Estimand Mismatch

**Line 8-9 is wrong**: "φ = plurality agreement (α = n_majority/K) ... This matches C6's `phi_mean`."

**Correction**: C6's `phi_mean` = `k_rival_raw / k_emp_raw` (κ-ratio), NOT `k_emp_raw` (plurality share). E1's "φ" = `k_emp_raw` (mean n_majority/K). These are **different estimands**.

**Impact**: The 4/4 OUT verdict compares κ_emp_raw (E1) to κ-ratio bands (C6). **Invalid comparison.**

**Valid comparison (share vs share, K=32)**:

| Cell | E1 κ_emp | C6 κ_emp_raw | Δ | Direction |
|---|---|---|---|---|
| mini/GPQA | 0.8695 | 0.7726 | +0.097 | E1 > C6 |
| mini/AIME | 0.4821 | 0.4073 | +0.075 | E1 > C6 |
| 4.1/GPQA | 0.8971 | 0.8677 | +0.029 | E1 > C6 |
| 4.1/AIME | 0.4969 | 0.4318 | +0.065 | E1 > C6 |

**4/4: E1 plurality share > C6** → protocol effect on concentration **confirmed at κ_emp level**.

**κ-ratio verdict**: PENDING (E1 κ_rival not computed; requires MC null pipeline).

**Corrected verdict**: "Protocol effect confirmed at plurality-share level (4/4 E1 > C6). κ-ratio level pending (MC null required)."

---

## [done] RESOLUTION (2026-11-09, Revision 6): κ-ratio 层已跑完

上方 line 105 的 "κ-ratio PENDING" 已被本次 **3a E1 κ_rival** 解决（MC null 管线已于 2026-11-09 在 .35/.21 跑完，n_sim=1e5）。

**结果 = MECHANICAL-DOMINANT（rule-20 情形 A）**：4/4 cell `RATIO = κ_rival_case / κ_empirical ∈ [1.008, 1.185]`，`shared_residual` 全 <0。i.i.d.-MC（per-run 偏好、**零**共享偏差）**复现甚至超过**经验 κ → 共识/一致是**机械 i.i.d. 采样效应，非共享偏差**。

- 来源：`experiments/attribution/e1_kappa_rival.json` + `verify/step3_battery_results.json`（`3a_kappa_rival`）。
- 本冻结文件的 "Result: 4/4 OUT"（line 61）与 erratum（line 86-92）保留为**预注册时点记录**；κ-ratio 层的最终判词以上方 RESOLUTION + `step3_battery_results.json` 为准。
