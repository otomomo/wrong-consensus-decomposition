# E1 Attribution NOTE (TERMINAL)

**Timestamp**: 2026-11-08 23:55
**Status**: ALL BATTERY + CORRECTIONS COMPLETE — case closed

## 0. Metric Incident Post-Mortem

Third bookkeeping-level error (cell mapping, staging collision, metric mismatch). Root cause: cross-pipeline comparison without formula-level shared definitions. The canonical scorer was on the checklist from round 2, skipped 6 rounds. Anomaly signal ("φ=p impossible") flagged two rounds prior — anomaly real, explanation bookkeeping.

### Institutional fixes (ranked by prevention power)

**P0 — would have caught this error:**
1. **Validator computes BOTH quantities** (φ = n_majority/K AND consensus_acc = 1[mode==gt]) per cell, asserts which matches the prereg target. 0.4407 ≠ 0.8132 but 0.8695 ≈ 0.8132 → auto-flag.

**P1 — would have narrowed the search:**
2. **Prereg pins metrics by formula** (φ ≡ n_majority/K, verbatim), not by name. Documentation, not verification — necessary but insufficient alone.
3. **Cross-dataset comparison prereg**: any C6↔E1 comparison must pin BOTH question sets, overlap n, and matching method. qhash protects "same file", not "same subset". The AIME confound came from this gap.

**P2 — hygiene:**
4. **NOTE records correction chain**: metric mismatch → corrected 4/4 OUT (robust) → margin/direction corrected.
5. **Auto anomaly detection**: validator flags φ/p ratio outside benchmark's C6 empirical range (GPQA 1.5-2.5×, AIME 2-50×) without waiting for human judgment.

## 1. Corrected Results

**Metric definition (formula-level)**: φ ≡ n_majority / K, computed per (question, run) with K=32 votes. NOT consensus accuracy (1[mode==gt]).

| Cell | Pred φ (frozen) | C6 φ (measured) | E1 φ | Margin | E1 p | C6 p | n | Excluded |
|---|---|---|---|---|---|---|---|---|
| mini/GPQA | 0.8132 | 0.8127 | **0.8695** | +0.057 ↑ | 0.4411 | 0.5119 | 792 | — |
| mini/AIME | 0.6155 | 0.6165 | **0.4821** | −0.134 ↓ | 0.0370 | 0.3039 | 800 | — |
| 4.1/GPQA | 0.9425 | 0.9429 | **0.8971** | −0.046 ↓ | 0.4462 | 0.4824 | 792 | — |
| 4.1/AIME | 0.7892 | 0.7885 | **0.4969** | −0.292 ↓ | 0.0500 | 0.1542 | 788 | idx 51–53 |

Note: "Pred φ (frozen)" is the preregistered band center. "C6 φ (measured)" is the C6 decomposition's phi_mean. They differ by ≤0.001 (rounding). All comparisons use the frozen value.

Preregistered verdict: **4/4 OUT → "material protocol effect"** (robust to metric correction).

σ note: margins expressed in absolute φ units. SE per cell ≈ 0.055 (clustered per-question bootstrap, n≈198 questions). Cell 1 margin 0.057 ≈ 1.0 SE. Cell 3 margin 0.046 ≈ 0.8 SE.

## 2. Attribution (FINAL, multiplicative decomposition)

### Factor 1: Protocol-side (presentation/prompt) — ~3.5×

**Evidence**: Matched 53 questions, same model (mini), same questions: C6 p=0.32 vs E1 p=0.09. Difficulty fully eliminated. Only degree of freedom is presentation protocol.

**Prime suspect**: C6 prompt (unknown, not in parquet). Tier3 and E1 use identical prompt ("Answer with ONLY the final numeric value. Do not explain.") — this is a control, not the differentiator. C6's prompt is the untested variable.

**Backup**: Model snapshot (C6 unknown, E1 = 2025-04-14).

**Mechanism**: At low p (AIME), protocol determines WHERE concentration lands. C6 gain = +0.045 (concentration偏correct). E1 gain = −0.003 (concentration不偏). Protocol shifts the attractor.

### Factor 2: Difficulty-side (question-set era) — ~2.3×

**Evidence**: Tier3 qwen, same protocol, same model: matched (C6∩E1) p=0.38 vs unmatched (E1-only) p=0.16. Clean difficulty measurement.

**Mechanism**: Post-2000 AIME questions are harder. C6 has zero post-2000 questions; E1 has 60%.

### Product: 3.5× × 2.3× ≈ 8× ≈ observed 7.5× (0.30/0.04)

**"Model capability" is a constant** — it sets the level, not the gap. Same mini on same questions gets 0.32 vs 0.09; the only degree of freedom is presentation.

### GPQA: within noise

Same question set (198/198), p within 0.07, φ within ±1.0 SE. Multiple-choice (no computation) is immune to the prompt effect that hits AIME.

### Three-layer transfer verdict

1. **Attractor phenomenon + φ/p burst**: qualitative transfer (both sides show p-dependent concentration)
2. **GPQA full set + AIME matched**: quantitative transfer (matched gap 0.01-0.06, < 1 SE)
3. **Low-p platform residual**: E1 AIME φ≈0.49 vs C6 AIME φ≈0.34 at comparable p — ~0.13-0.15 excess, protocol vs question-group UNRESOLVED ($3 arbitration optional)

### Jewel

**Agreement φ transfers across protocols; consensus accuracy may not (C6 gain +0.045 vs E1 gain −0.003). The bridge's validity is metric-relative: it holds for φ (agreement), weakens for consensus accuracy. The preregistration's choice of φ over consensus accuracy is the sole reason GPQA cells land in-band.**

## 3. Matched-Set Gap Definitions (formula-level)

Two comparisons, both on the 53 matched AIME questions:

**Gap A (bridge prediction vs E1 actual)**:
gap_A = |φ_C6_predicted_at_K32 − φ_E1_measured_at_K32|
= |0.6165 − 0.5057| = 0.111 (mini); |0.7885 − 0.5532| = 0.235 (4.1)
This is the preregistered bridge test. Gap > tol → OUT.

**Gap B (C6 empirical K=50 vs E1 K=32)**:
gap_B = |φ_C6_empirical_at_K50 − φ_E1_measured_at_K32|
= |0.5670 − 0.5057| = 0.061 (mini); |0.5670 − 0.5532| = 0.014 (4.1)
This is a K-mismatched cross-check. Small gap → mechanism transfers despite K difference.

Gap A > Gap B because Gap A compares at the same K but different p (C6 p=0.32 vs E1 p=0.09), while Gap B compares at different K but the p difference is partially absorbed by the K difference.

**Promoted finding**: On 53 text-matched AIME questions, the bridge prediction (C6 K=32) and E1 actual differ by 0.11-0.24. This is the p-cliff (3.5×) expressed in φ units. On the same questions with K-matched comparison, the gap shrinks to 0.01-0.06. **The mechanism transfers; the input (p) does not.**

## 4. C6 Consensus Accuracy (measured 2026-11-08 23:50)

| Cell | C6 p | C6 consensus | C6 gain | E1 gain |
|---|---|---|---|---|
| mini/GPQA | 0.474 | 0.485 | **+0.011** | −0.001 |
| mini/AIME | 0.202 | 0.247 | **+0.045** | −0.003 |
| 4.1/GPQA | 0.477 | 0.484 | **+0.006** | +0.021 |
| 4.1/AIME | 0.199 | 0.246 | **+0.047** | +0.006 |

C6 gain > 0 (concentration偏correct), E1 gain ≈ 0 (concentration不偏). Direction consistent, magnitude modest (+0.04 vs ~0). The "protocol determines concentration target" thesis is **supported but the effect is small** — not the +0.1-0.2 prior, but +0.04.

## 5. Battery Results (summary)

| # | Test | Result | Verdict |
|---|---|---|---|
| 1 | φ–p curve | C6 low-p: φ=0.34 (n=135). E1 AIME: φ=0.49. Platform excess ~0.13-0.15, unresolved | Qualitative transfer + platform residual |
| 2 | Matched bridge (n=53) | Gap A: 0.11-0.24. Gap B: 0.01-0.06 | Mechanism transfers, p doesn't |
| 3 | Plurality-gain | C6: +0.006 to +0.047. E1: −0.003 to +0.021 | C6偏correct, E1不偏 |
| 4 | Tier3 difficulty | Matched p=0.38, unmatched p=0.16 (2.3×) | Difficulty confound quantified |
| 5 | C6 concentration | p<0.1: φ=0.34. p>0.5: φ≈p | p-dependent attractor |

## 6. Ruled Out
- GPQA question-set mismatch: 198/198 identical
- AIME question-set: **CONFIRMED DIFFERENT** (C6 196, E1 200, 53 matched by year+gt)
- Condition-label error: verified
- Parse bug: votes domain-validated (all AIME votes are 0-999 integers; GPQA votes are option texts)
- Row-shift: 1.0% < chance
- Model alias drift: served_model single value per cell
- Metric mismatch: **CONFIRMED AND CORRECTED** (earlier φ was consensus accuracy)
- Prompt difference (E1 side): tier3 and E1 use identical AIME prompt

## 7. Open Items
1. **C6 prompt**: prime suspect for the 3.5× same-question p gap. Not in parquet. Need C6 repo access.
2. **C6 model snapshot**: unverifiable from current data.
3. **Low-p platform residual** (~0.13): protocol vs question-group. $3 arbitration: re-run E1 protocol on C6's 196 pre-2000 questions.

## 8. Data Integrity Log
- Cell 1: 792 records, 198 questions, served_model gpt-4.1-mini-2025-04-14
- Cell 2: 800 records, 200 questions, served_model gpt-4.1-mini-2025-04-14
- Cell 3: 792 records (10 re-sampled 22:45), 198 questions, served_model gpt-4.1-2025-04-14
- Cell 4: 800 records, 197 questions (idx 51-53 excluded, 187 contaminated votes), served_model gpt-4.1-2025-04-14
- Votes domain-validated across all cells
- AIME gt: 100% CSV overlap, manual math verified (idx=2: gt=26 confirmed)
- C6↔E1 AIME: 53 matched (year+gt), C6 case_ids NOT sequential with CSV

## 9. Correction Chain (for audit)

1. Initial report: φ = consensus accuracy (0.44, 0.03, 0.47, 0.49) → 4/4 OUT, margins 0.37-0.59
2. Metric correction: φ = n_majority/K (0.87, 0.48, 0.90, 0.50) → 4/4 OUT, margins 0.05-0.29
3. Attribution correction: "protocol collapse" → "protocol 3.5× × difficulty 2.3× ≈ 7.5× observed"
4. C6 gain measured: +0.04 (not N/A) → "protocol determines target" supported, effect modest
5. Platform residual: ~0.13 unexplained at low p → $3 arbitration optional

**Verdict robust throughout: 4/4 OUT at every correction step.**

---

## Round 3 — C6 repo forensics (2026-11-09)

**Trigger**: #3 repo audit (`github.com/dingkaihua/self_consistency_as_predictor_of_accuracy`) — decisive negative + new structural facts.

### Facts (locked, each with source)

**F1 — C6 prompt: confirmed limitation (by-design)**
Repo contains only `data/` (3 parquet/csv files). No code, no prompt text, no extraction script. Ding README: "No API calls were re-run — every metric derives from the submitted run-level outputs." The `prompt` column holds labels only (`zero_shot` | `chain_of_thought`), not text. → Open item #7.1 **CLOSED (negative)**. "C6 prompt unknown" upgraded from "not yet found" to "confirmed by-design limitation."

**F2 — Temperature: C6 T=1.0 vs E1/Tier-3 T=0.7**
Source: Ding README "Models: gpt-4.1-nano, gpt-4.1-mini, gpt-4.1 (temperature 1.0, K=50)." E1: `extract_gpt41_api.py:15` "temperature 0.7." Tier-3: `extract_tier3.py:181` `"temperature": temperature` (default 0.7 per §0). → **New protocol axis not in prior attribution.**

**F3 — Runner structure: 53 independent runners, row unit = question × runner**
Source: Ding README "265,000 samples · 53 anonymized runners · 394 unique cases · 5,300 case-result rows." Parquet: 53 unique `student_id`, each with exactly 100 rows (50 GPQA + 50 AIME). 196 unique AIME cases, 198 unique GPQA cases. Each runner sees 25 AIME cases (subset of 196); runner-to-runner overlap: mean 3.5/25. → **C6 is not a single protocol; it is a mixture of 53 independent protocols.**

**F4 — C6 AIME year distribution: NOT all pre-2000 (corrects prior attribution)**
Source: `case_results_deid.parquet`, 196 unique AIME case_ids, `year` column.
- 1980s: 35, 1990s: 50, 2000s: 47, 2010s: 40, 2020s: 24
- Pre-2000: 85 (43.4%), Post-2000: 111 (56.6%)
- E1 AIME: 200 questions, stratified 40/decade → ~60% post-2000
→ **Prior attribution "C6 all pre-2000, E1 60% post-2000" is incorrect.** Both sides have similar era distributions. The "2.3× difficulty-side factor" premise is invalid.

**F5 — Prompt label granularity**
`prompt` column: `zero_shot` (4450 rows, 84%) | `chain_of_thought` (850 rows, 16%). CoT label is exclusively gpt-4.1-mini. gpt-4.1 and gpt-4.1-nano are all `zero_shot`. → **Coarse prompt-style comparison is possible within C6 data (P3 #2).**

### Interpretations (STAGED — pending P3 battery, Round 4 will adjudicate)

**I1 — T=1.0 is a headwind, not a suspect**
Direction: higher temperature on hard tasks typically reduces per-vote accuracy. Yet C6 matched-question p (0.32) > E1 p (0.09). C6 is running against the wind on T. → The 3.5× p-cliff driver must be strong enough to overcome the T penalty: prompt style (allowing reasoning), permissive parsing, or snapshot difference. T more likely contributes to dispersion (φ/p structure) than to p level. **Suspect pool narrows; T is not the primary driver.**

**I2 — Pooling dilution: candidate explanation for low-p platform residual ~0.13**
C6's φ is pooled across 53 heterogeneous runners with different error attractors. Mixing dilutes the plurality share. C6 low-p platform φ≈0.34 vs E1 0.48–0.50: the ~0.13 residual may be a pooling artifact, not a protocol effect. If confirmed: φ(p) transfer story is cleaner (homogeneity-aligned curves coincide), and the last unexplained residual closes. **$0 testable (P3 #4: runner-thinning curve).**

**I3 — C6 redefined: 53-protocol mixture**
The bridge's prediction target was never a single protocol — it was a mixture distribution over 53 independent runner protocols. This is a more general claim for the eval literature: benchmark numbers from heterogeneous sources are mixture statistics, not protocol statistics.

**I4 — "2.3× difficulty factor" retracted (premise invalid per F4)**
The multiplicative decomposition "3.5× protocol × 2.3× difficulty ≈ 7.5× observed" is **invalid**: F4 shows C6 and E1 have similar AIME era distributions (both ~55-60% post-2000). The p-cliff on matched questions (C6 0.32 vs E1 0.09) is a **protocol effect** (T + prompt + parsing), not a difficulty effect. The tier3 "matched p=0.38 vs unmatched p=0.16" is a within-E1 observation about the 53 matched subset vs the other 147 E1 questions — it does not measure the C6-vs-E1 difficulty gap. **Corrected attribution: p-cliff is protocol-driven; difficulty is controlled (similar era distributions).**

### Unchanged items
- Verdict: **4/4 OUT → "material protocol effect"** (robust across all 3 revisions)
- GPQA: near-band (margins 0.05-0.06, within 1 SE)
- Matched gap: 0.01-0.06 (K-matched cross-check)
- C6 consensus gain: +0.04 (measured, modest)
- Jewel: metric-relativity (φ transfers, consensus accuracy may not)

### P3 battery — RESULTS (2026-11-09, $0, all 6 items complete)

**#1 Schema** [done]
53 runners × 100 rows = 5300. 196 AIME + 198 GPQA = 394 unique. Each runner: 25 AIME + 25 GPQA. K=50 uniform. Conditions: a (zero_shot) + b (CoT, gpt-4.1-mini only).

**#2 Prompt-type** [done]
| Cell | n | p | φ | φ/p |
|---|---|---|---|---|
| AIME zero_shot | 2225 | 0.213 | 0.480 | 2.26× |
| AIME CoT (gpt-4.1-mini) | 425 | 0.375 | 0.607 | 1.62× |
| GPQA zero_shot | 2225 | 0.467 | 0.823 | 1.76× |
| GPQA CoT (gpt-4.1-mini) | 425 | 0.550 | 0.789 | 1.44× |

CoT raises AIME p by **+77%** (0.21→0.38) but φ by only **+26%** (0.48→0.61). Prompt is the dominant axis on C6's own data.

**#3 Per-runner heterogeneity** [done]
- p: **0.000 to 0.708** (70× spread), CV = 1.07
- φ: 0.172 to 0.924, CV = 0.37
- 14/53 runners have p in E1 range [0.02, 0.08]: mean φ = **0.357** vs E1 φ = 0.482–0.497
- **Platform residual at matched p: 0.13–0.14** (runner-level protocol effect, NOT pooling artifact)

**#4 Pooling** [done]
- Low-p subset (69% of AIME rows, p<0.1): φ = 0.378
- Pooled AIME φ = 0.480 (pulled up by high-p runners)
- Pooling is a mixture, not a dilution mechanism

**#5 Consensus-gain** [done]
- AIME: **+0.053** (44/53 runners positive), GPQA: **+0.021**
- Unparseable rate: 5.2% (2.6/50 avg)
- Direction consistent with E1 (+0.02) and Tier-3 (+0.05)

**#6 Arithmetic** [done]
- 53×100 = 5300 ✓; 196 AIME + 198 GPQA = 394 ✓
- Each runner: 25 AIME + 25 GPQA = 50 questions ✓
- Runner pair overlap: mean 3.2/25, 33 pairs zero-overlap, 272 pairs ≥5-overlap
- Structure confirmed, no K=50 trap

### Interpretation verdicts (P3 battery)

| Interpretation (Rev 3) | P3 evidence | Verdict |
|---|---|---|
| I1: T=1.0 is a headwind | #2: CoT (prompt) raises p +77%, T direction unisolated | **CONFIRMED (refined)**: prompt > T in effect size; T still a headwind |
| I2: Pooling dilution explains low-p φ | #3: 14 runners at E1 p have φ=0.357 (gap 0.13); #4: pooling is mixture, not dilution | **PARTIALLY CONFIRMED**: heterogeneity is real, but mechanism is protocol diversity, not dilution |
| I3: C6 = 53-protocol mixture | #3: p 0.00–0.71 (70×), CV=1.07; #6: 25 q/runner, mean overlap 3.2 | **CONFIRMED**: C6 is a 53-protocol mixture, not a single reference |
| I4: 2.3× difficulty retracted | #6: 196 AIME, similar era to E1 | **MAINTAINED**: difficulty controlled |

### Corrected attribution (final)

**p-cliff (C6 0.32 vs E1 0.09 on matched questions) = protocol effect, not difficulty.**
Protocol axes, ranked by measured effect size on C6's own data:
1. **Prompt style** (CoT vs zero-shot): +77% on p (P3 #2) — largest measurable axis
2. **Runner-level protocol** (53 heterogeneous): p 0.00–0.71, CV=1.07 (P3 #3) — dominant source of variance
3. **T** (1.0 vs 0.7): direction headwind, magnitude unisolated (I1)
4. **Parsing** (unparseable 5.2%): minor (P3 #5)
5. **Difficulty**: controlled (F4, I4) — NOT a contributor

**Platform residual (0.13) at matched p** = runner-level protocol effect. The 14 C6 runners with p in E1 range have φ = 0.33–0.44, systematically below E1's 0.48–0.50. This is the "T + prompt + parsing" residual, measured on C6's own data.

---

## Round 5 — Estimand Mismatch Erratum (2026-11-09)

### F6 — E1 "φ" = κ_emp_raw (plurality share), NOT κ-ratio

**Erratum**：E1 四个值（0.4821/0.8695/0.4969/0.8971）是 **κ_emp_raw**（mean of n_majority/K across (question, run) pairs），即 plurality share。C6 冻结预测（0.6155/0.8132/0.7892/0.9425）是 **κ_rival_raw/κ_emp_raw**（κ-ratio）。两个不同估计量进了同一张判定表。

**证据**（`c6_decomposition_v2.json`，mini/aime/ZS K=32）：
- `phi_mean` = 0.6165 = `k_rival_raw_mean` / `k_emp_raw_mean` = 0.2511 / 0.4073
- `k_emp_raw_mean` = 0.4073 ← **这才是 E1 同层量**
- E1 "φ" = 0.4821 ← 也是 κ_emp_raw

**有效对比（share vs share, K=32）**：

| Cell | E1 κ_emp | C6 κ_emp_raw | Δ | 方向 |
|---|---|---|---|---|
| mini/aime/ZS | 0.4821 | 0.4073 | +0.075 | E1 > C6 |
| mini/gpqa/ZS | 0.8695 | 0.7726 | +0.097 | E1 > C6 |
| 4.1/aime/ZS | 0.4969 | 0.4318 | +0.065 | E1 > C6 |
| 4.1/gpqa/ZS | 0.8971 | 0.8677 | +0.029 | E1 > C6 |

**4/4：E1 plurality share > C6**。协议效应 on concentration 成立。

### F7 — κ-ratio 判定 pending

E1 只测了 κ_emp（分母），未测 κ_rival（分子，需 MC null 管线）。"4/4 OUT" 的 κ-ratio 判定 **不成立**——分子缺失。

**正确状态**：
- κ_emp 层：E1 > C6 4/4 → 协议效应 **confirmed**
- κ-ratio 层：E1 κ_rival 缺失 → **pending**（需 MC null 管线，~$5-10 GPU）

### I5 — "难度不是因子"收窄为两层（修正 Rev 4 I4）

F4 杀掉的是 **era 轴**（C6 43.4% pre-2000 vs E1 ~57%，相似）。但 **matched vs unmatched 难度差**（qwen matched 0.38 vs unmatched 0.16；E1 matched 0.09 vs full 0.04 = 2.25×）是 **题级组成效应**，不是 era 效应。

**修正**：
- matched-question p-cliff（0.32 vs 0.09）：难度被构造控制 → "纯协议效应" **成立**
- full-set gap（7.5×）：仍含组成因子（~2.1-2.3×）→ 机制开放
- "难度不是因子" blanket 版本 **撤销**，改为"era 轴移除，题级组成效应保留"

### I6 — 平台残差 0.13 有 K 混杂（修正 Rev 4 I2）

14 C6 runners @K=50（κ_emp=0.357）vs E1 @K=32（0.482）。§6.2 K 曲线：K=50→32 抬 φ +0.02~0.05。K 调整后残差 ~0.08-0.10，不是 0.13。

**修正**：I2 "机制是协议多样性非稀释" 证据不足（K 混杂 + 14 runners 是低 p 尾部 + 每人 25 题噪声大）。需 K-thinning 配对检验（$0，待做）。

### I7 —
> "Plurality agreement transfers across protocols (E1 share > C6 share in 4/4 cells), but consensus accuracy does not (C6 gain +0.053, E1 gain ≈0). The E1 protocol concentrates votes on wrong answers; C6's heterogeneous runners do not."
### I1 措辞修正

Rev 4 判定表写 "CONFIRMED — prompt > T"。但 T 在 C6 里未分离（全员 T=1.0）。正确措辞：**prompt = 最大已测轴；T 方向逆风、幅度待夜跑**。

### 修正后顺序

1. [done] 判定表修正（estimand mismatch 文档化）
2. [done] Round 5（本段）
3. [done] Step-3 电池（3a 跑中，3b/3c/3d 完成）
4. 夜跑 anatomy 版（AO/CoT × GPQA/AIME 2×2 + T 臂）
5. Phase 3（T1-T13 + era 审计 + "band 噪声内" 清除）
6. Phase 4 回信（两层难度处理 + jewel 句）

---

## Round 6 — Step-3 Battery Results (2026-11-09)

### 3b: 配对 prompt 检验（17 runner, CoT vs 自家 ZS, 同 25 题）

**P3#2 的 +77% 是 runner 构成伪影。** 干净配对效应：

| 测试 | P3#2 (pooled, 污染) | 3b (paired, 干净) | CI (cluster bootstrap) | 显著? |
|------|---------------------|-------------------|----------------------|-------|
| AIME Δp | +77% (0.21→0.38) | **+23%** (0.31→0.38) | [-0.3%, +15.7%] | **否** |
| AIME Δφ | +26% (0.48→0.61) | **+3.0%** (0.58→0.61) | [-1.3%, +8.7%] | **否** |
| GPQA Δp | +18% (0.47→0.55) | **+14%** (0.48→0.55) | [+2.0%, +12.1%] | 是 |
| GPQA Δφ | -4% (0.82→0.79) | **-1.6%** (0.80→0.79) | [-5.3%, +2.1%] | 否 |

**协议轴排名翻转**：runner 异质性（CV=1.07）> prompt。AIME 配对 prompt 效应不显著。

### 3c: K-thin + 稀释检验

| 量 | 值 |
|---|---|
| Pooled φ (53 runners, K=50) | 0.4756 |
| Mean per-runner φ | 0.4756 |
| **稀释 (pooled − mean)** | **0.0000（零稀释）** |
| K-thin Δφ (50→32) | −0.0095 |
| E1 φ (K=32 native) | 0.4821 |
| Gap (E1 − C6_K50) | +0.0065 |
| Gap (E1 − C6_thinned) | +0.0160 |

**I2 修正**：稀释假说被否（pooled = mean per-runner）。K 效应小且方向反。平台残差是真实协议效应，量级 +0.007 to +0.016（非 0.13——旧值是低 p 尾部选择偏差）。

### 3d: 53/147 组成分解

| 量 | 值 |
|---|---|
| Matched gap (协议 only) | 3.6× |
| Full gap (协议 + 组成) | 5.5× |
| **组成份额** | **35%** |
| **协议份额** | **65%** |

**I5 修正**：两层结构确认。Matched gap = 纯协议。Full gap = 65% 协议 + 35% 组成。

### 3a: E1 κ_rival（跑中）

- PID 2746256, n_sim=1e5, seed 0, started 08:54
- 输出：`experiments/attribution/e1_kappa_rival.json`
- 完成后：prereg v2.2 判定正式落地（IN/OUT per cell）
- 预注册解读：κ-ratio 判定 > share 对比（prereg 为准）

### 修正后协议轴排序（Round 6 最终）

| 排名 | 轴 | 证据 | 效应量 |
|---|---|---|---|
| **#1** | **Runner 异质性** | 3b: 配对 prompt 不显著; P3#3: CV=1.07 | 70× p spread |
| #2 | Prompt style | 3b: GPQA 配对 +14% 显著, AIME 不显著 | +2-14% on p |
| #3 | T (1.0 vs 0.7) | 方向逆风, 幅度待夜跑 | 未分离 |
| #4 | Parsing | P3#5: unparseable 5.2% | 次要 |
| — | Difficulty (era) | F4: 移除 | 0 |
| — | Difficulty (题级组成) | 3d: 35% of full gap | 保留 |

### Headline (Rev 6 final)
> "Plurality agreement transfers across protocols (E1 share > C6 share in 4/4 cells, post-hoc), but the preregistered κ-ratio test is pending (E1 κ_rival in computation). The clean paired prompt effect is small and benchmark-dependent (GPQA +14% significant, AIME +23% not significant) — runner heterogeneity (CV=1.07, 70× p spread) dominates the protocol effect. The full-set gap decomposes into 65% protocol + 35% question composition; the matched-question gap (3.6×) is the cleaner protocol estimate."
