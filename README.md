# Decomposing Wrong-Consensus Agreement in LLM Self-Consistency

Code, data, and results for the paper of the same name. The manuscript
itself is not hosted here (non-OA journal publication); see the preprint:
[arXiv:2608.18795](https://arxiv.org/abs/2608.18795).

## What the paper studies

When a language model is sampled repeatedly on the same question, the majority
answer and its share of the votes are read as a confidence signal. This is the
self-consistency heuristic: higher agreement, higher reliability.

The signal degrades on hard questions. Wrong answers can agree as strongly as
right ones, so the assumption breaks down exactly where confidence is most
needed. This repository accompanies a quantitative account of what that
wrong-consensus agreement contains.

## The decomposition

We normalize a wrong run's expected agreement with the consensus by the
reference scale

```
d = (1 - p) / (C - 1)
```

where `p` is single-sample accuracy and `C` the number of answer options. The
resulting agreement index is split into two parts:

- a **mechanical** component, the agreement a plurality vote would produce from
  the per-case answer preference alone; and
- a **preference-unexplained residual**, the remainder.

The mechanical reference is leak-free. Each case's preference and accuracy are
estimated from that case's other runs only, so the samples need not be
independent. The central quantity is the coverage

```
phi = kappa_rival / kappa_emp
```

the fraction of the observed wrong-consensus agreement that the mechanical
account explains.

## Main results

- On public GPT-4.1 per-run data, `phi` is 0.78–0.90 on multiple-choice
  GPQA-Diamond and 0.59–0.87 on open-ended AIME, where a preference-unexplained
  residual remains.
- Under one fixed protocol (4 runs, 32 votes, temperature 0.7), all ten cells
  across five open-weights checkpoints sit at `phi` near 1, and the pattern
  holds for a two-run design.
- Agreement is treated as graded evidence of correctness, not a certificate.
  The paper proposes no new voting method.

## Repository layout

```
analysis/         one script per reported table and appendix (see pipeline below)
analysis/kappa_tool/   reusable decomposition package: loader, decomposer, CLI, parity tests
data/raw/         de-identified per-run tables (Ding 2026), 5,300 runs, 8 cells
data/sampled/tier3/    5 open-weights checkpoints, fixed protocol (4 runs x 32 votes, T=0.7), 10 cells
data/sampled/gpt41/    GPT-4.1 API bridge (single-prompt, 32 votes/run), 4 frontier cells
data/sampled/per_llm/  MMLU anchoring (Qwen3.5-9B, 2 settings)
data/benchmarks/  GPQA-Diamond (198q) and AIME (200q) question sets
results/          committed evidence as JSON, one file per reported number
experiments/      supplementary experiments: attribution, decomposition, finite-donor,
                  frozen-bootstrap, temp-prompt factorial, and process documentation
```

## Research pipeline

```
data/raw/ ──→ analysis/kappa_rival_preference.py ──→ results/kappa_rival_preference.json  (Table 3)
                 │
                 ├──→ analysis/reproduce_backfire.py     ──→ results/backfire_repro.json         (Table 12)
                 ├──→ analysis/champion_fragility.py     ──→ results/champion_fragility.json     (Table 13)
                 ├──→ analysis/jensen_gap.py             ──→ results/jensen_gap.json             (Table 14)
                 ├──→ analysis/phi_split_test.py         ──→ results/phi_split_test.json         (Appendix C)
                 ├──→ analysis/phi_association.py        ──→ results/phi_association.json        (Appendix C)
                 ├──→ analysis/finite_donor_mc.py        ──→ results/finite_donor_mc.json        (Appendix F)
                 ├──→ analysis/refit_ci.py               ──→ results/refit_ci.json               (Appendix C)
                 ├──→ analysis/kappa_rival_dispersion.py ──→ results/p1_dm_sameset_nsim1e5.json (Appendix G)
                 ├──→ analysis/kappa_rival_preference.py (--restrict-case-ids = DM held-out half, one run per cell) ──→ results/p1_pref_sameset_nsim1e5_*.json
                 │        └──→ analysis/make_pref_sameset.py (asserts restrict sets = re-derived held-out halves) ──→ results/p1_pref_sameset_nsim1e5.json (Table 11)
                 │
data/sampled/tier3/ ──→ analysis/tier3_kappa.py ──→ results/tier3_kappa.json  (Table 4)
                         │
                         ├──→ analysis/tier3_kappa_r2.py       ──→ results/tier3_kappa_r2.json    (Appendix E)
                         ├──→ analysis/tier3_csens_122b.py     ──→ results/tier3_csens_122b.json  (Appendix E)
                         │
data/sampled/gpt41/ ──→ analysis/run_tier3_hier.py --input-dir data/sampled/gpt41 --prefix gpt41_
                         │    (JSONL → canonical inputs; canonical script per cell, case-clustered)
                         ├──→ results/tier3_hier_gpt-4.1*.json   (Table 5)
                         └──→ analysis/bridge_per_unit_gap.py ──→ results/bridge_per_unit_gap.json (Table 5)
                         │
robustness (all data sources):
                         analysis/split_half_placebo.py, tiebreak_compare.py, three_arm_rival.py,
                         synthetic_floor_v3.py, k32_sensitivity.py, pilot_stability.py, ...
                         ──→ results/placebo_*.json, tiebreak_sensitivity.json, three_arm_rival.json, ...
                         (Appendices B, D, F, H, I, J)
```

## Requirements

```
pip install -r requirements.txt
```

The dependencies are `numpy`, `pandas`, `pyarrow`, and `scipy`.

## Reproduction

Every number in the paper is produced by a committed script from committed
data with a fixed seed (0); the RNG stream is deterministic, so identical
commands reproduce the committed `results/*.json` bit for bit. (The
Appendix G same-set DM file was generated with seed 42 as recorded in its
`args` field; the same-set fixed-preference re-runs use the canonical
seed 0 and are restricted per cell to the DM held-out half.)

Main decomposition (Table 3), about four hours (`n_sim = 10^5` over the held-out
wrong runs at K = 50). `kappa_emp` is deterministic and identical at any
`n_sim` (re-verified independently from the raw tables, 8/8 cells); `phi` and
the CIs depend on the simulation and fall within the canonical MC error at
lower `n_sim` (MC SE <= 4e-3 kappa units; see the table caption):

```
python3 analysis/kappa_rival_preference.py \
  --input-cases data/raw/case_results_deid.parquet \
  --input-dist  data/raw/answer_distributions_deid.parquet \
  --output results/kappa_rival_preference.json \
  --seed 0 --bootstrap 10000 --n-sim 100000 --min-wrong 1 \
  --c-gpqa 4 --aime-c-mode mean_distinct
```

Shrinkage variants (Appendix B), `lambda` in {1, 0.5, 0}:

```
for LAM in 1.0 0.5 0.0; do
python3 analysis/kappa_rival_preference.py \
  --input-cases data/raw/case_results_deid.parquet \
  --input-dist  data/raw/answer_distributions_deid.parquet \
  --output results/kappa_rival_shrink_lam$LAM.json \
  --seed 0 --bootstrap 2000 --n-sim 20000 --min-wrong 1 --shrink $LAM \
  --c-gpqa 4 --aime-c-mode mean_distinct
done
```

C-invariance (Appendix C), C in {9, 20}:

```
for CVAL in 9 20; do
python3 analysis/kappa_rival_preference.py \
  --input-cases data/raw/case_results_deid.parquet \
  --input-dist  data/raw/answer_distributions_deid.parquet \
  --output results/kappa_rival_csens_C$CVAL.json \
  --seed 0 --bootstrap 100 --n-sim 2000 --min-wrong 1 \
  --c-gpqa 4 --aime-c-mode fixed --aime-c-fixed $CVAL
done
```

Run-level preference heterogeneity under a Dirichlet-multinomial null
(Appendix D):

```
PYTHONPATH=analysis python3 analysis/kappa_rival_dispersion.py \
  --input-cases data/raw/case_results_deid.parquet \
  --input-dist  data/raw/answer_distributions_deid.parquet \
  --output results/kappa_rival_dispersion.json \
  --seed 0 --n-sim 2000 --min-wrong 1
```

Tie-break convention (Conventions): the committed `results/kappa_rival_tie_*.json`
files use `--bootstrap 100 --n-sim 2000`; `--tie-break random --tie-seed S`
(S = 1, 2, 3) replaces the default argmin convention in the same command.

Remaining tables, one script each:

```
python3 analysis/reproduce_backfire.py --input data/raw/case_results_deid.parquet \
  --output results/backfire_repro.json --seed 0 --bootstrap 10000 --n-bins 5
python3 analysis/champion_fragility.py --input data/raw/case_results_deid.parquet \
  --output results/champion_fragility.json --seed 0 --bootstrap 10000
python3 analysis/jensen_gap.py --input data/raw/answer_distributions_deid.parquet \
  --input-cases data/raw/case_results_deid.parquet --output results/jensen_gap.json
python3 analysis/kappa_support_audit.py --input-cases data/raw/case_results_deid.parquet \
  --input-dist data/raw/answer_distributions_deid.parquet --output results/kappa_support_audit.json
python3 analysis/phi_split_test.py --input results/kappa_rival_preference.json \
  --output results/phi_split_test.json
python3 analysis/make_figures.py --rival results/kappa_rival_preference.json \
  --backfire results/backfire_repro.json --outdir figs
```

(`--outdir paper` is the scripts' default, for the private manuscript tree;
any writable directory works.)

Controlled replication (10 cells): the raw samples are committed in
`data/sampled/tier3/` (protocol: 4 runs x 32 votes, temperature 0.7; sampler
`analysis/extract_tier3.py`), so every analysis below re-runs on CPU without
GPU access.

```
python3 analysis/tier3_kappa.py       # canonical 10-cell decomposition -> results/tier3_kappa.json
python3 analysis/tier3_kappa.py --check   # re-verifies p/phi against committed values, no writes
python3 analysis/tier3_data_audit.py      # data-integrity gate; cite only if 10/10 OK
python3 analysis/tier3_kappa_r2.py        # runs-per-case sensitivity, ~35 min
python3 analysis/tier3_csens_122b.py      # C-invariance spot check
python3 analysis/fig_phi_vs_p.py          # Figure 2, as in the preprint
```

Protocol-matched bridge (Table 5), GPT-4.1 API single-prompt sampling. The
driver converts the committed JSONL to the canonical input schema and runs
`kappa_rival_preference.py` per cell (case-clustered bootstrap, `n_sim = 10^5`,
seed 0); the committed top-level `results/tier3_hier_gpt-4.1*.json` are those
per-cell outputs (a re-run writes them under `results/checkpoints/`). The `--agg` file is a derived convenience, not committed evidence: direct it to a scratch path (e.g. /tmp) — the committed evidence is the four per-cell `results/tier3_hier_gpt-4.1*.json`:

```
python3 analysis/run_tier3_hier.py \
  --input-dir data/sampled/gpt41 --prefix gpt41_ \
  --agg /tmp/tier3_hier_gpt41_phi.json
python3 analysis/bridge_per_unit_gap.py \
  --data-dir data/sampled/gpt41 \
  --output results/bridge_per_unit_gap.json \
  --n-sim 20000 --n-splits 30 --seed 0
```

The tier-3 checkpoints use the same driver with default arguments; note its
default `--agg` target is the committed (hierarchical-variant) aggregate
`results/tier3_hier_phi.json`, so pass a distinct `--agg` if you want to
keep the committed file. The hierarchical-bootstrap variant
(`kappa_rival_parallel.py --hierarchical`, source of the `*_ci_hierarchical`
columns in that aggregate) is supplementary and not an input to the
manuscript.

Two notes. `results/tier3_hier_phi.json` and
`results/tier3_hier_qwen3.5_122b_gpqa.json` are supplementary tier-3
artifacts from the hierarchical-bootstrap variant (not cited by the
manuscript). `results/kappa_decompose.json` is the first-generation evidence
file: its `kappa_iid_perq` differs from the canonical at the third decimal
(same function and seed, but a different RNG-consumption order across scripts,
i.e. MC sampling noise, not a bug), and the paper follows
`results/kappa_rival_preference.json`, except that the Appendix A columns
`wc_emp`/`wc_perq`/`wc_pooled` come from `results/kappa_decompose.json`. A full
regeneration takes about four hours; bit-for-bit CI reproduction needs the same
`n_sim = 10^5` and seed 0.

## Data

- **GPT-4.1 per-run data (primary).** De-identified rows from Ding (2026),
  released under CC BY 4.0. 5,300 runs across 8 cells (gpt-4.1 / mini / nano
  x GPQA-Diamond / AIME x ZS / CoT), K = 50 votes per run. Committed in
  `data/raw/` (per-run results + per-run answer-count distributions).
- **Open-weights sampling (controlled replication).** Five checkpoints
  (Qwen3.5-9B, Qwen3.5-122B, Qwen3.8-27B, Gemma4-26B, Gemma4-31B) under one
  fixed protocol (4 runs x 32 votes, T = 0.7, zero-shot). 10 cells committed in
  `data/sampled/tier3/`. Sampler: `analysis/extract_tier3.py`.
- **GPT-4.1 API bridge (protocol-matched frontier).** Single-prompt sampling
   via the OpenAI API on four frontier cells (gpt-4.1 / mini x GPQA / AIME),
   32 votes/run (one mini GPQA run has 1 valid vote; `K` is taken per run,
   so the analyses use the recorded counts as-is). Committed in
   `data/sampled/gpt41/`. Sampler: `analysis/extract_gpt41_api.py`.
- **MMLU anchoring.** Qwen3.5-9B on MMLU (K=16) and MMLU-Pro (K=32),
  committed in `data/sampled/per_llm/`.
- **Benchmarks.** GPQA-Diamond (198 questions) and AIME 1983-2024 (933-question full set in `data/benchmarks/`; the
  200-question subset is derived by the sampler, stratified by decade,
  seed 42).

All inputs are committed. No figure or table depends on a gated or external
download.

## Citation

```bibtex
@misc{zhang2026decomposing,
  title         = {Decomposing Wrong-Consensus Agreement in Large Language
                   Model Self-Consistency},
  author        = {Zhang, Lizhuo and Tang, Mengmeng and Long, Chenfeng and
                   Tang, Xiaoyong and Luo, Xiang},
  year          = {2026},
  eprint        = {2608.18795},
  archivePrefix = {arXiv}
}
```
