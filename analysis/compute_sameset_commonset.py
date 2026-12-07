#!/usr/bin/env python3
import sys, os, json, ast, argparse
import numpy as np
import pandas as pd
sys.path.insert(0, 'analysis')
from kappa_rival_preference import (iid_mc_plurality_pref, _aggregate_labels,
                                   _subtract, _C_for)
from kappa_rival_dispersion import dm_plurality_stats

model, benchmark, prompt = 'gpt-4.1-mini', 'aime', 'zero_shot'
K, n_sim, min_wrong = 50, 100000, 3

cases = pd.read_parquet('data/raw/case_results_deid.parquet')
dist = pd.read_parquet('data/raw/answer_distributions_deid.parquet')
mp = cases.drop_duplicates(["axis", "condition", "model", "prompt"])[
    ["axis", "condition", "model", "prompt"]]
dist = dist.merge(mp, on=["axis", "condition"], how="left")

dm = json.load(open('results/p1_dm_sameset_nsim1e5.json'))
def find_cell(d):
    if isinstance(d, dict):
        if d.get('model')==model and d.get('benchmark')==benchmark and d.get('prompt')==prompt:
            return d
        for v in d.values():
            r = find_cell(v)
            if r: return r
    elif isinstance(d, list):
        for v in d:
            r = find_cell(v)
            if r: return r
dmcell = find_cell(dm)
restrict_set = set(dmcell['restrict_case_ids'])
alpha = dmcell['fitted_alpha']

dsub = dist[(dist['model']==model)&(dist['benchmark']==benchmark)&(dist['prompt']==prompt)].copy()
dsub = dsub[dsub['case_id'].isin(restrict_set)]
dsub['_wrong'] = ~dsub['majority_is_correct'].astype(bool)
ns = argparse.Namespace(c_gpqa=4, aime_c_mode='mean_distinct', aime_c_fixed=None)
c = int(_C_for(None, benchmark, dsub, ns))

wrong_per_case = dsub.groupby('case_id')['_wrong'].sum()
n_runs_per_case = dsub.groupby('case_id').size()
case_A_sum = dsub.groupby('case_id')['A'].sum()
usable = []
for cid, nw in wrong_per_case.items():
    if nw < min_wrong or n_runs_per_case[cid] < 2:
        continue
    for sid in dsub.loc[(dsub['case_id']==cid)&(dsub['_wrong']), 'student_id']:
        usable.append((cid, sid))
case_agg = {cid: _aggregate_labels(g['answer_counts']) for cid, g in dsub.groupby('case_id')}

print(f"restrict cases={len(restrict_set)}  alpha={alpha}  c={c}  usable={len(usable)}", flush=True)

rng_pref = np.random.default_rng(42)
rng_dm   = np.random.default_rng(42)
rows = []
for i,(cid, sid) in enumerate(usable):
    case_rows = dsub[dsub['case_id']==cid]
    n_case = int(n_runs_per_case[cid])
    test = case_rows[case_rows['student_id']==sid]
    A_test = float(test['A'].iloc[0])
    gt = str(case_rows.loc[case_rows['student_id']==sid, 'ground_truth'].iloc[0])
    p_lopo = float(np.clip((float(case_A_sum[cid]) - A_test)/(n_case-1), 1e-6, 1.0-1e-6))
    test_counts = ast.literal_eval(test['answer_counts'].iloc[0])
    q = _subtract(case_agg[cid], test_counts, gt)
    if not q:
        continue
    alpha_emp = float(test['C'].iloc[0])
    mc = iid_mc_plurality_pref(p_lopo, int(c), K, n_sim, q, gt, rng_pref)
    e_w_pref = mc['E_alpha_given_wrong']; valid_pref = bool(np.isfinite(e_w_pref) and mc['n_wrong']>0)
    e_w_dm, _, n_w_dm = dm_plurality_stats(p_lopo, K, n_sim, q, alpha, rng_dm)
    valid_dm = bool(np.isfinite(e_w_dm) and n_w_dm>0)
    rows.append((cid, sid, e_w_pref, valid_pref, e_w_dm, valid_dm, alpha_emp))
    if (i+1) % 100 == 0:
        print(f"  progress {i+1}/{len(usable)}", flush=True)

qdef = len(rows)
pv = sum(r[3] for r in rows); dv = sum(r[5] for r in rows)
S = [r for r in rows if r[3] and r[5]]
print(f"q-definable={qdef}  pref-valid={pv} (committed 403)  dm-valid={dv} (committed 428)  S={len(S)}", flush=True)

def cov(eidx, subset):
    e = np.array([r[eidx] for r in subset if np.isfinite(r[eidx])], dtype=float)
    a = np.array([r[6] for r in subset], dtype=float)
    return float(e.mean()/a.mean()) if (len(e) and a.mean()>0) else float('nan')

cps, cds = cov(2, S), cov(4, S)
print("\n=== COMMON SET S ===", flush=True)
print(f"Coverage_pref(on S) = {cps:.6f}   (committed 0.596310)", flush=True)
print(f"Coverage_dm  (on S) = {cds:.6f}   (committed 1.718956)", flush=True)
print(f"Delta phi          = {abs(cps-cds):.6f}", flush=True)
print(f"(committed delta   = {abs(0.596310-1.718956):.6f})", flush=True)
