import sys; sys.path.insert(0, '.')
import numpy as np, pandas as pd, json, ast
from kappa_decompose import iid_mc_plurality_perq_sample
from kappa_rival_preference import _C_for
from types import SimpleNamespace

case = pd.read_parquet('../data/raw/case_results_deid.parquet')
dist = pd.read_parquet('../data/raw/answer_distributions_deid.parquet')
mp = case.drop_duplicates(['axis','condition','model','prompt'])[['axis','condition','model','prompt']]
dist = dist.merge(mp, on=['axis','condition'], how='left')
dist['cell'] = dist['model'] + '|' + dist['benchmark'] + '|' + dist['prompt']

UNP = '_UNPARSEABLE_'
def _parse(s):
    if isinstance(s, str):
        return ast.literal_eval(s)
    return s if isinstance(s, dict) else {}

rows = []
for _, r in dist.iterrows():
    d = _parse(r['answer_counts'])
    gt = r['ground_truth']
    stored_maj = r['majority_answer']
    K = int(r['K'])
    alpha = float(r['C'])
    no_valid = (UNP in d) and (d[UNP] >= K)
    parseable = {k: v for k, v in d.items() if k != UNP and v > 0}
    if parseable:
        mx = max(parseable.values())
        argmax_w = min([k for k, v in parseable.items() if v == mx])
    else:
        argmax_w = None
    rows.append({
        'cell': r['cell'], 'case_id': r['case_id'], 'benchmark': r['benchmark'],
        'alpha': alpha, 'K': K,
        'stored_correct': (stored_maj == gt),
        'argmax_correct': (argmax_w == gt) if argmax_w is not None else None,
        'no_valid': no_valid,
    })
df = pd.DataFrame(rows)

with open('../results/kappa_rival_preference.json') as f:
    comm = json.load(f)
comm_map = {}
for row in comm['cells']:
    key = row['model'] + '|' + row['benchmark'] + '|' + row['prompt']
    comm_map[key] = row

cfg = SimpleNamespace(c_fixed=None, c_gpqa=4, aime_c_mode='mean_distinct', aime_c_fixed=None)
rng = np.random.default_rng(0)

hdr = "{:<38} {:>6} {:>6} {:>6} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}"
print(hdr.format('cell', 'A1_ke', 'A2_ke', 'A3_ke', 'k_iid', 'A1_p', 'A2_p', 'A3_p', 'dA', 'dU', 'tot'))
print('-' * 135)

results = {}
for cell in sorted(df['cell'].unique()):
    g = df[df['cell'] == cell]
    benchmark = g['benchmark'].iloc[0]
    K = int(g['K'].iloc[0])
    gd = dist[dist['cell'] == cell]
    c = _C_for(None, benchmark, gd, cfg)
    if c <= 1:
        c = 2.0
    p_i = gd.groupby('case_id')['A'].mean().to_numpy()
    p_all = p_i.mean()
    denom = (1.0 - p_all) / (c - 1)
    r_mc = iid_mc_plurality_perq_sample(p_i, int(c), K, 100000, rng)
    k_iid = r_mc['kappa_iid']

    w1 = ~g['stored_correct']
    a1 = g.loc[w1, 'alpha'].mean()
    kemp1 = a1 / denom

    w2 = ((g['argmax_correct'] == False) | g['no_valid'])
    a2 = g.loc[w2, 'alpha'].mean() if w2.sum() > 0 else np.nan
    kemp2 = a2 / denom if np.isfinite(a2) else np.nan

    w3 = ((g['argmax_correct'] == False) & (~g['no_valid']))
    a3 = g.loc[w3, 'alpha'].mean() if w3.sum() > 0 else np.nan
    kemp3 = a3 / denom if np.isfinite(a3) else np.nan

    phi1 = k_iid / kemp1
    phi2 = k_iid / kemp2 if np.isfinite(kemp2) else np.nan
    phi3 = k_iid / kemp3 if np.isfinite(kemp3) else np.nan
    dA = phi2 - phi1
    dU = phi3 - phi2
    tot = phi3 - phi1

    results[cell] = {
        'k_iid': round(k_iid, 6), 'kemp1': round(kemp1, 6),
        'kemp2': round(kemp2, 6) if np.isfinite(kemp2) else None,
        'kemp3': round(kemp3, 6) if np.isfinite(kemp3) else None,
        'phi1': round(phi1, 6), 'phi2': round(phi2, 6) if np.isfinite(phi2) else None,
        'phi3': round(phi3, 6) if np.isfinite(phi3) else None,
        'dA_winner_source': round(dA, 6), 'dU_unparseable': round(dU, 6),
        'tot': round(tot, 6),
        'n_w1': int(w1.sum()), 'n_w2': int(w2.sum()), 'n_w3': int(w3.sum()),
        'n_nv': int(g['no_valid'].sum()), 'n_runs': int(len(g)),
        'alpha1': round(float(a1), 6),
        'alpha2': round(float(a2), 6) if np.isfinite(a2) else None,
        'alpha3': round(float(a3), 6) if np.isfinite(a3) else None,
    }
    print(hdr.format(cell,
        f"{kemp1:.4f}", f"{kemp2:.4f}" if np.isfinite(kemp2) else "  -  ",
        f"{kemp3:.4f}" if np.isfinite(kemp3) else "  -  ",
        f"{k_iid:.4f}", f"{phi1:.4f}",
        f"{phi2:.4f}" if np.isfinite(phi2) else "  -  ",
        f"{phi3:.4f}" if np.isfinite(phi3) else "  -  ",
        f"{dA:+.4f}", f"{dU:+.4f}" if np.isfinite(dU) else "  -  ",
        f"{tot:+.4f}" if np.isfinite(tot) else "  -  "))

print()
print("=== Arm 1 vs committed ===")
for cell, r in sorted(results.items()):
    model, bench, prompt = cell.split('|')
    ckey = model + '|' + bench + '|' + prompt
    if ckey in comm_map:
        ck = comm_map[ckey]
        print(f"{cell:<38} kemp A1={r['kemp1']:.4f} comm={ck['kappa_empirical']:.4f} "
              f"diff={r['kemp1']-ck['kappa_empirical']:+.4f} | "
              f"k_iid={r['k_iid']:.4f} comm={ck['kappa_iid_perq']:.4f} | "
              f"n_wrong A1={r['n_w1']} comm={ck['n_wrong']} | "
              f"nv={r['n_nv']}")

print()
print("=== Pool sizes ===")
for cell, r in sorted(results.items()):
    print(f"{cell:<38} A1={r['n_w1']:>5}  A2={r['n_w2']:>5}  A3={r['n_w3']:>5}  "
          f"nv={r['n_nv']:>3}  total={r['n_runs']:>5}  "
          f"A1-A2={r['n_w1']-r['n_w2']:+d}  A2-A3={r['n_w2']-r['n_w3']:+d}")

with open('../results/three_arm.json', 'w') as f:
    json.dump(results, f, indent=2)
print("\nSaved to results/three_arm.json")
