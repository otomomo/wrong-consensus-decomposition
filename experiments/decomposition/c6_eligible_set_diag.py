#!/usr/bin/env python3
"""Precise diagnostic: compare eligible sets between committed and C6 v2 for mini/aime/CoT.

For each (cid, sid) in the usable set, compute q_case using:
  (a) committed pipeline's dsub data
  (b) C6 v2's boot data (reconstructed via json.dumps round-trip)

Report which runs pass/fail in each.
"""
import sys, os, ast
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import numpy as np
from kappa_rival_preference import _aggregate_labels, _subtract

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

case = pd.read_parquet(os.path.join(ROOT, "data/raw/case_results_deid.parquet"))
dist = pd.read_parquet(os.path.join(ROOT, "data/raw/answer_distributions_deid.parquet"))
mp = case.drop_duplicates(["axis","condition","model","prompt"])[["axis","condition","model","prompt"]]
dist = dist.merge(mp, on=["axis","condition"], how="left")

# mini/aime/CoT cell
dsub = dist[(dist["model"]=="qwen3.5:122b-mini") & (dist["benchmark"]=="aime") & (dist["prompt"]=="CoT")].copy()
print(f"dsub rows: {len(dsub)}")
print(f"dsub columns: {list(dsub.columns)}")
print(f"majority_is_correct: {dsub['majority_is_correct'].value_counts().to_dict()}")

# === Committed pipeline logic ===
dsub["_wrong"] = ~dsub["majority_is_correct"].astype(bool)
wrong_per_case = dsub.groupby("case_id")["_wrong"].sum()
n_runs_per_case = dsub.groupby("case_id").size()
case_A_sum = dsub.groupby("case_id")["A"].sum()

usable_comm = []
for cid, nw in wrong_per_case.items():
    if nw < 1 or n_runs_per_case[cid] < 2:
        continue
    for sid in dsub.loc[(dsub["case_id"]==cid) & dsub["_wrong"], "student_id"]:
        usable_comm.append((cid, sid))
print(f"\nCommitted usable set: {len(usable_comm)}")

cell_agg_c = _aggregate_labels(dsub["answer_counts"])
case_agg_c = {}
for cid, grp in dsub.groupby("case_id"):
    case_agg_c[cid] = _aggregate_labels(grp["answer_counts"])

comm_pass = []
comm_fail = []
for cid, sid in usable_comm:
    case_rows = dsub[dsub["case_id"] == cid]
    gt = str(case_rows.loc[case_rows["student_id"] == sid, "ground_truth"].iloc[0])
    test = case_rows[case_rows["student_id"] == sid]
    tc = test["answer_counts"].iloc[0]
    if isinstance(tc, str):
        tc = ast.literal_eval(tc)
    q = _subtract(case_agg_c[cid], tc, gt)
    if q:
        comm_pass.append((cid, sid))
    else:
        comm_fail.append((cid, sid))
print(f"Committed pass_q: {len(comm_pass)}, fail_q: {len(comm_fail)}")

# === C6 v2 logic (reconstruct boot) ===
from c6_k_subsample import _winner
boot_rows = []
for _, r in dsub.iterrows():
    counts = ast.literal_eval(r["answer_counts"]) if isinstance(r["answer_counts"], str) else r["answer_counts"]
    new_counts = dict(counts)  # K'=K, no subsampling
    import json as _json
    boot_rows.append({
        "case_id": r["case_id"],
        "student_id": r["student_id"],
        "answer_counts": _json.dumps(new_counts),
        "ground_truth": str(r["ground_truth"]),
        "K": int(r["K"]),
        "A": float(r["A"]),
        "C": float(r["C"]),
        "majority_is_correct": bool(r["majority_is_correct"]),
    })
boot = pd.DataFrame(boot_rows)
boot["_wrong"] = ~boot["majority_is_correct"].astype(bool)

wrong_per_case_b = boot.groupby("case_id")["_wrong"].sum()
n_runs_per_case_b = boot.groupby("case_id").size()
case_A_sum_b = boot.groupby("case_id")["A"].sum()

usable_boot = []
for cid, nw in wrong_per_case_b.items():
    if nw < 1 or n_runs_per_case_b[cid] < 2:
        continue
    for sid in boot.loc[(boot["case_id"]==cid) & boot["_wrong"], "student_id"]:
        usable_boot.append((cid, sid))
print(f"\nC6v2 usable set: {len(usable_boot)}")

cell_agg_b = _aggregate_labels(boot["answer_counts"])
case_agg_b = {}
for cid, grp in boot.groupby("case_id"):
    case_agg_b[cid] = _aggregate_labels(grp["answer_counts"])

boot_pass = []
boot_fail = []
for cid, sid in usable_boot:
    case_rows = boot[boot["case_id"] == cid]
    gt = str(case_rows.loc[case_rows["student_id"] == sid, "ground_truth"].iloc[0])
    test = case_rows[case_rows["student_id"] == sid]
    tc = test["answer_counts"].iloc[0]
    if isinstance(tc, str):
        tc = ast.literal_eval(tc)
    q = _subtract(case_agg_b[cid], tc, gt)
    if q:
        boot_pass.append((cid, sid))
    else:
        boot_fail.append((cid, sid))
print(f"C6v2 pass_q: {len(boot_pass)}, fail_q: {len(boot_fail)}")

# === Compare ===
comm_pass_set = set(comm_pass)
boot_pass_set = set(boot_pass)
only_comm = comm_pass_set - boot_pass_set
only_boot = boot_pass_set - comm_pass_set

print(f"\n=== COMPARISON ===")
print(f"Committed pass: {len(comm_pass_set)}")
print(f"C6v2 pass:      {len(boot_pass_set)}")
print(f"Only in committed: {len(only_comm)}")
print(f"Only in C6v2:      {len(only_boot)}")

if only_comm:
    print(f"\n--- Runs in committed but NOT in C6v2 ---")
    for cid, sid in sorted(only_comm):
        # Debug: show why C6v2 fails
        case_rows_b = boot[boot["case_id"] == cid]
        gt_b = str(case_rows_b.loc[case_rows_b["student_id"] == sid, "ground_truth"].iloc[0])
        test_b = case_rows_b[case_rows_b["student_id"] == sid]
        tc_b = test_b["answer_counts"].iloc[0]
        if isinstance(tc_b, str):
            tc_b = ast.literal_eval(tc_b)
        q_b = _subtract(case_agg_b[cid], tc_b, gt_b)
        
        case_rows_c = dsub[dsub["case_id"] == cid]
        gt_c = str(case_rows_c.loc[case_rows_c["student_id"] == sid, "ground_truth"].iloc[0])
        test_c = case_rows_c[case_rows_c["student_id"] == sid]
        tc_c = test_c["answer_counts"].iloc[0]
        if isinstance(tc_c, str):
            tc_c = ast.literal_eval(tc_c)
        q_c = _subtract(case_agg_c[cid], tc_c, gt_c)
        
        print(f"  {cid}/{sid}: gt_comm={gt_c} gt_boot={gt_b}")
        print(f"    case_agg_comm: {case_agg_c[cid]}")
        print(f"    case_agg_boot: {case_agg_b[cid]}")
        print(f"    tc_comm: {tc_c}")
        print(f"    tc_boot: {tc_b}")
        print(f"    q_comm: {q_c}")
        print(f"    q_boot: {q_b}")
        # Check if the run is even in usable_boot
        in_usable_boot = (cid, sid) in set(usable_boot)
        in_wrong_boot = bool(boot.loc[(boot["case_id"]==cid) & (boot["student_id"]==sid), "_wrong"].any())
        print(f"    in_usable_boot={in_usable_boot}, in_wrong_boot={in_wrong_boot}")
        if not in_usable_boot:
            # Check why not in usable
            nw_b = wrong_per_case_b.get(cid, 0)
            nr_b = n_runs_per_case_b.get(cid, 0)
            nw_c = wrong_per_case.get(cid, 0)
            nr_c = n_runs_per_case.get(cid, 0)
            print(f"    case {cid}: wrong_comm={nw_c} wrong_boot={nw_b}, runs_comm={nr_c} runs_boot={nr_b}")
            # Check if the run is wrong in boot
            boot_row = boot[(boot["case_id"]==cid) & (boot["student_id"]==sid)]
            if len(boot_row) > 0:
                print(f"    boot row: majority_correct={boot_row['majority_is_correct'].iloc[0]}, A={boot_row['A'].iloc[0]}")
            dsub_row = dsub[(dsub["case_id"]==cid) & (dsub["student_id"]==sid)]
            if len(dsub_row) > 0:
                print(f"    dsub row: majority_correct={dsub_row['majority_is_correct'].iloc[0]}, A={dsub_row['A'].iloc[0]}")
