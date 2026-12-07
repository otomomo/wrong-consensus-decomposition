#!/usr/bin/env python3
"""Merge per-cell FROZEN-bootstrap chunk files into one consolidated per-cell JSON.

The heavy frozen bootstrap is farmable across workers because each replicate b
uses an independent seed derived from (seed+1, b); chunks are order-independent.
This script:
  1. globs  <out-dir>/chunks/<cell_safe>/*.json
  2. concatenates their frozen_bootstrap.phis, sorted by b_start
  3. checks the union covers [0, B) exactly (no gaps / overlaps)
  4. recomputes summarize() over the full phis list
  5. writes <out-dir>/c2frozen_<cell_safe>_B<B>.json  (consumed by
     analysis/aggregate_fixed_frozen_c2.py unchanged)

Idempotent / resumable.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from c2_frozen_q_test import summarize  # type: ignore  # noqa

CELLS = [
    "gpt-4.1|aime|zero_shot",
    "gpt-4.1|gpqa_diamond|zero_shot",
    "gpt-4.1-mini|aime|zero_shot",
    "gpt-4.1-mini|gpqa_diamond|zero_shot",
    "gpt-4.1-mini|aime|chain_of_thought",
    "gpt-4.1-mini|gpqa_diamond|chain_of_thought",
    "gpt-4.1-nano|aime|zero_shot",
    "gpt-4.1-nano|gpqa_diamond|zero_shot",
]


def _safe(cell):
    return cell.replace("|", "_").replace("/", "_")


def merge_cell(out_dir, cell, B):
    safe = _safe(cell)
    files = sorted(glob.glob(os.path.join(out_dir, "chunks", safe, "*.json")))
    if not files:
        return None, "no chunk files"
    spans = []
    for f in files:
        o = json.load(open(f))
        fb = o["frozen_bootstrap"]
        spans.append((int(fb["b_start"]), int(fb["b_end"]),
                      fb["phis"], o["point_estimate"]))
    spans.sort(key=lambda s: s[0])
    # coverage check: union must equal [0, B)
    cov = 0
    prev_end = 0
    ok = True
    for (bs, be, _ph, _pe) in spans:
        if bs != prev_end:
            ok = False
            break
        cov += (be - bs)
        prev_end = be
    if not ok or cov != B:
        return None, ("coverage gap/overlap: %d spans, cov=%d, expected %d"
                      % (len(spans), cov, B))
    phis = []
    for (_bs, _be, ph, _pe) in spans:
        for x in ph:
            phis.append(np.nan if x is None else float(x))
    pe = spans[0][3]
    s = summarize(phis)
    out = {
        "schema_version": "1.1",
        "cell": cell,
        "null": "rival (LOO per-case preference)",
        "purpose": ("Genuine fixed-pipeline FROZEN-q bootstrap (merged %d "
                    "order-independent chunks; per-replicate seed=(seed+1,b))."
                    % len(spans)),
        "point_estimate": pe,
        "frozen_bootstrap": {
            **s,
            "B": len(phis),
            "B_total": B,
            "n_chunks": len(spans),
            "phis": [float(x) if np.isfinite(x) else None for x in phis],
        },
        "refit_bootstrap": "skipped",
        "diagnosis": {},
    }
    dst = os.path.join(out_dir, "c2frozen_%s_B%d.json" % (safe, B))
    with open(dst, "w") as f:
        json.dump(out, f, indent=2)
    return out, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="verify/c2_frozen_fixed")
    ap.add_argument("--B", type=int, default=500)
    args = ap.parse_args()

    all_ok = True
    for cell in CELLS:
        out, err = merge_cell(args.out_dir, cell, args.B)
        if out is None:
            all_ok = False
            print("MISSING/INCOMPLETE %s: %s" % (cell, err))
            continue
        fb = out["frozen_bootstrap"]
        print("OK  %-44s n=%d mean=%s sd=%s CI=[%s,%s]" % (
            cell, fb["B"], fb.get("mean"), fb.get("sd"),
            fb.get("lo_2.5"), fb.get("hi_97.5")))
    if not all_ok:
        sys.exit(2)
    print("\nAll cells merged. Next: python3 analysis/aggregate_fixed_frozen_c2.py "
          "--out-dir %s --B %d" % (args.out_dir, args.B))


if __name__ == "__main__":
    main()
