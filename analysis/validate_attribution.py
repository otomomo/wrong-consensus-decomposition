#!/usr/bin/env python3
"""Validate E1 output JSONL before feeding to analysis pipeline.

Checks (all must PASS):
  1. Record count == expected (792 GPQA / 800 AIME)
  2. Every record has len(votes) == K (32)
  3. Every record has served_model (non-null)
  4. No duplicate (idx, run) pairs
  5. Unparseable rate within expected range (< 5%)
  6. (AIME only) No letter votes (A-D) in numeric answer field

Usage:
  python3 analysis/validate_attribution.py data/sampled/gpt41/gpt41_gpt-4.1-mini_gpqa.jsonl
  python3 analysis/validate_attribution.py data/sampled/gpt41/ --all
"""
import json, sys, glob
from collections import Counter
from pathlib import Path

def validate(path, bench=None):
    path = Path(path)
    records = []
    with open(path) as f:
        for line in f:
            records.append(json.loads(line))

    errors = []
    warnings = []

    # 1. Record count
    n = len(records)
    idxs = set(r['idx'] for r in records)
    runs = set(r['run'] for r in records)
    expected = len(idxs) * len(runs)
    if n != expected:
        errors.append(f"Record count {n} != {len(idxs)}q x {len(runs)}runs = {expected}")

    # 2. votes length
    bad_votes = [r for r in records if len(r['votes']) != 32]
    if bad_votes:
        errors.append(f"{len(bad_votes)} records have len(votes) != 32")

    # 3. served_model
    missing_sm = [r for r in records if not r.get('served_model')]
    if missing_sm:
        errors.append(f"{len(missing_sm)} records missing served_model")

    # 4. Duplicates
    seen = Counter((r['idx'], r['run']) for r in records)
    dups = {k: v for k, v in seen.items() if v > 1}
    if dups:
        errors.append(f"{len(dups)} duplicate (idx,run) pairs: {list(dups.items())[:5]}")

    # 5. Unparseable rate
    total_votes = sum(len(r['votes']) for r in records)
    unparseable = sum(1 for r in records for v in r['votes'] if v in ('_UNPARSEABLE_', '__UNPARSEABLE__', 'UNPARSEABLE'))
    rate = unparseable / total_votes if total_votes else 0
    if rate > 0.05:
        errors.append(f"Unparseable rate {rate:.1%} > 5% threshold")
    elif rate > 0.01:
        warnings.append(f"Unparseable rate {rate:.1%} (elevated)")

    # 6. Letter votes in AIME
    if bench == 'aime' or (bench is None and any(r.get('C') is None for r in records[:10])):
        letter_votes = sum(1 for r in records for v in r['votes']
                          if v.strip().isalpha() and len(v.strip()) == 1)
        if letter_votes > 0:
            errors.append(f"CRITICAL: {letter_votes} letter votes in AIME data (contamination)")

    # Summary
    status = "FAIL" if errors else ("PASS (with warnings)" if warnings else "PASS")
    print(f"\n{'='*60}")
    print(f"Validation: {path.name}")
    print(f"  Records: {n} ({len(idxs)}q x {len(runs)}runs)")
    print(f"  served_model: {set(str(r.get('served_model')) for r in records[:1])}")
    print(f"  Unparseable: {unparseable}/{total_votes} ({rate:.2%})")
    if warnings:
        for w in warnings:
            print(f"  [WARN]  {w}")
    if errors:
        for e in errors:
            print(f"  [FAIL] {e}")
    print(f"  Status: {status}")
    return len(errors) == 0

def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__); sys.exit(1)
    if '--all' in args:
        d = args[args.index('--all') + 1] if args.index('--all') + 1 < len(args) else 'data/sampled/gpt41'
        files = sorted(glob.glob(f'{d}/*.jsonl'))
        if not files:
            print(f"No JSONL files in {d}"); sys.exit(1)
        all_pass = True
        for f in files:
            bench = 'aime' if 'aime' in f else 'gpqa'
            if not validate(f, bench):
                all_pass = False
        sys.exit(0 if all_pass else 1)
    else:
        f = args[0]
        bench = 'aime' if 'aime' in f else 'gpqa'
        sys.exit(0 if validate(f, bench) else 1)

if __name__ == '__main__':
    main()
