#!/usr/bin/env python3
"""Audit: unparseable / API-failed votes in the bridging (OpenAI API) data.

Question audited: the bridging AIME cells show much lower single-sample
accuracy (p) than the Ding GPT-4.1 AIME cells (0.049/0.037 vs 0.123/0.260).
Is that drop a parsing artifact (model output that fails to extract into a
numeric vote) or real model behavior?

This script counts, per JSONL file, the votes that failed to parse
(`_UNPARSEABLE_`), the votes that are API failures (`API_FAIL`), and the
per-row n_api_fail field. If the unparseable share is 0, the p drop is not
an extraction artifact.

Evidence contract: committed script -> committed JSON; no hand-typed numbers.

Usage:
  python3 analysis/bridging_unparseable_audit.py \
    --data-dir data/sampled/gpt41 \
    --output results/bridging_unparseable_audit.json
"""
import argparse
import json
import os
from collections import Counter

UNPARSEABLE = "_UNPARSEABLE_"
API_FAIL = "API_FAIL"


def audit_file(path: str) -> dict:
    n_runs = 0
    n_votes = 0
    n_unparseable = 0
    n_api_fail_votes = 0
    n_rows_api_fail_gt0 = 0
    vote_len_set = set()
    other_sentinels = Counter()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            n_runs += 1
            votes = d.get("votes", [])
            vote_len_set.add(len(votes))
            if int(d.get("n_api_fail", 0)) > 0:
                n_rows_api_fail_gt0 += 1
            for v in votes:
                n_votes += 1
                sv = str(v)
                if sv == UNPARSEABLE:
                    n_unparseable += 1
                elif sv == API_FAIL:
                    n_api_fail_votes += 1
                else:
                    try:
                        float(sv)
                    except ValueError:
                        if sv.isalpha() and len(sv) <= 2:
                            pass  # letter answer (GPQA)
                        else:
                            other_sentinels[sv] += 1
    return {
        "file": os.path.basename(path),
        "n_runs": n_runs,
        "n_votes": n_votes,
        "vote_lengths": sorted(vote_len_set),
        "n_unparseable": n_unparseable,
        "unparseable_share": n_unparseable / n_votes if n_votes else None,
        "n_api_fail_votes": n_api_fail_votes,
        "n_rows_with_api_fail": n_rows_api_fail_gt0,
        "other_non_numeric_votes": dict(other_sentinels.most_common(10)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/sampled/gpt41")
    ap.add_argument("--output",
                    default="results/bridging_unparseable_audit.json")
    ap.add_argument("--files", nargs="*", default=None,
                    help="subset of basenames (default: all .jsonl in data-dir)")
    args = ap.parse_args()

    if args.files:
        paths = [os.path.join(args.data_dir, f) for f in args.files]
    else:
        paths = sorted(os.path.join(args.data_dir, f)
                       for f in os.listdir(args.data_dir) if f.endswith(".jsonl"))

    cells = [audit_file(p) for p in paths]
    out = {
        "schema_version": "1.0",
        "generated_by": os.path.basename(__file__),
        "question": ("bridging AIME p drop vs Ding: parsing artifact or model "
                     "behavior? unparseable_share = 0 rules out the artifact"),
        "cells": cells,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    for c in cells:
        print(f"{c['file']}: votes={c['n_votes']} unparseable={c['n_unparseable']} "
              f"({(c['unparseable_share'] or 0):.4%}) api_fail_votes={c['n_api_fail_votes']}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
