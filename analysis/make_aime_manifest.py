#!/usr/bin/env python3
"""Generate the canonical AIME-200 question manifest for the night-run.

Why this exists
---------------
extract_tier3.load_questions (the AUTHORITATIVE selection) builds the 200
AIME problems by decade-stratified sampling with a SINGLE shared
random.Random(42) whose .sample() calls consume RNG state cumulatively across
decade pools. Re-deriving that selection in a second script is fragile to any
difference in decade pools / pool sizes / CSV row order (random.sample is
iteration-order-sensitive).

This script calls the authoritative function directly (imported, not copied),
dumps idx -> {q, gt, year} to a manifest, and then VERIFIES that the manifest's
(idx -> gt) sequence exactly matches the existing Arm A tier3 AIME JSONL
(ground truth from the run that actually produced the published numbers).

If verification fails, we must NOT ship the manifest (it would mean the CSV or
function changed since the original run).

Outputs:
  data/benchmarks/aime200_manifest.json
    {"bench": "aime", "n": 200,
     "questions": [{"idx": int, "q": str, "gt": str, "year": str}, ...],
     "qhash": "<md5 of canonical (idx|q|gt) sequence>"}

Usage:
  python3 analysis/make_aime_manifest.py
  python3 analysis/make_aime_manifest.py --check   # verify only, no write
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "analysis"))

CSV_PATH = REPO_ROOT / "data" / "benchmarks" / "AIME_Dataset_1983_2024.csv"
TIER3_JSONL = REPO_ROOT / "data" / "sampled" / "tier3" / "tier3_gemma4_26b_aime.jsonl"
MANIFEST_PATH = REPO_ROOT / "data" / "benchmarks" / "aime200_manifest.json"


def build_questions():
    """Call the AUTHORITATIVE selection (import, do not copy)."""
    import extract_tier3  # noqa: E402  (source of truth)
    rows = extract_tier3.load_questions(
        "aime", REPO_ROOT / "data" / "tier3_dl", lambda m: print("[load]", m)
    )
    # load_questions for aime returns rows: {"q", "options" (empty), "gt", "C"}
    # year is not in the row; recover it from the CSV by exact (q) match
    year_by_q = {}
    with open(CSV_PATH) as f:
        for rec in csv.DictReader(f):
            year_by_q[rec["Question"]] = rec["Year"]
    questions = []
    for i, r in enumerate(rows):
        questions.append({
            "idx": i,
            "q": r["q"],
            "gt": r["gt"],
            "year": year_by_q.get(r["q"], ""),
        })
    return questions


def qhash(questions) -> str:
    h = hashlib.md5()
    for q in questions:
        h.update(f"{q['idx']}|{q['q']}|{q['gt']}\n".encode())
    return h.hexdigest()


def tier3_gt_sequence():
    """Ground-truth idx->gt from the run that produced the published numbers."""
    gt = {}
    for line in open(TIER3_JSONL):
        d = json.loads(line)
        gt[d["idx"]] = d["gt"]
    return [gt[i] for i in range(max(gt) + 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="verify manifest vs tier3 JSONL; do not write")
    args = ap.parse_args()

    questions = build_questions()
    print(f"[manifest] {len(questions)} questions built via extract_tier3.load_questions")
    print(f"[manifest] qhash={qhash(questions)}")

    # Parity check against the ground-truth run
    gt_t3 = tier3_gt_sequence()
    gt_mine = [q["gt"] for q in questions]
    n = min(len(gt_t3), len(gt_mine))
    mism = [i for i in range(n) if gt_t3[i] != gt_mine[i]]
    print(f"[parity] tier3 JSONL has {len(gt_t3)} idx; manifest has {len(gt_mine)}")
    if len(gt_t3) != len(gt_mine):
        print("[parity] FATAL: question count differs from tier3 JSONL")
        sys.exit(1)
    if mism:
        print(f"[parity] FATAL: {len(mism)}/{n} (idx->gt) mismatches; first: "
              f"{[(i, gt_t3[i], gt_mine[i]) for i in mism[:5]]}")
        print("[parity] The selection no longer reproduces the original run. "
              "Do NOT ship this manifest.")
        sys.exit(1)
    print("[parity] PASS: manifest (idx->gt) == tier3 AIME JSONL (idx->gt) for all 200")

    if args.check:
        return

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    out = {"bench": "aime", "n": len(questions), "questions": questions,
           "qhash": qhash(questions),
           "source": "extract_tier3.load_questions (authoritative)",
           "verified_against": str(TIER3_JSONL.name)}
    MANIFEST_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[manifest] wrote {MANIFEST_PATH} ({MANIFEST_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
