#!/usr/bin/env python3
"""Night-run armB (ZS, T=1.0) descriptive stats — INTERIM evidence.

Scope (step 2): a self-contained descriptive summary of gemma4:26b zero-shot
single-sample behavior on AIME-200. NOT a mechanism claim. Feeds the
RESULTS_SUMMARY interim section, not the frozen mechanism section.

Conventions (match the core instrument):
  - p (rule 17) = single-sample accuracy = correct / n_valid (parsed votes
    only; truncated + unparseable excluded from the denominator).
  - plurality = most common parsed answer; ties broken by smallest value
    (deterministic analog of rule-19 np.argmax smallest-index for open answers).
  - truncated votes are NOT correct (conservative) and excluded from n_valid.

Reads the (idx,run)-granular JSONL; emits a committed evidence JSON.
No tally subsample draw here, so rule-19a (sampling convention) is not engaged.
"""
import argparse
import json
import statistics
from collections import Counter, defaultdict

_SENTINEL = ("__TRUNCATED__", "__UNPARSEABLE__")


def _pair_stats(rec: dict) -> dict:
    votes = rec["votes"]
    gt = rec["gt"]
    n_valid = int(rec["n_valid"])
    n_trunc = int(rec["n_truncated"])
    n_infra = int(rec["n_infra_fail"])

    parsed = [v for v in votes if v not in _SENTINEL]
    correct = sum(1 for v in parsed if v == gt)
    p_pair = (correct / n_valid) if n_valid > 0 else float("nan")

    plurality = None
    plurality_count = 0
    plurality_share = float("nan")
    plurality_correct = False
    if parsed:
        cnt = Counter(parsed)
        plurality = min(cnt.items(), key=lambda kv: (-kv[1], str(kv[0])))[0]
        plurality_count = int(cnt[plurality])
        plurality_share = (plurality_count / n_valid) if n_valid > 0 else float("nan")
        plurality_correct = (plurality == gt)

    return {
        "idx": rec["idx"], "run": rec["run"],
        "n_valid": n_valid, "n_trunc": n_trunc, "n_infra": n_infra,
        "correct": correct, "p_pair": p_pair,
        "plurality": plurality, "plurality_count": plurality_count,
        "plurality_share": plurality_share, "plurality_correct": plurality_correct,
    }


def _finite(xs):
    return [x for x in xs if x == x]  # drop NaN


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="armB (idx,run)-granular JSONL")
    ap.add_argument("--out", required=True, help="committed evidence JSON output")
    ap.add_argument("--model", default="gemma4:26b")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--bench", default="aime200")
    a = ap.parse_args()

    pairs = []
    with open(a.input) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            pairs.append(_pair_stats(json.loads(line)))

    n_pairs = len(pairs)
    n_q = len({p["idx"] for p in pairs})
    n_runs = len({p["run"] for p in pairs})

    total_valid = sum(p["n_valid"] for p in pairs)
    total_trunc = sum(p["n_trunc"] for p in pairs)
    total_infra = sum(p["n_infra"] for p in pairs)
    total_votes = total_valid + total_trunc + total_infra
    total_correct = sum(p["correct"] for p in pairs)

    p_overall = (total_correct / total_valid) if total_valid else float("nan")
    n_plur_correct = sum(1 for p in pairs if p["plurality_correct"])
    plur_acc = (n_plur_correct / n_pairs) if n_pairs else float("nan")

    shares = _finite([p["plurality_share"] for p in pairs])
    mean_plur_share = statistics.fmean(shares) if shares else float("nan")

    pv = _finite([p["p_pair"] for p in pairs])
    p_dist = {
        "mean": statistics.fmean(pv) if pv else None,
        "stdev": statistics.pstdev(pv) if len(pv) > 1 else 0.0,
        "min": min(pv) if pv else None,
        "max": max(pv) if pv else None,
        "frac_zero": (sum(1 for x in pv if x == 0) / len(pv)) if pv else None,
        "frac_perfect": (sum(1 for x in pv if x == 1) / len(pv)) if pv else None,
    }

    # H3: per-question, across runs — is there meaningful run-to-run variance?
    byq = defaultdict(list)
    for p in pairs:
        byq[p["idx"]].append(p["p_pair"])
    spreads = []
    for _q, ps in byq.items():
        ps = _finite(ps)
        if len(ps) >= 2:
            spreads.append(max(ps) - min(ps))
    h3 = {
        "n_questions": len(byq),
        "runs_per_q": n_runs,
        "mean_within_range": statistics.fmean(spreads) if spreads else None,
        "max_within_range": max(spreads) if spreads else None,
        "frac_q_all_agree": (sum(1 for s in spreads if s == 0) / len(spreads)) if spreads else None,
    }

    out = {
        "provenance": {
            "arm": "B", "model": a.model, "temperature": a.temperature,
            "prompt": "zero-shot", "bench": a.bench, "k": 50,
            "source": a.input,
            "note": "INTERIM, K-thinned, CoT arm pending; feeds interim section, NOT the frozen mechanism section",
        },
        "n_pairs": n_pairs, "n_questions": n_q, "runs_per_q": n_runs,
        "totals": {
            "n_votes": total_votes, "n_valid": total_valid,
            "n_trunc": total_trunc, "n_infra": total_infra,
            "n_correct": total_correct,
            "trunc_rate": (total_trunc / total_votes) if total_votes else None,
        },
        "p_overall_single_sample": p_overall,
        "plurality_consensus_accuracy": plur_acc,
        "mean_plurality_share_raw_agreement": mean_plur_share,
        "gap_consensus_minus_single": (plur_acc - p_overall),
        "per_pair_p_distribution": p_dist,
        "h3_four_run_structure": h3,
    }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
