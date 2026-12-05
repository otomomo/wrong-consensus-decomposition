#!/usr/bin/env python3
"""analysis/extract_gpt41_api.py — E1 bridging sampling via OpenAI API.

Purpose: collect gpt-4.1 / gpt-4.1-mini votes at K=32 to bridge the
K-sensitivity gap (tier3 data was sampled at K=50 via Ollama). The
prompt, parsing, option shuffle, AIME stratification, and output format
are parity-verified against extract_tier3.py (see verify/ for diff
artifact). Key protocol differences from tier3: K=32 (not 50), API
sampling (not Ollama), explicit top_p=1.0.

Designed to be handed to a collaborator who has an OpenAI API key; the
key is read from the OPENAI_API_KEY environment variable and never
appears in this file or any log.

Protocol (E1 prereg v2.2): R=4 runs/question, K=32 votes/run,
temperature 0.7, top_p 1.0, zero-shot, max_tokens 256, no stop.
Models: gpt-4.1-mini (default) / gpt-4.1 via --model.

Data: same question files as tier3 (GPQA-Diamond 198q, AIME 200q
stratified seed 42). MUST use repo-local data/tier3_static/ files —
re-downloading is forbidden (option shuffle seed depends on row order).
SHA256 printed to log for provenance.

Output: data/sampled/gpt41/gpt41_{model}_{bench}.jsonl, one line per
(question, run): {"idx", "run", "gt", "C", "options", "votes",
"n_valid"}; resumable at VOTE granularity (staging files in
data/sampled/gpt41/.staging/ preserve partial progress).

Safety features:
  - Per-vote checkpointing: crash mid-K-votes loses at most 1 vote,
    not all K.
  - Graceful shutdown (Ctrl+C / SIGTERM): finishes in-flight vote,
    saves checkpoint, exits cleanly.
  - API failures recorded as "_API_FAIL_" (distinct from
    "_UNPARSEABLE_"); summary warns if any present.
  - Exponential backoff with 429 Retry-After support.
  - Stable log filename (append mode): gpt41_{model}_{bench}.log

Usage:
  python3 analysis/extract_gpt41_api.py --bench gpqa --model gpt-4.1-mini
  python3 analysis/extract_gpt41_api.py --bench aime --model gpt-4.1 --limit 5  # smoke test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = REPO_ROOT / "data" / "sampled" / "gpt41"
STAGING_DIR = OUT_ROOT / ".staging"
LETTERS = "ABCDEFGHIJ"
API_FAIL = "_API_FAIL_"
UNPARSEABLE = "_UNPARSEABLE_"

BENCH = {
    "gpqa": {"repo": "Idavidrein/gpqa", "file": "gpqa_diamond.csv",
             "n": 198, "mode": "letter", "gated": True},
    "aime": {"repo": "di-zhang-fdu/AIME_1983_2024",
             "file": "AIME_Dataset_1983_2024.csv", "n": 200,
             "mode": "number"},
}

_shutdown_requested = False


def _signal_handler(signum, frame):  # noqa: ARG001
    global _shutdown_requested
    _shutdown_requested = True
    sys.stderr.write("\n[SHUTDOWN] Signal received, finishing in-flight "
                     "vote and saving checkpoint...\n")


def load_questions(bench, cache, log):
    cfg = BENCH[bench]
    local = REPO_ROOT / "data" / "tier3_static" / cfg["file"]
    if not local.exists():
        sys.exit(
            f"FATAL: {local} not found.\n"
            f"Fresh download is FORBIDDEN (option shuffle seed depends on "
            f"CSV row order; a re-downloaded file may have different "
            f"ordering, silently corrupting all option mappings).\n"
            f"Restore the original file from repo archive or colleague.")
    p = str(local)
    log(f"{bench}: using local file {p} (no network)")
    rows = []
    actual_path = Path(p)
    if str(p).endswith(".csv") and cfg["mode"] == "letter":
        import csv as _csv
        with open(p, newline="") as fh:
            recs = list(_csv.DictReader(fh))
        log(f"{bench}: {len(recs)} CSV rows (gpqa-diamond) from {p}")
        for i, rec in enumerate(recs):
            correct = str(rec["Correct Answer"]).strip()
            wrongs = [str(rec[f"Incorrect Answer {j}"]).strip()
                      for j in (1, 2, 3)]
            opts = [correct] + wrongs
            rnd = random.Random(1000 + i)
            rnd.shuffle(opts)
            rows.append({"q": str(rec["Question"]), "options": opts,
                         "gt": correct, "C": len(opts)})
        return rows, actual_path
    if str(p).endswith(".csv"):
        import csv as _csv
        with open(p, newline="") as fh:
            recs = list(_csv.DictReader(fh))
        n = cfg["n"]
        if len(recs) > n:
            by_year = {}
            for rec in recs:
                by_year.setdefault(rec["Year"][:3] + "0s", []).append(rec)
            rnd = random.Random(42)
            picked = []
            per = max(1, n // len(by_year))
            for decade in sorted(by_year):
                pool = by_year[decade]
                picked += rnd.sample(pool, min(per, len(pool)))
            picked = picked[:n]
        else:
            picked = recs
        log(f"{bench}: {len(picked)}/{len(recs)} CSV rows (stratified) from {p}")
        for rec in picked:
            ans = rec["Answer"].strip().replace(",", "")
            rows.append({"q": rec["Question"], "options": [],
                         "gt": ans, "C": None})
        return rows, actual_path
    import pyarrow.parquet as pq
    t = pq.read_table(p)
    n = cfg["n"]
    idxs = list(range(t.num_rows))
    if t.num_rows > n:
        idxs = sorted(random.Random(42).sample(range(t.num_rows), n))
    for i in idxs:
        if cfg["mode"] == "letter":
            correct = str(t.column("Correct Answer").take([i])[0].as_py())
            wrongs = [str(t.column(f"Incorrect Answer {j}").take([i])[0].as_py())
                      for j in (1, 2, 3)]
            opts = [correct] + wrongs
            rnd = random.Random(1000 + i)
            rnd.shuffle(opts)
            rows.append({"q": str(t.column("Question").take([i])[0].as_py()),
                         "options": opts, "gt": correct, "C": len(opts)})
    log(f"{bench}: {len(rows)} questions from {p}")
    return rows, actual_path


def build_prompt(row):
    if row["options"]:
        opt_txt = "\n".join(f"{LETTERS[i]}. {o}" for i, o in
                            enumerate(row["options"]))
        return (f"Question: {row['q']}\nOptions:\n{opt_txt}\n\n"
                f"Answer with ONLY the letter of the correct option. "
                f"Do not explain.")
    return (f"Question: {row['q']}\n\n"
            f"Answer with ONLY the final numeric value. Do not explain.")


def parse_answer(text, row):
    t = text.strip()
    if row["options"]:
        m = re.search(r"(?:answer|option|choice)\s*(?:is|:)?\s*([A-Ja-j])", t,
                      re.IGNORECASE)
        if m:
            i = LETTERS.index(m.group(1).upper())
            return row["options"][i] if i < len(row["options"]) else UNPARSEABLE
        ls = re.findall(r"\b([A-Ja-j])\b", t)
        if ls:
            i = LETTERS.index(ls[-1].upper())
            return row["options"][i] if i < len(row["options"]) else UNPARSEABLE
        return UNPARSEABLE
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", t)
    if not nums:
        return UNPARSEABLE
    return nums[-1].replace(",", "")


def norm_num(s):
    try:
        return float(str(s).replace(",", ""))
    except ValueError:
        return None


def sample_once(row, model, api_key, temperature, log, url,
                vote_label="", snapshot_log=None):
    """Single API call with exponential backoff. Returns (answer, served_model)
    where answer is answer string / API_FAIL / UNPARSEABLE, and served_model
    is the data["model"] field (authoritative serving snapshot record)."""
    import requests
    payload = {"model": model,
               "messages": [{"role": "user",
                             "content": build_prompt(row)}],
               "temperature": temperature, "top_p": 1.0, "max_tokens": 256}
    headers = {"Authorization": f"Bearer {api_key}"}
    max_retries = 5
    for attempt in range(max_retries):
        if _shutdown_requested:
            return API_FAIL, None
        try:
            r = requests.post(f"{url}/chat/completions", json=payload,
                              headers=headers, timeout=300)
            if r.status_code == 429:
                retry_after = r.headers.get("Retry-After", "10")
                wait = min(int(retry_after) + attempt * 5, 120)
                log(f"429 rate-limit {vote_label}; waiting {wait}s "
                    f"(attempt {attempt+1}/{max_retries})")
                time.sleep(wait)
                continue
            r.raise_for_status()
            data = r.json()
            served = data.get("model", model)
            if snapshot_log is not None:
                snapshot_log.append(served)
            ans = parse_answer(data["choices"][0]["message"]["content"],
                               row)
            if not row["options"] and ans not in (UNPARSEABLE, API_FAIL):
                v = norm_num(ans)
                g = norm_num(row["gt"])
                if v is not None and g is not None and v == g:
                    ans = row["gt"]
            return ans, served
        except requests.exceptions.Timeout:
            wait = min(2 ** (attempt + 1), 60)
            log(f"timeout {vote_label}; retry in {wait}s "
                f"(attempt {attempt+1}/{max_retries})")
            time.sleep(wait)
        except requests.exceptions.ConnectionError as e:
            wait = min(2 ** (attempt + 1), 60)
            log(f"connection error {vote_label}: {e}; retry in {wait}s "
                f"(attempt {attempt+1}/{max_retries})")
            time.sleep(wait)
        except Exception as e:  # noqa: BLE001
            wait = min(2 ** (attempt + 1), 60)
            log(f"API error {vote_label} (attempt {attempt+1}/{max_retries}): {e}")
            time.sleep(wait)
    log(f"API FAIL {vote_label}: all {max_retries} retries exhausted")
    return API_FAIL, None


def _staging_path(idx, run):
    return STAGING_DIR / f"{idx:04d}_{run:02d}.json"


def _save_staging(idx, run, votes, snapshots=None):
    """Atomic write: write to tmp file then rename (crash-safe)."""
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    final = _staging_path(idx, run)
    tmp = final.with_suffix(".tmp")
    payload = {"idx": idx, "run": run, "votes": votes}
    if snapshots:
        payload["snapshots"] = snapshots
    with open(tmp, "w") as f:
        json.dump(payload, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.rename(final)


def _load_staging(idx, run):
    """Returns (votes, snapshots) tuple. snapshots may be empty list."""
    p = _staging_path(idx, run)
    if p.exists():
        with open(p) as f:
            data = json.load(f)
        return data["votes"], data.get("snapshots", [])
    return None, []


def _clear_staging(idx, run):
    p = _staging_path(idx, run)
    if p.exists():
        p.unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", required=True, choices=list(BENCH))
    ap.add_argument("--model", default="gpt-4.1-mini")
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--api-base",
                    default="https://api.openai.com/v1")
    ap.add_argument("--limit", type=int, default=0,
                    help="max questions to process (0=all; for smoke test)")
    ap.add_argument("--dry-run", action="store_true",
                    help="load questions and print summary, no API calls")
    args = ap.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key and not args.dry_run:
        sys.exit("set OPENAI_API_KEY env var")

    logdir = REPO_ROOT / "data" / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    import logging
    log_name = f"gpt41_{args.model}_{args.bench}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(logdir / log_name, mode="a"),
                  logging.StreamHandler()])
    log = logging.getLogger().info

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    cache = REPO_ROOT / "data" / "tier3_dl"
    questions, qfile_path = load_questions(args.bench, cache, log)

    if args.limit > 0:
        questions = questions[:args.limit]
        log(f"LIMIT: processing only first {len(questions)} questions")

    qhash = hashlib.sha256(qfile_path.read_bytes()).hexdigest()[:16]
    total_runs = len(questions) * args.runs
    total_votes = total_runs * args.k
    log(f"=== PROVENANCE ===")
    log(f"question file: {qfile_path}")
    log(f"sha256[0:16]={qhash}")
    log(f"model={args.model}; T={args.temperature}; top_p=1.0; "
        f"K={args.k}; R={args.runs}; workers={args.workers}; "
        f"api_base={args.api_base}")
    log(f"stop=None (matches Tier-3: Ollama num_predict=256, no stop set)")
    log(f"expected: {len(questions)} questions x {args.runs} runs = "
        f"{total_runs} records; {total_votes} total API calls")
    log(f"========================================")

    if args.dry_run:
        log("DRY RUN: question loading OK, no API calls made.")
        log(f"First question: {questions[0]['q'][:80]}...")
        return

    out_path = OUT_ROOT / f"gpt41_{args.model.replace('/', '_')}_{args.bench}.jsonl"
    done = set()
    if out_path.exists():
        with open(out_path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    done.add((r["idx"], r["run"]))
                except json.JSONDecodeError:
                    log(f"WARNING: malformed line in output, skipping: {line[:50]}")
    log(f"{args.bench}/{args.model}: {len(done)} (q,run) pairs already done")

    jobs = [(qi, r) for qi in range(len(questions))
            for r in range(args.runs) if (qi, r) not in done]

    # recover partial staging files
    recovered = 0
    for qi, r in jobs:
        partial, snaps = _load_staging(qi, r)
        if partial is None:
            continue
        if len(partial) > args.k:
            sys.exit(f"FATAL: staging q={qi},run={r} has {len(partial)} votes "
                     f"> K={args.k} — parameter drift. Resume with same --k as the staged run.")
        n_api_fail = sum(1 for v in partial if v == API_FAIL)
        if n_api_fail:
            partial = [v for v in partial if v != API_FAIL]
            log(f"q={qi},run={r}: {n_api_fail} API-fail votes in staging "
                f"dropped, will re-attempt")
        if len(partial) >= args.k:
            q = questions[qi]
            valid = sum(1 for v in partial if v != UNPARSEABLE)
            rec = {"idx": qi, "run": r, "gt": q["gt"], "C": q["C"],
                   "options": q["options"], "votes": partial,
                   "n_valid": valid, "n_api_fail": 0}
            if snaps:
                unique_snaps = list(dict.fromkeys(snaps))
                rec["served_model"] = unique_snaps[0] if len(unique_snaps) == 1 \
                    else unique_snaps
            with open(out_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            _clear_staging(qi, r)
            done.add((qi, r))
            recovered += 1
        else:
            if n_api_fail:
                _save_staging(qi, r, partial, snaps)
            recovered += 1
    jobs = [(qi, r) for qi, r in jobs if (qi, r) not in done]
    if recovered:
        n_partial = sum(1 for qi, r in jobs
                        if _load_staging(qi, r)[0] is not None)
        log(f"RECOVERED {recovered} staging records "
            f"({n_partial} partial will be topped up)")

    log(f"REMAINING: {len(jobs)} (q,run) pairs to process "
        f"({len(jobs) * args.k} API calls)")

    if not jobs:
        log("Nothing to do. All records already complete.")
        _print_summary(out_path, log)
        return

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    def work(job):
        qi, r = job
        q = questions[qi]
        partial, prev_snaps = _load_staging(qi, r)
        if partial is None:
            partial = []
            snapshots = []
        else:
            if len(partial) > args.k:
                sys.exit(f"FATAL: staging q={qi},run={r} has {len(partial)} votes "
                         f"> K={args.k} — parameter drift. Resume with same --k.")
            n_dropped = sum(1 for v in partial if v == API_FAIL)
            if n_dropped:
                partial = [v for v in partial if v != API_FAIL]
                log(f"q={qi},run={r}: dropped {n_dropped} API-fail votes "
                    f"from staging, will re-attempt")
            snapshots = list(prev_snaps)
        start_vote = len(partial)
        for vi in range(start_vote, args.k):
            if _shutdown_requested:
                _save_staging(qi, r, partial, snapshots)
                return None
            label = f"[q={qi},run={r},vote={vi+1}/{args.k}]"
            ans, served = sample_once(q, args.model, api_key,
                                      args.temperature, log, args.api_base,
                                      vote_label=label, snapshot_log=snapshots)
            if ans == API_FAIL:
                _save_staging(qi, r, partial, snapshots)
                log(f"q={qi},run={r}: vote {vi+1} API-fail, "
                    f"stopping run (will resume on re-run)")
                return None
            partial.append(ans)
            _save_staging(qi, r, partial, snapshots)
        valid = sum(1 for v in partial if v != UNPARSEABLE)
        rec = {"idx": qi, "run": r, "gt": q["gt"], "C": q["C"],
               "options": q["options"], "votes": partial,
               "n_valid": valid, "n_api_fail": 0}
        if snapshots:
            unique_snaps = list(dict.fromkeys(snapshots))
            rec["served_model"] = unique_snaps[0] if len(unique_snaps) == 1 \
                else unique_snaps
        return rec

    t0 = time.time()
    completed = 0
    interrupted = 0
    errors = 0
    from concurrent.futures import as_completed
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_to_job = {pool.submit(work, j): j for j in jobs}
        done_count = 0
        for future in as_completed(future_to_job):
            job = future_to_job[future]
            try:
                rec = future.result()
            except Exception as e:  # noqa: BLE001
                log(f"WORKER ERROR on {job}: {e}")
                rec = None
                errors += 1
            done_count += 1
            if rec is not None:
                with open(out_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                _clear_staging(job[0], job[1])
                completed += 1
            else:
                interrupted += 1
            if done_count % 10 == 0 or done_count == len(jobs):
                elapsed = time.time() - t0
                rate = done_count / max(elapsed, 1)
                eta = (len(jobs) - done_count) / max(rate, 0.01)
                log(f"PROGRESS {done_count}/{len(jobs)} runs | "
                    f"{elapsed:.0f}s elapsed | ETA {eta:.0f}s")
    log(f"DONE: {completed} records written, {interrupted} interrupted "
        f"(staged for resume), {errors} worker errors")
    log(f"Elapsed: {time.time()-t0:.0f}s")
    _print_summary(out_path, log)


def _print_summary(out_path, log):
    """Print final statistics from the output file."""
    total_lines = 0
    total_valid = 0
    total_unparseable = 0
    total_api_fail = 0
    if out_path.exists():
        with open(out_path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    total_lines += 1
                    total_valid += r.get("n_valid", 0)
                    votes = r.get("votes", [])
                    total_unparseable += sum(
                        1 for v in votes if v == UNPARSEABLE)
                    total_api_fail += r.get("n_api_fail", 0)
                except json.JSONDecodeError:
                    pass
    log("=== SUMMARY ===")
    log(f"total records in output: {total_lines}")
    log(f"total valid votes: {total_valid}")
    log(f"total unparseable: {total_unparseable}")
    log(f"of which API failures: {total_api_fail}")
    if total_api_fail > 0:
        log(f"NOTE: {total_api_fail} records had API-fail votes "
            f"(re-attempted on resume, not in final output).")
    if total_lines == 0:
        log("NOTE: output file is empty or missing.")
    log("=== END ===")


if __name__ == "__main__":
    main()
