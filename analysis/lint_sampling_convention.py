#!/usr/bin/env python3
"""Lint: docstring-vs-code agreement on the replacement model of a subsample draw.

Catches the bug class that produced the C6/E1 Branch-B deviation: a function that
subsamples a per-run tally uses one sampling model in code (e.g. multinomial /
with-replacement) while its docstring asserts a different model (e.g.
without-replacement / hypergeometric) WITHOUT disclosing the mismatch. A
disclosed deviation (docstring names the code's model AND flags the deviation)
passes.

In-scope function (all required, detected via AST so docstring words do not leak):
  (1) an actual replacement-draw CALL:
        multinomial(...)                      -> WITH
        choice(..., replace=True)             -> WITH
        choice(..., replace=False)            -> WITHOUT
        hypergeometric(...)                   -> WITHOUT
  (2) a tally identifier in the body:  counts | tally
  (3) a subsample-size identifier:     K_prime | k_prime | size

Rule per in-scope function:
  code model = WITH / WITHOUT from the actual draw call(s) above (a function that
  mixes both models is flagged AMBIGUOUS).
  doc model  = WITH    if docstring has `multinomial` | `with replacement` | `i.i.d.` | `iid`
               WITHOUT if docstring has `without replacement` | `hypergeometric`
  PASS iff the docstring names the code's model family (naming both = disclosed
  deviation = PASS). FAIL if the docstring asserts only the opposite model, or is
  absent. Intentionally narrow: it fires only where a load-bearing subsampling
  convention is documented and the code/doc can disagree.

Usage:
  python analysis/lint_sampling_convention.py [--dir analysis]
Exit 0 = clean; exit 1 = >=1 mismatch (each printed).
"""
from __future__ import annotations

import argparse
import ast
import glob
import os
import re
import sys

WITH_PAT = re.compile(r"\bmultinomial\b|with[- ]replacement|\bi\.i\.d\.\b|\biid\b", re.I)
WITHOUT_PAT = re.compile(r"without[- ]replacement|\bhypergeometric\b", re.I)
TALLY_IDS = {"counts", "tally"}
SIZE_IDS = {"K_prime", "k_prime", "size"}


def _function_source(source: str, node: ast.FunctionDef) -> str:
    lines = source.splitlines(keepends=True)
    start = node.lineno - 1
    end = node.end_lineno if hasattr(node, "end_lineno") else start
    return "".join(lines[start:end])


def _draw_models(node: ast.FunctionDef) -> set:
    """Models ({'WITH','WITHOUT'}) from ACTUAL draw calls in the function body.

    Docstring is an Expr statement and is skipped by Call detection, so the word
    'hypergeometric' in a docstring never counts as a code draw."""
    models = set()
    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        f = sub.func
        name = f.attr if isinstance(f, ast.Attribute) else (
            f.id if isinstance(f, ast.Name) else None)
        if name is None:
            continue
        if name == "multinomial":
            models.add("WITH")
        elif name == "hypergeometric":
            models.add("WITHOUT")
        elif name == "choice":
            for kw in sub.keywords:
                if kw.arg == "replace" and isinstance(kw.value, ast.Constant):
                    models.add("WITHOUT" if kw.value.value is False else "WITH")
    return models


def _identifiers(node: ast.FunctionDef) -> set:
    ids = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            ids.add(sub.id)
        elif isinstance(sub, ast.keyword) and sub.arg:
            ids.add(sub.arg)
    return ids


def check_file(path: str):
    """Return (in_scope_count, failures)."""
    with open(path) as f:
        source = f.read()
    try:
        tree = ast.parse(source)
    except SyntaxError as e:  # noqa: BLE001
        return 0, [f"  SYNTAX ERROR: {e}"]

    in_scope = 0
    failures = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        models = _draw_models(node)
        if not models:
            continue
        ids = _identifiers(node)
        if not (ids & TALLY_IDS) or not (ids & SIZE_IDS):
            continue
        in_scope += 1

        code_with = "WITH" in models
        code_without = "WITHOUT" in models
        doc = ast.get_docstring(node) or ""
        doc_with = bool(WITH_PAT.search(doc))
        doc_without = bool(WITHOUT_PAT.search(doc))

        label = f"{path}:{node.lineno} {node.name}()"
        if code_with and code_without:
            failures.append(f"  AMBIGUOUS (both with- and without-replacement draws): {label}")
            continue
        if code_with and not doc_with:
            failures.append(
                f"  MISMATCH: code=multinomial/with-replacement but docstring does not "
                f"name that model (asserts only without-replacement/hypergeometric, or "
                f"is empty): {label}")
        elif code_without and not doc_without:
            failures.append(
                f"  MISMATCH: code=without-replacement/hypergeometric but docstring "
                f"does not name that model (asserts only multinomial/with-replacement, "
                f"or is empty): {label}")
    return in_scope, failures


def check_cache_key(path: str, source: str, tree: ast.Module) -> list:
    """Detect single-key cache lookups that risk student_id collision.

    Bug class (C6 upexcl first version): parsed_cache[sid] where sid is
    student_id alone — but the same student_id is reused across cases within
    a cell, so a later case retrieves an earlier case's answer_counts.
    Correct: parsed_cache[(case_id, student_id)].

    Detection: any Subscript where:
      - the value (object) name contains 'cache' (e.g. parsed_cache, answer_cache)
      - the slice is a single Name (NOT a Tuple)
      - the Name looks like a student/run identifier (sid, student_id, rid, run_id)
    A Tuple slice (cid, sid) passes.

    This is intentionally narrow: it only fires on dictionary-style lookups
    into objects whose name contains 'cache'.
    """
    CACHE_OBJ = re.compile(r"cache", re.I)
    SID_NAMES = {"sid", "student_id", "rid", "run_id", "sample_id"}
    failures = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Subscript):
            continue
        v = node.value
        if not isinstance(v, ast.Name) or not CACHE_OBJ.search(v.id):
            continue
        sl = node.slice
        if isinstance(sl, ast.Tuple):
            continue
        if not isinstance(sl, ast.Name):
            continue
        if sl.id not in SID_NAMES:
            continue
        failures.append(
            f"  SINGLE-KEY CACHE: {path}:{node.lineno} "
            f"{v.id}[{sl.id}] — likely student_id alone (collision risk across cases). "
            f"Use (case_id, student_id) tuple key."
        )
    return failures


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="analysis",
                    help="directory of analysis scripts to lint (default: analysis)")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "*.py")))
    total_in_scope = 0
    all_failures = []
    for fp in files:
        with open(fp) as f:
            source = f.read()
        try:
            tree = ast.parse(source)
        except SyntaxError as e:  # noqa: BLE001
            all_failures.append(f"  SYNTAX ERROR in {fp}: {e}")
            continue
        n, fails = check_file(fp)
        total_in_scope += n
        all_failures.extend(fails)
        all_failures.extend(check_cache_key(fp, source, tree))

    print(f"lint_sampling_convention: scanned {len(files)} files, "
          f"{total_in_scope} subsample-draw function(s) in scope")
    if all_failures:
        print("FAIL:")
        for line in all_failures:
            print(line)
        sys.exit(1)
    print("PASS: every in-scope subsample draw's docstring names its code model "
          "(or discloses the deviation); no single-key student_id cache lookups")


if __name__ == "__main__":
    main()
