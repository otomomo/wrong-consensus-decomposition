#!/usr/bin/env python3
"""Parser parity test: night_run_anatomy.parse_aime_answer vs extract_tier3.parse_answer.

20 synthetic outputs covering edge cases. Both parsers must agree on
canonicalized output for the same (text, gt) input.

Usage: python3 verify/night_run_parser_test.py
"""
import re
import sys
sys.path.insert(0, "analysis")

from night_run_anatomy import parse_aime_answer, norm_num


def tier3_parse_numeric(text: str, gt: str) -> str:
    """Reproduce extract_tier3.py:165-192 EXACTLY (numeric branch only)."""
    t = text.strip()
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", t)
    if not nums:
        return "__UNPARSEABLE__"
    ans = nums[-1].replace(",", "")
    v = norm_num(ans)
    g = norm_num(gt)
    if v is not None and g is not None and v == g:
        return gt
    return ans


# 20 test cases: (input_text, gt, description)
CASES = [
    ("42", "42", "bare correct answer"),
    ("42", "99", "bare wrong answer"),
    ("The answer is 42", "42", "natural language, correct"),
    ("The answer is 42", "99", "natural language, wrong"),
    ("After careful analysis, x = 704.", "704", "embedded in sentence"),
    ("704", "704", "bare, matches gt"),
    ("060", "60", "leading zero → canonicalize"),
    ("60.0", "60", "decimal form → canonicalize"),
    ("The result: 1/2", "2", "fraction, last num (both wrong, must agree)"),
    ("26 (mod 1000)", "26", "mod problem (both get 1000, must agree)"),
    ("26 (mod 1000)", "1000", "mod problem, gt=1000 (both canonicalize)"),
    ("42,500", "42500", "comma thousands separator"),
    ("42,500", "500", "comma, gt=500 (both get 42500, mismatch)"),
    ("", "42", "empty response"),
    ("no number here", "42", "no digits at all"),
    ("Step 1: x=5. Step 2: x+3=8. Answer: 8", "8", "CoT truncated, correct"),
    ("Step 1: x=5. Step 2: x+3=8. Answer: 8", "99", "CoT truncated, wrong"),
    ("The final answer is \\boxed{42}", "42", "LaTeX boxed"),
    ("\\boxed{704}", "704", "pure boxed"),
    ("I think the answer might be 130 or possibly 98", "130", "hedged, first num"),
]


def main():
    passed = 0
    failed = 0

    print(f"{'#':<3} {'text':<50} {'gt':<6} {'mine':<10} {'tier3':<10} {'match':<6} desc")
    print("-" * 100)

    for i, (text, gt, desc) in enumerate(CASES, 1):
        mine = parse_aime_answer(text, gt)
        t3 = tier3_parse_numeric(text, gt)
        match = "✓" if mine == t3 else "✗ FAIL"
        if mine == t3:
            passed += 1
        else:
            failed += 1
        print(f"{i:<3} {text[:48]:<50} {gt:<6} {mine:<10} {t3:<10} {match:<6} {desc}")

    print("-" * 100)
    print(f"Result: {passed}/20 passed, {failed} failed")

    if failed > 0:
        print("\nPARITY FAILURES — must fix before deployment:")
        for i, (text, gt, desc) in enumerate(CASES, 1):
            mine = parse_aime_answer(text, gt)
            t3 = tier3_parse_numeric(text, gt)
            if mine != t3:
                print(f"  Case {i}: text='{text}', gt='{gt}'")
                print(f"    mine='{mine}', tier3='{t3}'")
        sys.exit(1)
    else:
        print("\nALL PARITY TESTS PASSED ✓")


if __name__ == "__main__":
    main()
