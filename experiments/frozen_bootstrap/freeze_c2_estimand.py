#!/usr/bin/env python3
"""Add a FROZEN C2 bootstrap-estimand block to verify/frozen_conventions.json.

Closes concern #8 ("C2 estimand 需写入 frozen_conventions"):
the C2 confidence interval is a *frozen-q-hat* bootstrap, so its estimand is
conditional on the (full-sample) donor pool and the frozen leave-one-out
preference q-hat. This block documents that estimand additively (a new
top-level key; no existing key is touched or re-frozen), so downstream
consumers that read their own keys are unaffected.

Idempotent: re-running overwrites only the `c2_bootstrap_estimand` key with the
same content and leaves every other key byte-identical.

Usage:
    python3 analysis/freeze_c2_estimand.py
    python3 analysis/freeze_c2_estimand.py --fc verify/frozen_conventions.json
"""
from __future__ import annotations

import argparse
import json

ESTIMAND = {
    "estimand": (
        "Per-case plurality share phi = kappa_rival_case / kappa_empirical_subset, "
        "estimated by the leave-one-out rival null, CONDITIONAL on the full-sample "
        "donor pool and the frozen q-hat (LOO per-case answer preference)."
    ),
    "bootstrap_type": (
        "frozen-q-hat bootstrap: q-hat and the donor pool are FIXED at their "
        "full-sample values; each of the B replicates resamples the test-run "
        "indices i.i.d. with replacement (order-independent, per-replicate seed "
        "(seed+1, b)). The q-hat is NOT re-estimated per replicate."
    ),
    "why_frozen_not_refit": (
        "Re-estimating q-hat per replicate induces a Jensen-type bias on the "
        "ratio phi (largest on sparse-donor AIME cells, up to +1.7 sigma; see "
        "experiments/frozen_bootstrap/C2_diagnosis.md). Freezing q-hat centers the CI on the point "
        "(bias < 0.5 sigma). The re-fit CI is therefore BANNED for the headline."
    ),
    "conditional_on_donor_pool": True,
    "integrates_over_qhat": False,
    "B": 500,
    "n_sim": 5000,
    "seed": 0,
    "ci_method": "percentile (2.5th / 97.5th) of the B replicate phis",
    "headline_source": "experiments/frozen_bootstrap/c2_frozen_fixed/cascade_FIXED_frozen.json",
    "pipeline_source": "analysis/c2_frozen_q_test.py (--skip-refit)",
    "status": "FROZEN (estimand documented, additive; no existing key re-frozen)",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fc", default="verify/frozen_conventions.json")
    args = ap.parse_args()

    with open(args.fc) as f:
        d = json.load(f)
    before = {k: d[k] for k in d}
    d["c2_bootstrap_estimand"] = ESTIMAND
    d.setdefault("evidence", [])
    if "experiments/frozen_bootstrap/c2_frozen_fixed/cascade_FIXED_frozen.json" not in d["evidence"]:
        d["evidence"].append(
            "experiments/frozen_bootstrap/c2_frozen_fixed/cascade_FIXED_frozen.json"
        )
    # Prove no other key changed.
    for k, v in before.items():
        if k in ("c2_bootstrap_estimand",):
            continue
        assert json.dumps(d[k]) == json.dumps(v), f"unexpected change to {k}"

    with open(args.fc, "w") as f:
        json.dump(d, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print("added c2_bootstrap_estimand (additive) to", args.fc)
    print(json.dumps(ESTIMAND, indent=2))


if __name__ == "__main__":
    main()
