#!/usr/bin/env python3
"""Regression tests for the P1-1 numerator/denominator population invariance
in ``kappa_rival_preference``.

The Coverage share phi = E[kappa_rival | S] / E[alpha_emp | S] is only a
well-defined quantity if the numerator and the denominator are computed over
the SAME population of hold-out test runs S.  Before the P1-1 fix
(``kappa_rival_preference.py`` lines 540-549) the denominator used the larger
"q-definable" population while the numerator used the "MC-estimable"
population, so phi was a ratio of two incommensurable quantities (denominator
too large -> phi biased low).

These tests guard two properties:
  1. Population identity: the denominator and numerator share one population.
  2. No-op on the numerator: restricting the denominator to the valid set S
     must not change the numerator, which is computed from the MC draws alone.

Property (1) is asserted on the canonical committed artifact
(``results/kappa_rival_preference.json``); it holds at the canonical
simulation budget (n_sim=100000) where per-run MC failures vanish, and it FAILS
on the pre-fix output (denominator strictly larger than the numerator).
Property (2) is asserted on the pure masking operation itself.

Run:  python3 -m pytest analysis/test_kappa_rival_population.py -v
  or: python3 analysis/test_kappa_rival_population.py
"""
from __future__ import annotations

import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.normpath(
    os.path.join(_HERE, os.pardir, "results", "kappa_rival_preference.json")
)


# ---------------------------------------------------------------------------
# Pure helper mirroring the P1-1 masking (``_mask_S`` at lines 543-548).
# It restricts the denominator run-list to the valid set S (the runs that have
# a valid numerator draw).  Crucially it never reads or alters the numerator:
# the numerator is an independent quantity built from the MC draws.
# ---------------------------------------------------------------------------
def _restrict_denominator(test_ids, valid_ids):
    """Return the denominator runs restricted to the valid set S.

    ``valid_ids`` are the runs with a valid numerator draw (the numerator's
    population).  This is a pure subset operation on the denominator; the
    numerator (``valid_ids``) is neither an input dependency nor modified.
    """
    vset = set(valid_ids)
    return [i for i in test_ids if i in vset]


def test_denominator_restricted_to_numerator_population():
    # denominator after masking == exactly the valid (numerator) population
    test_ids = [0, 1, 2, 3, 4]
    valid_ids = [1, 3]
    assert _restrict_denominator(test_ids, valid_ids) == [1, 3]


def test_masking_is_a_noop_on_the_numerator():
    # the numerator population is preserved by the denominator restriction
    test_ids = [0, 1, 2, 3, 4]
    valid_ids = [1, 3]
    restricted = _restrict_denominator(test_ids, valid_ids)
    # numerator population unchanged
    assert set(valid_ids) == set(restricted)
    # denominator is still a subset of the q-definable population
    assert set(restricted) <= set(test_ids)
    # order of the surviving denominator entries is preserved (stable mask)
    assert restricted == [x for x in test_ids if x in set(valid_ids)]


def _load_cells():
    with open(RESULTS) as fh:
        return json.load(fh)["cells"]


def test_canonical_output_population_identity():
    cells = _load_cells()
    assert cells, f"no cells in {RESULTS}"
    for i, c in enumerate(cells):
        denom = c["n_test_runs"]            # denominator run count (post P1-1)
        num = c["n_test_with_draw"]         # numerator run count (MC draws)
        qdef = c["n_test_all_q_definable"]  # q-definable population (pre-mask)
        miss = c["n_mc_miss"]
        # (1) numerator population == denominator population (the P1-1 fix)
        assert denom == num, (
            f"cell {i} {c['model']}/{c['benchmark']}/{c['prompt']}: "
            f"denominator {denom} != numerator {num} -> populations differ "
            f"(pre-fix P1-1 bug)"
        )
        # (2) the mask only removes q-definable runs (accounting identity)
        assert miss == qdef - denom, (
            f"cell {i}: n_mc_miss {miss} != qdef - denom {qdef - denom}"
        )
        assert 0 < denom <= qdef, f"cell {i}: bad population bounds"
        # (3) phi is a valid share in (0, 1]
        phi = c["share_explained_mech"]
        assert 0.0 < phi <= 1.0, f"cell {i}: phi {phi} outside (0, 1]"


if __name__ == "__main__":
    fns = [
        test_denominator_restricted_to_numerator_population,
        test_masking_is_a_noop_on_the_numerator,
        test_canonical_output_population_identity,
    ]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nall {len(fns)} tests passed (artifact: {RESULTS})")
