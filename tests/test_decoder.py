"""Every genome decodes to a reduced, charge-balanced oxide with at most four cations."""
from functools import reduce
from math import gcd

import numpy as np


def test_decoder_is_charge_balanced(ga):
    rng = np.random.default_rng(0)
    for case, m in ga.items():
        for x in rng.random((300, len(m.CATIONS))):
            c = m.decode(x).get_el_amt_dict()
            cations = {e: n for e, n in c.items() if e != "O"}
            assert 1 <= len(cations) <= 4, (case, c)
            assert set(cations) <= set(m.CHARGE), (case, c)
            assert sum(n * m.CHARGE[e] for e, n in cations.items()) == 2 * c["O"], (case, c)
            assert reduce(gcd, [int(n) for n in c.values()]) == 1, (case, c)


def test_degenerate_genome(ga):
    m = ga["enamel"]
    assert m.decode(np.zeros(len(m.CATIONS))).reduced_formula == "ZrO2"
