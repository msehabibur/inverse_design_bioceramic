"""The released models reproduce the published candidate tables exactly."""
import pytest
from pymatgen.core import Composition

from conftest import read

FILES = {"enamel": "designed_compositions.csv", "dentin": "designed_dentin_compositions.csv",
         "implant": "designed_implant_compositions.csv"}


@pytest.mark.parametrize("case", list(FILES))
def test_candidates_reproduce(ga, case):
    t = read(FILES[case])
    assert len(t) == 15
    fit, E, H, rho = ga[case].score_batch([Composition(s) for s in t.composition])
    assert list(E.round(1)) == pytest.approx(list(t.pred_modulus_GPa), abs=0.051)
    assert list(H.round(2)) == pytest.approx(list(t.pred_hardness_GPa), abs=0.0051)
    assert list(rho.round(2)) == pytest.approx(list(t.pred_density_gcc), abs=0.0051)
    assert list(fit.round(4)) == pytest.approx(list(t.fitness), abs=0.00051)
