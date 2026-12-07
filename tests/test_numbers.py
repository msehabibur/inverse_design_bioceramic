"""The numbers quoted in the README follow from the released data files."""
from conftest import read


def mae(name):
    d = read(name)
    return (d.pred_E_GPa - d.youngs_modulus_GPa).abs().mean()


def test_modulus_errors():
    assert round(mae("audit_oof_enamel_implant.csv"), 1) == 38.5
    assert round(mae("audit_oof_dentin.csv"), 1) == 49.7


def test_lowest_objectives():
    best = {f: read(f).fitness.min() for f in
            ("designed_compositions.csv", "designed_dentin_compositions.csv", "designed_implant_compositions.csv")}
    assert [round(v, 2) for v in best.values()] == [0.09, 0.80, 0.01]


def test_random_search_counts():
    b = read("revision_search_baseline.csv")
    n = b.groupby("case").n_random_better_than_ga.sum().to_dict()
    assert n == {"enamel": 2, "dentin": 0, "implant": 10}
    assert b.groupby("case").size().eq(10).all()


def test_reachable_formulas():
    e = read("revision_enumeration_full.csv")
    assert e.pool.value_counts().to_dict() == {"enamel": 237061, "dentin": 17798}
    low = e[e.pool == "dentin"].sort_values("pred_modulus_GPa").iloc[0]
    assert low.composition == "K12Ca2P10O33" and round(low.pred_modulus_GPa, 1) == 39.6
