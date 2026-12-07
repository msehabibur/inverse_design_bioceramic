"""The released training tables and fold assignment are complete and consistent."""
from conftest import read

COLS = ["material_id", "formula", "K_GPa", "G_GPa", "youngs_modulus_GPa", "density", "vol_per_atom"]


def test_pool_sizes():
    assert len(read("mp_data.csv")) == 1721
    assert len(read("dentin_data.csv")) == 531


def test_pools_are_clean():
    for name in ("mp_data.csv", "dentin_data.csv"):
        d = read(name)
        assert d.material_id.is_unique, name
        assert d[COLS].notna().all().all(), name
        assert (d.youngs_modulus_GPa > 0).all() and (d.density > 0).all(), name
        assert d.formula.str.contains("O").all(), name


def test_dentin_pool_is_a_subset():
    assert read("dentin_data.csv").material_id.isin(read("mp_data.csv").material_id).all()


def test_folds_cover_every_group_once():
    f = read("fold_assignment.csv")
    assert set(f.fold) == set(range(5))
    assert not f.duplicated(["key", "group"]).any()
