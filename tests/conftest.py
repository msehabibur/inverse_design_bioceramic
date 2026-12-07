import importlib
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "01_data")
for sub in ("02_scripts", os.path.join("02_scripts", "pipeline")):
    sys.path.insert(0, os.path.join(ROOT, sub))


def read(name):
    return pd.read_csv(os.path.join(DATA, name))


@pytest.fixture(scope="session")
def ga():
    """The three search modules, imported without running a search."""
    return {case: importlib.import_module(mod) for case, mod in
            (("enamel", "inverse_ga"), ("dentin", "inverse_ga_dentin"), ("implant", "inverse_ga_implant"))}
