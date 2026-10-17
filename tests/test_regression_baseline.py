"""get_density in legacy mode must reproduce the paper-baseline outputs."""
import os
from unittest import mock

import numpy as np
import pytest

import cases

BASELINE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "baseline_v0.npz")
BASELINE = np.load(BASELINE_PATH, allow_pickle=False)


@pytest.mark.parametrize("name", list(cases.CASES))
def test_get_density_matches_baseline(name, in_tmp):
    out = cases.run_captured(name, **cases.legacy_kwargs())
    np.testing.assert_allclose(out["density"], BASELINE[name + "__density"], rtol=0, atol=1e-12)
    if name + "__log_fft" in BASELINE.files:
        np.testing.assert_allclose(out["log_fft"], BASELINE[name + "__log_fft"], rtol=1e-9, atol=1e-9)
        # the same neighbours; their order is not meaningful (and changed with the sort of numpy 2)
        np.testing.assert_allclose(_rows(out["reciprocal_neighbors"]), _rows(BASELINE[name + "__reciprocal_neighbors"]),
                                   rtol=0, atol=1e-13)


def _rows(table):
    table = np.asarray(table)
    return table[np.lexsort(np.round(table, 9).T[::-1])]


def test_density_text_file_unchanged(in_tmp):
    name = cases.TEXT_CASE[0]
    ml, kwargs = cases.build(name)
    kwargs.update(cases.legacy_kwargs())
    with mock.patch("matplotlib.pyplot.show"):
        ml.get_density(**kwargs)
    with open("STM_density.txt") as f:
        assert f.read() == str(BASELINE[name + "__text"])
    assert sorted(os.listdir(".")) == ["STM_density.txt"]
