import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(TESTS_DIR), "src"))
sys.path.insert(0, TESTS_DIR)


@pytest.fixture(autouse=True)
def _no_show(monkeypatch):
    """Never block on plt.show() and never leak figures between tests."""
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    yield
    plt.close("all")


@pytest.fixture
def in_tmp(tmp_path, monkeypatch):
    """Run a test inside an empty temporary directory (get_density writes files)."""
    monkeypatch.chdir(tmp_path)
    return tmp_path
