"""scipy is not a requirement of the package, so no report may need it."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from dataset_audit_kit import DatasetAuditor


@pytest.fixture(autouse=True)
def _hide_scipy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.stats", None)


def test_benford_law_report_still_judges() -> None:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"invented": rng.integers(500, 599, size=2000).astype(float)})
    row = DatasetAuditor().benford_law_report(frame, min_samples=50)[0]
    assert row["p_value"] < 1e-6
    assert row["suspect"] is True


def test_digit_heaping_report() -> None:
    frame = pd.DataFrame({"age": np.repeat(np.arange(20, 90, 5), 20)})
    row = DatasetAuditor().digit_heaping_report(frame)[0]
    assert row["p_value"] < 1e-6 and row["suspect"] is True


def test_class_imbalance_by_group() -> None:
    frame = pd.DataFrame({"y": [0, 1] * 100, "site": ["a"] * 100 + ["b"] * 100})
    by = DatasetAuditor().class_imbalance_report(frame, "y", by="site")["by"]
    assert by["p_value"] == pytest.approx(1.0)
