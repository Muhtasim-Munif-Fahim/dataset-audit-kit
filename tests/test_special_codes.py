"""Tests for the survey-code check (report, audit note and CLI)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from dataset_audit_kit import DatasetAuditor
from dataset_audit_kit.cli import main


def _survey(n: int = 1000, seed: int = 1) -> pd.DataFrame:
    """Women aged 15-49; 25 schooling answers are "don't know", 25 are missing."""
    rng = np.random.default_rng(seed)
    schooling = rng.integers(0, 17, size=n)
    coded = rng.choice(n, size=50, replace=False)
    schooling[coded[:25]] = 98
    schooling[coded[25:]] = 99
    weight = rng.lognormal(0, 0.6, size=n)
    return pd.DataFrame({"age": rng.integers(15, 50, size=n), "schooling": schooling, "weight": weight})


def _flagged(frame: pd.DataFrame, **kwargs: object) -> dict[str, list[int]]:
    result = DatasetAuditor().special_codes_report(frame, **kwargs)
    return {r["column"]: [c["value"] for c in r["codes"]] for r in result["columns"]}


def test_reports_codes_and_their_effect_on_the_mean() -> None:
    frame = _survey()
    result = DatasetAuditor().special_codes_report(frame)
    assert (result["n_rows"], result["n_columns"], result["n_flagged"]) == (1000, 3, 1)
    row = result["columns"][0]
    assert row["column"] == "schooling"
    assert row["codes"] == [{"value": 98, "count": 25}, {"value": 99, "count": 25}]
    assert (row["coded_rows"], row["coded_share"]) == (50, pytest.approx(0.05))
    assert (row["real_min"], row["real_max"]) == (0, 16)
    real = frame.loc[frame["schooling"] < 90, "schooling"]
    assert row["mean"] == pytest.approx(frame["schooling"].mean())
    assert row["mean_without_codes"] == pytest.approx(real.mean())
    assert row["mean"] > row["mean_without_codes"] + 4


@pytest.mark.parametrize(
    ("real", "codes"),
    [
        (np.arange(8, 50), [96, 97, 98, 99]),  # DHS v525, age at first sex
        (np.arange(0, 60), [994, 995, 996]),  # DHS v226, months since last period
        (np.arange(1200, 6000, 7), [9998, 9999]),  # BMI x 100
        (np.arange(1, 31), [77, 88, 99]),  # BRFSS, days of poor health
        (np.linspace(-12.5, 35.0, 200), [-999]),  # temperature with a filler
        (np.arange(0, 6), [-9]),
    ],
)
def test_usual_codes_are_found(real: np.ndarray, codes: list[int]) -> None:
    values = np.concatenate([np.repeat(real, 5), np.repeat(codes, 3)])
    assert _flagged(pd.DataFrame({"v": values})) == {"v": codes}


@pytest.mark.parametrize(
    "values",
    [
        np.repeat(np.arange(0, 100), 5),  # ages up to 99
        np.repeat(np.arange(0, 101), 5),  # scores out of 100
        np.repeat([0, 1, 2, 3, 4, 5, 8], [608, 209, 28, 16, 18, 5, 7]),  # Titanic SibSp
        np.repeat([-1, 0, 1], 50),  # a sign, not a filler
        np.arange(1, 1000),  # running number
        np.concatenate([np.repeat(np.arange(0, 96), 5), [98]]),  # one person aged 98
        np.full(200, 99),  # nothing to compare with
        np.concatenate([np.zeros(500), [5, 20, 60, 95, 96]]),  # long tail that reaches 96
    ],
)
def test_real_values_are_left_alone(values: np.ndarray) -> None:
    assert _flagged(pd.DataFrame({"v": values})) == {}


def test_codes_from_the_codebook_always_count() -> None:
    likert = pd.DataFrame({"q1": np.repeat([1, 2, 3, 4, 5, 8, 9], 10)})
    assert _flagged(likert) == {}
    assert _flagged(likert, codes=[8, 9]) == {"q1": [8, 9]}
    everything = DatasetAuditor().special_codes_report(pd.DataFrame({"q": [9] * 30}), codes=[9])
    row = everything["columns"][0]
    assert (row["coded_share"], row["real_min"], row["mean_without_codes"]) == (1.0, None, None)


def test_column_handling() -> None:
    n = 40
    codes = [1, 2, 3, 4] * 9 + [98] * 4
    frame = pd.DataFrame(
        {
            "nullable": pd.array(codes[:-1] + [None], dtype="Int64"),
            "flag": [True, False] * (n // 2),
            "text": [str(c) for c in codes],
            "few": [1.0, 2.0, 98.0] + [np.nan] * (n - 3),
        }
    )
    assert _flagged(frame) == {"nullable": [98]}
    assert _flagged(frame, columns=["text"]) == {"text": [98]}  # numbers stored as text
    assert _flagged(frame, columns=["few"], min_samples=3) == {"few": [98]}
    twice = pd.DataFrame(np.column_stack([codes, codes]), columns=["a", "a"])
    assert DatasetAuditor().special_codes_report(twice)["n_flagged"] == 2


def test_rejects_bad_arguments() -> None:
    frame = _survey(50)
    with pytest.raises(ValueError, match="unknown columns"):
        DatasetAuditor().special_codes_report(frame, columns=["nope"])
    with pytest.raises(ValueError, match="codes must not be empty"):
        DatasetAuditor().special_codes_report(frame, codes=[])
    with pytest.raises(ValueError, match="min_samples"):
        DatasetAuditor().special_codes_report(frame, min_samples=1)


def test_audit_adds_a_note_that_does_not_fail_the_run() -> None:
    report = DatasetAuditor().audit_dataframe(_survey())
    notes = [i for i in report.issues if i.check == "special_codes"]
    assert [(i.severity, i.column, i.observed) for i in notes] == [("info", "schooling", 50)]
    assert "98, 99" in notes[0].message
    assert (report.status, report.quality_score) == ("pass", 100)
    clean = DatasetAuditor().audit_dataframe(_survey()[["age", "weight"]])
    assert not [i for i in clean.issues if i.check == "special_codes"]


def test_cli(tmp_path, capsys) -> None:
    path = tmp_path / "survey.csv"
    _survey().to_csv(path, index=False)
    assert main(["special-codes", str(path)]) == 0
    out = capsys.readouterr().out
    assert "1 of 3 column(s)" in out and "98 (25x), 99 (25x)" in out and "0 to 16" in out
    assert main(["special-codes", str(path), "--fail-on-codes", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["columns"][0]["column"] == "schooling"
    assert main(["special-codes", str(path), "--columns", "age", "--fail-on-codes"]) == 0
    assert "0 of 1 column(s)" in capsys.readouterr().out
    assert main(["special-codes", str(path), "--codes=16,-9", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["columns"][0]["codes"][0]["value"] == 16
    assert main(["special-codes", str(path), "--columns", "nope"]) == 2
    assert main(["special-codes", str(path), "--codes", "x"]) == 2
