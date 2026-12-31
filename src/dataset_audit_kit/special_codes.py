"""Survey codes left among the real values of numeric columns.

Household and health surveys store answers such as "don't know", "refused" or
"missing" as numbers. The DHS Program reserves the top of each field width for
them (94-99, 994-999, 9994-9999); the CDC's BRFSS uses 77, 88 and 99, the WHO
STEPS surveys 77 and 88. Read as measurements, these values pull every mean,
correlation and model towards them.

A code is reported only when it stands clearly apart from the real values of
its column: the step to it has to be wider than their interquartile range and
wider than any step between two real values. Ages that run up to 96, or scores
out of 100, therefore stay out of the report. Codes that directly follow the
real values (age 95, then 98) cannot be told apart this way, so callers who know
the codebook can pass ``codes``, and then every occurrence counts.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

DEFAULT_SPECIAL_CODES_MIN_SAMPLES = 20

# DHS endings per field width, then BRFSS and WHO STEPS, then negative fillers.
# One-digit codes (8, 9) are left out: a real count of 8 looks exactly the same.
DEFAULT_SPECIAL_CODES: tuple[int, ...] = (
    *range(94, 100),
    *range(994, 1000),
    *range(9994, 10000),
    *range(99994, 100000),
    *(77, 88, 777, 888, 7777, 8888),
    *(-9, -99, -999, -9999),
)


def _isolated_codes(values: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Return the codes in ``values`` that stand clearly apart from the rest."""
    is_code = np.isin(values, codes)
    if not is_code.any():
        return np.array([])
    real = values[~is_code]
    levels = np.unique(real)
    if levels.size < 2:
        return np.array([])
    q1, q3 = np.percentile(real, [25, 75])
    widest_step = max(q3 - q1, np.diff(levels).max())
    found = np.unique(values[is_code])
    return found[(found - levels[-1] > widest_step) | (levels[0] - found > widest_step)]


def _is_measurement(series: pd.Series) -> bool:
    types = pd.api.types
    return types.is_numeric_dtype(series) and not (
        types.is_bool_dtype(series) or types.is_complex_dtype(series)
    )


def special_codes_report(
    data: pd.DataFrame,
    *,
    columns: Sequence[str] | None = None,
    codes: Sequence[float] | None = None,
    min_samples: int = DEFAULT_SPECIAL_CODES_MIN_SAMPLES,
) -> dict[str, object]:
    """Find survey codes such as 98 or 99 among the values of numeric columns.

    ``columns`` defaults to every numeric column. ``codes`` defaults to the
    usual survey codes, which count only when they stand clearly apart from the
    real values; codes passed by the caller always count. Columns with fewer
    than ``min_samples`` finite values are skipped.

    Returns a dict with ``n_rows``, ``n_columns`` checked, ``n_flagged`` and
    ``columns`` (largest coded share first). Each entry holds ``column``,
    ``codes`` (``value`` and ``count``), ``n``, ``coded_rows``, ``coded_share``,
    ``real_min``, ``real_max``, ``mean`` and ``mean_without_codes``.
    """
    if not isinstance(min_samples, int) or isinstance(min_samples, bool) or min_samples < 2:
        raise ValueError("min_samples must be an integer >= 2")
    if codes is not None and len(codes) == 0:
        raise ValueError("codes must not be empty")
    if columns is not None:
        unknown = [c for c in columns if c not in data.columns]
        if unknown:
            raise ValueError(f"unknown columns: {unknown}")

    wanted = np.asarray(DEFAULT_SPECIAL_CODES if codes is None else list(codes), dtype=float)
    rows: list[dict[str, object]] = []
    checked = 0
    # Walk by position: a frame may carry the same column name twice.
    for position, name in enumerate(data.columns):
        series = data.iloc[:, position]
        if columns is None:
            if not _is_measurement(series):
                continue
        elif name not in columns:
            continue
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        values = values[np.isfinite(values)]
        if values.size < min_samples:
            continue
        checked += 1
        if codes is None:
            found = _isolated_codes(values, wanted)
        else:
            found = np.unique(values[np.isin(values, wanted)])
        if found.size == 0:
            continue
        coded = np.isin(values, found)
        real = values[~coded]
        rows.append(
            {
                "column": name,
                "codes": [
                    {
                        "value": int(code) if float(code).is_integer() else float(code),
                        "count": int((values == code).sum()),
                    }
                    for code in found
                ],
                "n": int(values.size),
                "coded_rows": int(coded.sum()),
                "coded_share": float(coded.mean()),
                "real_min": float(real.min()) if real.size else None,
                "real_max": float(real.max()) if real.size else None,
                "mean": float(values.mean()),
                "mean_without_codes": float(real.mean()) if real.size else None,
            }
        )
    rows.sort(key=lambda r: (-float(r["coded_share"]), str(r["column"])))  # type: ignore[arg-type]
    return {
        "n_rows": int(len(data)),
        "n_columns": checked,
        "n_flagged": len(rows),
        "columns": rows,
    }
