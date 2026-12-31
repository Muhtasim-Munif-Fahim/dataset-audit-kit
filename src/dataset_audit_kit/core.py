"""Core dataset validation logic."""

from __future__ import annotations

import csv
import html
import io
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Sequence
from xml.etree import ElementTree

import pandas as pd
import numpy as np

#: Compression suffixes pandas can infer from a filename, for text formats.
COMPRESSION_SUFFIXES = frozenset({".gz", ".bz2", ".zip", ".xz", ".zst"})

#: Row count above which an audit reports progress unless told otherwise.
PROGRESS_ROW_THRESHOLD = 100_000

#: Weight a check carries in the risk score when not configured explicitly.
DEFAULT_RISK_WEIGHT = 10.0

#: Default fraction of null-pattern values allowed before warning.
DEFAULT_NULL_PATTERN_THRESHOLD = 0.05

#: Methods accepted by the opt-in numeric outlier check.
OUTLIER_METHODS = frozenset({"iqr", "zscore"})

#: Tukey fence multiplier used when ``outlier_method="iqr"`` and no threshold is set.
DEFAULT_IQR_FENCE = 1.5

#: Population z-score cutoff used when ``outlier_method="zscore"`` and no threshold is set.
DEFAULT_ZSCORE_THRESHOLD = 3.0

#: Equal-frequency bin count used for numeric Population Stability Index (PSI).
DEFAULT_PSI_BINS = 10

#: Default two-sample KS significance level (p-value gate) for numeric drift.
DEFAULT_KS_ALPHA = 0.05

#: Default minimum KS statistic D required before a significant p-value is
#: reported. 0.0 means any statistically significant result is a finding;
#: raise this to require a practical-size shift as well.
DEFAULT_KS_THRESHOLD = 0.0

#: VIF at or above which a numeric column is flagged for multicollinearity.
#: 10 is the usual "severe" cutoff. For a two-column pair it lines up with
#: the redundancy gate: |r| = 0.95 implies VIF = 1 / (1 - r²) ≈ 10.26.
DEFAULT_VIF_THRESHOLD = 10.0

#: Association with the label at or above which a feature is flagged for
#: leakage. Both absolute Pearson correlation and the uncertainty coefficient
#: (mutual information divided by label entropy) sit on [0, 1]. 0.9 means the
#: feature nearly determines the label.
DEFAULT_LABEL_LEAKAGE_THRESHOLD = 0.9
DEFAULT_TARGET_ENCODING_LEAKAGE_THRESHOLD = 0.99

DEFAULT_BENFORD_MIN_SAMPLES = 50
DEFAULT_BENFORD_PVALUE = 0.05
DEFAULT_DISTANCE_BINS = 10
DEFAULT_JS_DISTANCE_THRESHOLD = 0.1
DEFAULT_CRAMERS_V_THRESHOLD = 0.8
DEFAULT_ASSOCIATION_MAX_LEVELS = 50
#: g3 error at or below which ``A -> B`` is reported as an (approximate)
#: functional dependency: at most 1% of rows would need to change for the
#: dependency to hold exactly.
DEFAULT_FD_MAX_G3 = 0.01
#: Determinants with more distinct values than this share of rows are
#: near-identifiers that trivially "determine" everything and are skipped.
DEFAULT_FD_MAX_DETERMINANT_RATIO = 0.5
#: Significance level for Little's MCAR test.
DEFAULT_MCAR_ALPHA = 0.05
DEFAULT_PRIVACY_K = 5
DEFAULT_PRIVACY_L = 2.0
DEFAULT_PRIVACY_T = 0.2
#: EM iterations for the MCAR test's mean / covariance estimate.
DEFAULT_MCAR_MAX_ITER = 500
#: Pruning rule used by the confident-learning label-issue audit.
DEFAULT_LABEL_ISSUE_METHOD = "prune_by_noise_rate"
#: Out-of-fold domain-classifier AUC at or above which adversarial validation
#: flags the two datasets as distinguishable (0.5 = indistinguishable).
DEFAULT_ADVERSARIAL_AUC_THRESHOLD = 0.6
#: Most frequent levels one-hot encoded per categorical column in
#: adversarial validation; the rest share an "other" indicator.
DEFAULT_ADVERSARIAL_MAX_LEVELS = 20
#: Jaccard similarity (over row tokens) at or above which two rows are near-duplicates.
DEFAULT_NEAR_DUPLICATE_THRESHOLD = 0.8
#: MinHash permutations used by the near-duplicate LSH index.
DEFAULT_NEAR_DUPLICATE_NUM_PERM = 128
#: Mersenne prime 2**31 - 1 for the universal hash family used by MinHash.
#: With ``a, b, x < p`` the product ``a * x`` fits in an unsigned 64-bit integer.
_MINHASH_PRIME = (1 << 31) - 1
LABEL_ISSUE_METHODS = ("confident_joint", "prune_by_noise_rate", "prune_by_class", "both")
BENFORD_EXPECTED = tuple(
    math.log10(1.0 + 1.0 / d) for d in range(1, 10)
)

#: Quantile bins used to discretize a numeric column before mutual information.
_LABEL_LEAKAGE_BINS = 10

#: A categorical feature with a distinct level on this share of rows (or more)
#: is an identifier: discrete mutual information is then 1 for any label, so
#: the score is left unset. Numeric copies are still caught by correlation.
_LABEL_LEAKAGE_MAX_LEVEL_RATIO = 0.9

#: Condition number above which the correlation matrix is treated as
#: singular and VIF falls back to per-column least squares.
_VIF_SINGULAR_CONDITION = 1e12

#: Floor applied to bin/category proportions so PSI stays defined when a
#: bucket is empty in one of the two samples.
PSI_PROPORTION_FLOOR = 1e-6

#: Fraction of its weight a warning contributes, relative to an error.
RISK_WARNING_FACTOR = 0.5

#: Upper bound of the aggregate risk score.
MAX_RISK_SCORE = 100.0

#: Unicode characters that are invisible on screen yet split groupby keys
#: and join matches when they ride along inside text values.
INVISIBLE_CHARACTERS = (
    "\u200b",  # zero-width space
    "\u200c",  # zero-width non-joiner
    "\u200d",  # zero-width joiner
    "\u2060",  # word joiner
    "\ufeff",  # byte-order mark
    "\u00ad",  # soft hyphen
    "\u200e",  # left-to-right mark
    "\u200f",  # right-to-left mark
)

#: Pattern matching any single invisible character.
INVISIBLE_CHAR_PATTERN = "[" + "".join(INVISIBLE_CHARACTERS) + "]"

#: Literal strings commonly used to encode missing values in text columns.
NULL_PATTERNS = frozenset({
    "na", "n/a", "null", "none", "nan", "nil", "", "-", "unknown", "missing", "na", "n.a."
})

#: Lowercased version for case-insensitive matching.
NULL_PATTERNS_LOWER = {p.lower() for p in NULL_PATTERNS}

#: Accepted values for :attr:`ColumnRule.monotonic`.
_MONOTONIC_MODES = frozenset(
    {
        "increasing",
        "decreasing",
        "strictly_increasing",
        "strictly_decreasing",
    }
)

#: (kind, compiled regex) pairs scanned by the opt-in sensitive-data check.
#: The patterns are heuristics for obvious PII shapes in text columns, not
#: guarantees: matches should be confirmed before acting on them.
SENSITIVE_PATTERNS = (
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("phone", re.compile(r"(?<!\d)\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)")),
    ("ssn", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")),
)

#: Ordered names of the audit phases, used for progress reporting.
_AUDIT_PHASES = (
    "missingness",
    "missing_cooccurrence",
    "duplicates",
    "column names",
    "schema",
    "uniqueness",
    "label balance",
    "drift",
    "rules",
    "whitespace",
    "null_patterns",
    "special_codes",
    "sensitive",
    "outliers",
    "profiles",
    "category_share",
    "redundancy",
    "vif",
    "label leakage",
    "target encoding leakage",
)


class _Progress:
    """Minimal stderr progress reporter for a fixed number of phases.

    Deliberately not tqdm: a progress indicator is not worth a runtime
    dependency, and writing to stderr keeps it clear of a report redirected to
    stdout. Each update rewrites one line, and the line is erased on close so
    it leaves no residue in a captured log.
    """

    def __init__(self, enabled: bool, total: int) -> None:
        self.enabled = enabled
        self.total = max(total, 1)
        self.done = 0
        self._width = 0

    def advance(self, label: str) -> None:
        if not self.enabled:
            return
        self.done += 1
        filled = int(self.done / self.total * 20)
        bar = "#" * filled + "-" * (20 - filled)
        line = f"\rauditing [{bar}] {self.done}/{self.total} {label}"
        self._width = max(self._width, len(line))
        sys.stderr.write(line.ljust(self._width))
        sys.stderr.flush()

    def close(self) -> None:
        if not self.enabled:
            return
        sys.stderr.write("\r" + " " * self._width + "\r")
        sys.stderr.flush()

#: URL schemes pandas hands to fsspec rather than opening from the filesystem.
REMOTE_SCHEMES = (
    "s3://", "gs://", "gcs://", "az://", "abfs://", "adl://",
    "http://", "https://", "ftp://", "sftp://", "hdfs://",
)


def _format_stat(value: object, places: int = 3) -> str:
    """Render a summary statistic, tolerating a missing or non-numeric value.

    A numeric column that is entirely missing has no mean or standard
    deviation, so the profile carries None (or NaN) for them.
    """

    if value is None:
        return "?"
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return str(value)
    if number != number:  # NaN
        return "?"
    return f"{number:.{places}f}"


def _format_vif(value: float | None) -> str:
    """Render a variance inflation factor, using ``infinite`` for a singular fit."""

    if value is None:
        return "infinite"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "infinite"
    return f"{number:.3f}"


def _sorted_vif_items(
    scores: dict[str, float | None],
) -> list[tuple[str, float | None]]:
    """Order VIF rows from most collinear to least, then by column name."""

    def sort_key(item: tuple[str, float | None]) -> tuple[float, str]:
        name, score = item
        magnitude = float("inf") if score is None else float(score)
        return (-magnitude, name)

    return sorted(scores.items(), key=sort_key)


def _format_association(value: object) -> str:
    """Render a label-association score, using ``n/a`` when it does not apply."""

    if value is None:
        return "n/a"
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "n/a"
    return f"{number:.3f}"


def _sorted_leakage_items(
    scores: dict[str, dict[str, float | None]],
) -> list[tuple[str, dict[str, float | None]]]:
    """Order leakage rows from the strongest label association to the weakest."""

    def sort_key(item: tuple[str, dict[str, float | None]]) -> tuple[float, str]:
        name, payload = item
        values = [
            float(payload[key])
            for key in ("correlation", "mutual_information")
            if payload.get(key) is not None
        ]
        magnitude = max(values) if values else -1.0
        return (-magnitude, name)

    return sorted(scores.items(), key=sort_key)


@dataclass(frozen=True)
class AuditIssue:
    """A single dataset-quality issue."""

    check: str
    severity: str
    message: str
    column: str | None = None
    observed: float | int | None = None
    threshold: float | int | None = None


@dataclass(frozen=True)
class ColumnRule:
    """Per-column validation rule.

    Attributes
    ----------
    name : str
        Column name to which this rule applies.
    dtype : str | None
        Expected data type: ``"numeric"``, ``"categorical"``, or ``"string"``.
        If set, the auditor checks whether the column's inferred type matches.
    min_value : float | None
        Minimum allowed value (numeric columns only).
    max_value : float | None
        Maximum allowed value (numeric columns only).
    min_inclusive : bool
        When True, a value equal to ``min_value`` satisfies the bound;
        when False, only values strictly above it do.
    max_inclusive : bool
        When True, a value equal to ``max_value`` satisfies the bound;
        when False, only values strictly below it do.
    value_tolerance : float
        Slack applied to both bounds: a value within this distance of a bound
        is accepted. Useful for floating-point pipelines where rounding
        nudges values across an exact boundary.
    allowed_values : list[str] | None
        Set of allowed values (categorical/string columns only).
    ignore_case : bool
        When True, allowed-value membership ignores letter case.
    max_missing_ratio : float | None
        Maximum allowed fraction of missing values for this column.
        Overrides the global ``missing_threshold`` when set.
    pattern : str | None
        Regular expression that every non-missing string value must fully match.
    date_format : str | None
        strptime format that every non-missing string value must parse as a
        datetime. Useful for guarding date columns stored as text.
    date_formats : list[str] | None
        strptime formats tried in order, for columns that legitimately mix
        representations (for example ``%Y-%m-%d`` and ``%d/%m/%Y``). A value
        passes as soon as any format parses it. When both this and
        ``date_format`` are set, this list wins.
    min_length : int | None
        Minimum number of characters allowed for each non-missing value.
    max_length : int | None
        Maximum number of characters allowed for each non-missing value.
    min_date : str | None
        Earliest allowed date, as a parseable date string such as
        ``"2020-01-01"``. Values that parse to a date strictly before this
        bound are flagged.
    max_date : str | None
        Latest allowed date, as a parseable date string such as
        ``"2030-12-31"``. Values that parse to a date strictly after this
        bound are flagged.
    no_future_dates : bool
        When True, values that parse to a date after the current date are
        flagged.
    max_outlier_ratio : float | None
        Maximum fraction of numeric values allowed outside the outlier fences.
        Without ``percentile_fences`` the fences are the standard IQR fences;
        with them they are the configured quantiles of the observed values.
    percentile_fences : tuple[float, float] | None
        Lower and upper quantiles used as outlier fences, for example
        ``[0.01, 0.99]``. When set, values below the lower quantile or above
        the upper quantile count as outliers instead of the IQR rule.
    max_drift : float | None
        Maximum drift score allowed for this column when a reference dataset is
        supplied. Overrides the auditor-wide ``drift_threshold``.
    monotonic : str | None
        Asserts an ordering for numeric or datetime columns that must hold over
        the non-missing values in row order. One of ``"increasing"``,
        ``"decreasing"``, ``"strictly_increasing"``, or
        ``"strictly_decreasing"``. Useful for index, timestamp, and cumulative
        counter columns where a direction reversal signals a pipeline inversion.
        ``strictly_*`` requires every pair of consecutive values to differ.
    max_zscore : float | None
        When set, flags numeric values that deviate from the column mean by more
        than this many population standard deviations (a z-score outlier check).
        Complements the IQR / percentile-fence ``max_outlier_ratio`` path: the
        latter is robust to heavy tails, while the z-score rule is sensitive to
        any value stretching the mean-based spread. Only applies to numeric
        columns; non-numeric columns skip this check. Requires at least two
        non-missing values and a non-zero standard deviation.
    """

    name: str
    dtype: str | None = None
    min_value: float | None = None
    max_value: float | None = None
    min_inclusive: bool = True
    max_inclusive: bool = True
    value_tolerance: float = 0.0
    allowed_values: list[str] | None = None
    ignore_case: bool = False
    max_missing_ratio: float | None = None
    pattern: str | None = None
    min_unique: int | None = None
    max_unique: int | None = None
    date_format: str | None = None
    date_formats: tuple[str, ...] | None = None
    min_length: int | None = None
    max_length: int | None = None
    min_date: str | None = None
    max_date: str | None = None
    no_future_dates: bool = False
    max_outlier_ratio: float | None = None
    percentile_fences: tuple[float, float] | None = None
    max_drift: float | None = None
    monotonic: str | None = None
    max_zscore: float | None = None


@dataclass(frozen=True)
class CrossColumnRule:
    """A relational constraint between two columns.

    Attributes
    ----------
    left : str
        First column name in the comparison.
    op : str
        One of ``"le"``, ``"lt"``, ``"ge"``, ``"gt"``, ``"eq"``, ``"ne"``.
    right : str
        Second column name in the comparison.
    missing_ok : bool
        When True, rows where either side is missing are skipped instead of
        being reported as violations.
    """

    left: str
    op: str
    right: str
    missing_ok: bool = False

    _OPERATORS = frozenset({"le", "lt", "ge", "gt", "eq", "ne"})

    def __post_init__(self) -> None:
        if self.op not in self._OPERATORS:
            raise ValueError(
                f"op must be one of {sorted(self._OPERATORS)}, got '{self.op}'"
            )


@dataclass(frozen=True)
class ValidationRules:
    """A collection of per-column validation rules.

    Parameters
    ----------
    columns : dict[str, ColumnRule]
        Mapping from column name to its validation rule.
    cross : tuple[CrossColumnRule, ...]
        Relational constraints between pairs of columns.
    """

    columns: dict[str, ColumnRule] = field(default_factory=dict)
    cross: tuple[CrossColumnRule, ...] = field(default_factory=tuple)

    @classmethod
    def from_dict(cls, rules: dict[str, dict[str, object]]) -> "ValidationRules":
        """Build rules from a plain dictionary (e.g. loaded from JSON).

        Per-column contracts live under each column name. Relational
        constraints are read from an optional ``"cross"`` key holding a list
        of ``{"left": ..., "op": ..., "right": ...}`` entries.
        """
        column_rules: dict[str, ColumnRule] = {}
        raw_cross = rules.get("cross", [])
        for col_name, col_config in rules.items():
            if col_name == "cross":
                continue
            integer_bounds: dict[str, int | None] = {}
            for bound in ("min_unique", "max_unique", "min_length", "max_length"):
                value = col_config.get(bound)
                if value is not None:
                    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                        raise ValueError(
                            f"{bound} for column '{col_name}' must be a non-negative integer"
                        )
                integer_bounds[bound] = value
            for lower, upper in (("min_unique", "max_unique"), ("min_length", "max_length")):
                if (
                    integer_bounds[lower] is not None
                    and integer_bounds[upper] is not None
                    and integer_bounds[lower] > integer_bounds[upper]
                ):
                    raise ValueError(
                        f"{lower} cannot exceed {upper} for column '{col_name}'"
                    )
            max_outlier_ratio = col_config.get("max_outlier_ratio")
            if max_outlier_ratio is not None:
                if (
                    isinstance(max_outlier_ratio, bool)
                    or not isinstance(max_outlier_ratio, (int, float))
                    or not 0.0 <= float(max_outlier_ratio) <= 1.0
                ):
                    raise ValueError(
                        f"max_outlier_ratio for column '{col_name}' must be between 0 and 1"
                    )
            percentile_fences = col_config.get("percentile_fences")
            if percentile_fences is not None:
                if (
                    isinstance(percentile_fences, (bool, str))
                    or not isinstance(percentile_fences, (list, tuple))
                    or len(percentile_fences) != 2
                ):
                    raise ValueError(
                        f"percentile_fences for column '{col_name}' must be a two-element list"
                    )
                parsed_fences: list[float] = []
                for quantile in percentile_fences:
                    if (
                        isinstance(quantile, bool)
                        or not isinstance(quantile, (int, float))
                        or not 0.0 <= float(quantile) <= 1.0
                    ):
                        raise ValueError(
                            f"percentile_fences for column '{col_name}' must "
                            "contain fractions between 0 and 1"
                        )
                    parsed_fences.append(float(quantile))
                if parsed_fences[0] >= parsed_fences[1]:
                    raise ValueError(
                        f"percentile_fences lower bound must be below the upper "
                        f"bound for column '{col_name}'"
                    )
                percentile_fences = tuple(parsed_fences)
            value_tolerance = col_config.get("value_tolerance", 0.0)
            if value_tolerance is not None:
                if (
                    isinstance(value_tolerance, bool)
                    or not isinstance(value_tolerance, (int, float))
                    or not math.isfinite(float(value_tolerance))
                    or float(value_tolerance) < 0.0
                ):
                    raise ValueError(
                        f"value_tolerance for column '{col_name}' must be a non-negative number"
                    )
            min_inclusive = col_config.get("min_inclusive", True)
            if not isinstance(min_inclusive, bool):
                raise ValueError(
                    f"min_inclusive for column '{col_name}' must be a boolean"
                )
            max_inclusive = col_config.get("max_inclusive", True)
            if not isinstance(max_inclusive, bool):
                raise ValueError(
                    f"max_inclusive for column '{col_name}' must be a boolean"
                )
            ignore_case = col_config.get("ignore_case", False)
            if not isinstance(ignore_case, bool):
                raise ValueError(
                    f"ignore_case for column '{col_name}' must be a boolean"
                )
            max_drift = col_config.get("max_drift")
            if max_drift is not None:
                if (
                    isinstance(max_drift, bool)
                    or not isinstance(max_drift, (int, float))
                    or float(max_drift) < 0.0
                ):
                    raise ValueError(
                        f"max_drift for column '{col_name}' must be a non-negative number"
                    )
            monotonic = col_config.get("monotonic")
            if monotonic is not None:
                if not isinstance(monotonic, str) or monotonic not in _MONOTONIC_MODES:
                    raise ValueError(
                        f"monotonic for column '{col_name}' must be one of "
                        f"{sorted(_MONOTONIC_MODES)}, got {monotonic!r}"
                    )
            max_zscore = col_config.get("max_zscore")
            if max_zscore is not None:
                if (
                    isinstance(max_zscore, bool)
                    or not isinstance(max_zscore, (int, float))
                    or not math.isfinite(float(max_zscore))
                    or float(max_zscore) <= 0.0
                ):
                    raise ValueError(
                        f"max_zscore for column '{col_name}' must be a positive number"
                    )
            min_date = col_config.get("min_date")
            max_date = col_config.get("max_date")
            for bound, label in ((min_date, "min_date"), (max_date, "max_date")):
                if bound is None:
                    continue
                if isinstance(bound, bool) or not isinstance(bound, str):
                    raise ValueError(
                        f"{label} for column '{col_name}' must be a date string"
                    )
                try:
                    pd.Timestamp(bound)
                except (ValueError, TypeError) as exc:
                    raise ValueError(
                        f"{label} for column '{col_name}' must be a parseable date: {exc}"
                    ) from exc
            if (
                min_date is not None
                and max_date is not None
                and pd.Timestamp(min_date) > pd.Timestamp(max_date)
            ):
                raise ValueError(
                    f"min_date cannot exceed max_date for column '{col_name}'"
                )
            no_future_dates = col_config.get("no_future_dates", False)
            if not isinstance(no_future_dates, bool):
                raise ValueError(
                    f"no_future_dates for column '{col_name}' must be a boolean"
                )
            raw_date_formats = col_config.get("date_formats")
            if raw_date_formats is not None:
                if (
                    isinstance(raw_date_formats, (bool, str))
                    or not isinstance(raw_date_formats, (list, tuple))
                    or not raw_date_formats
                    or not all(isinstance(fmt, str) for fmt in raw_date_formats)
                ):
                    raise ValueError(
                        f"date_formats for column '{col_name}' must be a "
                        "non-empty list of format strings"
                    )
                # The list supersedes the single-format key so an audit never
                # has to reconcile two conflicting contracts.
                parsed_date_formats = tuple(str(fmt) for fmt in raw_date_formats)
                parsed_date_format = None
            elif col_config.get("date_format") is not None:
                parsed_date_format = str(col_config["date_format"])
                parsed_date_formats = None
            else:
                parsed_date_format = None
                parsed_date_formats = None
            column_rules[col_name] = ColumnRule(
                name=col_name,
                dtype=str(col_config.get("dtype") or "").lower() or None if col_config.get("dtype") else None,
                min_value=col_config.get("min_value"),
                max_value=col_config.get("max_value"),
                min_inclusive=min_inclusive,
                max_inclusive=max_inclusive,
                value_tolerance=float(value_tolerance) if value_tolerance is not None else 0.0,
                allowed_values=col_config.get("allowed_values"),
                ignore_case=ignore_case,
                max_missing_ratio=col_config.get("max_missing_ratio"),
                pattern=str(col_config["pattern"]) if col_config.get("pattern") is not None else None,
                min_unique=integer_bounds["min_unique"],
                max_unique=integer_bounds["max_unique"],
                date_format=parsed_date_format,
                date_formats=parsed_date_formats,
                min_length=integer_bounds["min_length"],
                max_length=integer_bounds["max_length"],
                min_date=min_date,
                max_date=max_date,
                no_future_dates=no_future_dates,
                max_outlier_ratio=(
                    float(max_outlier_ratio)
                    if max_outlier_ratio is not None
                    else None
                ),
                percentile_fences=percentile_fences,
                max_drift=float(max_drift) if max_drift is not None else None,
                monotonic=monotonic,
                max_zscore=float(max_zscore) if max_zscore is not None else None,
            )
        cross_rules: list[CrossColumnRule] = []
        for entry in raw_cross:
            if not isinstance(entry, dict):
                raise ValueError("each cross-column rule must be an object")
            left = entry.get("left")
            right = entry.get("right")
            if not isinstance(left, str) or not isinstance(right, str):
                raise ValueError("cross-column rules need string 'left' and 'right' columns")
            missing_ok = entry.get("missing_ok", False)
            if not isinstance(missing_ok, bool):
                raise ValueError("missing_ok must be a boolean")
            cross_rules.append(
                CrossColumnRule(
                    left=left,
                    op=str(entry.get("op", "le")),
                    right=right,
                    missing_ok=missing_ok,
                )
            )
        return cls(columns=column_rules, cross=tuple(cross_rules))

    @classmethod
    def from_json(cls, path: str, *, profile: str | None = None) -> "ValidationRules":
        """Load rules from a JSON file.

        A file may hold several named rule sets under a top-level
        ``"profiles"`` object; ``profile`` picks one of them. A file without
        that section is one flat rule set and must not name a profile.
        """
        import json
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            raise ValueError("rules file must contain a JSON object")
        profiles = raw.get("profiles")
        if profiles is None:
            if profile is not None:
                raise ValueError(
                    f"profile '{profile}' was requested, but the rules file "
                    "has no profiles section"
                )
            return cls.from_dict(raw)
        if not isinstance(profiles, dict) or not profiles:
            raise ValueError(
                "'profiles' must be an object mapping profile names to rule sets"
            )
        available = ", ".join(sorted(str(name) for name in profiles))
        if profile is None:
            raise ValueError(
                f"rules file defines named profiles ({available}); "
                "pass --profile to choose one"
            )
        if profile not in profiles:
            raise ValueError(
                f"profile '{profile}' not found; available profiles: {available}"
            )
        selected = profiles[profile]
        if not isinstance(selected, dict):
            raise ValueError(f"profile '{profile}' must contain rule objects")
        return cls.from_dict(selected)

    @classmethod
    def infer(
        cls,
        data: pd.DataFrame,
        *,
        max_categories: int = 20,
        missing_tolerance: float = 0.0,
    ) -> "ValidationRules":
        """Infer a reusable validation contract from a baseline dataframe.

        Numeric columns receive observed bounds. Low-cardinality categorical
        columns receive an allowed-value set, while high-cardinality text
        columns retain only their inferred type and missingness allowance.
        """

        if max_categories < 1:
            raise ValueError("max_categories must be at least 1")
        if not 0.0 <= missing_tolerance <= 1.0:
            raise ValueError("missing_tolerance must be between 0 and 1")
        if data.columns.duplicated().any():
            raise ValueError("cannot infer rules from duplicate column names")

        inferred: dict[str, ColumnRule] = {}
        for name in data.columns:
            series = data[name]
            dtype = DatasetAuditor._infer_dtype(series)
            non_missing = series.dropna()
            min_value: float | None = None
            max_value: float | None = None
            allowed_values: list[str] | None = None

            if dtype == "numeric" and not non_missing.empty:
                numeric = pd.to_numeric(non_missing, errors="coerce").dropna()
                if not numeric.empty:
                    min_value = float(numeric.min())
                    max_value = float(numeric.max())
            elif non_missing.nunique() <= max_categories:
                allowed_values = sorted({str(value) for value in non_missing})

            inferred[str(name)] = ColumnRule(
                name=str(name),
                dtype=dtype,
                min_value=min_value,
                max_value=max_value,
                allowed_values=allowed_values,
                max_missing_ratio=min(
                    1.0, float(series.isna().mean()) + missing_tolerance
                ),
            )
        return cls(columns=inferred)

    def to_dict(self) -> dict[str, dict[str, object]]:
        """Serialize to a plain dictionary for JSON export."""
        result: dict[str, dict[str, object]] = {}
        for name, rule in self.columns.items():
            entry: dict[str, object] = {}
            for attr in (
                "dtype",
                "min_value",
                "max_value",
                "allowed_values",
                "max_missing_ratio",
                "pattern",
                "min_unique",
                "max_unique",
                "date_format",
                "min_length",
                "max_length",
                "min_date",
                "max_date",
                "max_outlier_ratio",
                "max_drift",
                "monotonic",
                "max_zscore",
            ):
                value = getattr(rule, attr)
                if value is not None:
                    entry[attr] = value
            if rule.percentile_fences is not None:
                entry["percentile_fences"] = list(rule.percentile_fences)
            if rule.date_formats is not None:
                entry["date_formats"] = list(rule.date_formats)
            if rule.ignore_case:
                entry["ignore_case"] = True
            if rule.no_future_dates:
                entry["no_future_dates"] = True
            if not rule.min_inclusive:
                entry["min_inclusive"] = False
            if not rule.max_inclusive:
                entry["max_inclusive"] = False
            if rule.value_tolerance:
                entry["value_tolerance"] = rule.value_tolerance
            result[name] = entry
        if self.cross:
            result["cross"] = [
                {"left": r.left, "op": r.op, "right": r.right}
                | ({"missing_ok": True} if r.missing_ok else {})
                for r in self.cross
            ]
        return result


@dataclass(frozen=True)
class DatasetBaseline:
    """Privacy-preserving column profile for monitoring future datasets."""

    rows: int
    column_profiles: dict[str, dict[str, object]]

    @classmethod
    def from_dataframe(cls, data: pd.DataFrame) -> "DatasetBaseline":
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas.DataFrame")
        return cls(
            rows=int(len(data)),
            column_profiles=DatasetAuditor._profile_columns(data),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "DatasetBaseline":
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read dataset baseline '{path}': {exc}") from exc
        if not isinstance(payload, dict) or not isinstance(
            payload.get("column_profiles"), dict
        ):
            raise ValueError("dataset baseline must contain column_profiles")
        return cls(
            rows=int(payload.get("rows", 0)),
            column_profiles=payload["column_profiles"],
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "rows": self.rows,
            "column_profiles": self.column_profiles,
        }

    def to_file(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return target

    def compare(
        self,
        data: pd.DataFrame,
        *,
        missing_ratio_delta: float = 0.10,
        mean_shift_std: float = 3.0,
    ) -> list[AuditIssue]:
        """Compare new data without retaining the baseline's raw records."""

        if missing_ratio_delta < 0 or mean_shift_std <= 0:
            raise ValueError("comparison thresholds must be positive")
        current = DatasetAuditor._profile_columns(data)
        issues: list[AuditIssue] = []
        baseline_names = set(self.column_profiles)
        current_names = set(current)
        for name in sorted(baseline_names - current_names):
            issues.append(
                AuditIssue(
                    check="baseline_schema",
                    severity="error",
                    message=f"Baseline column '{name}' is missing.",
                    column=name,
                )
            )
        for name in sorted(current_names - baseline_names):
            issues.append(
                AuditIssue(
                    check="baseline_schema",
                    severity="info",
                    message=f"New column '{name}' was added.",
                    column=name,
                )
            )
        for name in sorted(baseline_names & current_names):
            before = self.column_profiles[name]
            after = current[name]
            if before.get("dtype") != after.get("dtype"):
                issues.append(
                    AuditIssue(
                        check="baseline_dtype",
                        severity="error",
                        message=(
                            f"Column dtype changed from {before.get('dtype')} "
                            f"to {after.get('dtype')}."
                        ),
                        column=name,
                    )
                )
                continue
            before_count = max(int(before.get("count", 0)), 1)
            after_count = max(int(after.get("count", 0)), 1)
            before_missing = float(before.get("missing", 0)) / before_count
            after_missing = float(after.get("missing", 0)) / after_count
            delta = after_missing - before_missing
            if delta > missing_ratio_delta:
                issues.append(
                    AuditIssue(
                        check="baseline_missingness",
                        severity="warning",
                        message=f"Missing ratio increased by {delta:.1%}.",
                        column=name,
                        observed=after_missing,
                        threshold=before_missing + missing_ratio_delta,
                    )
                )
            if before.get("dtype") == "numeric":
                try:
                    baseline_mean = float(before["mean"])
                    current_mean = float(after["mean"])
                    baseline_std = float(before["std"])
                except (KeyError, TypeError, ValueError):
                    continue
                if baseline_std > 0:
                    shift = abs(current_mean - baseline_mean) / baseline_std
                    if shift > mean_shift_std:
                        issues.append(
                            AuditIssue(
                                check="baseline_mean_shift",
                                severity="warning",
                                message=f"Mean shifted by {shift:.2f} baseline standard deviations.",
                                column=name,
                                observed=shift,
                                threshold=mean_shift_std,
                            )
                        )
        return issues


def _checked_max_risk(max_risk: float | None) -> float | None:
    """Validate a risk-score ceiling handed to an exit-code gate."""

    if max_risk is None:
        return None
    if (
        isinstance(max_risk, bool)
        or not isinstance(max_risk, (int, float))
        or max_risk < 0
    ):
        raise ValueError("max_risk must be a non-negative number")
    return float(max_risk)


def _sarif_run_properties(report: "AuditReport") -> dict[str, object]:
    """Fold status, score, and any run stamps into SARIF run properties."""

    properties: dict[str, object] = {
        "auditStatus": report.status,
        "qualityScore": report.quality_score,
    }
    if report.audit_id:
        properties["auditId"] = report.audit_id
    if report.created_utc:
        properties["createdUtc"] = report.created_utc
    if report.config_hash:
        properties["configHash"] = report.config_hash
    return properties


@dataclass
class AuditReport:
    """Structured output from a dataset audit."""

    rows: int
    columns: int
    duplicate_rows: int
    duplicate_groups: list[dict[str, object]] = field(default_factory=list)
    missing_cells: int = 0
    missingness: dict[str, float] = field(default_factory=dict)
    label_distribution: dict[str, int] = field(default_factory=dict)
    drift_scores: dict[str, float] = field(default_factory=dict)
    column_profiles: dict[str, dict[str, object]] = field(default_factory=dict)
    issues: list[AuditIssue] = field(default_factory=list)
    risk_score: float = 0.0
    #: Provenance identifying the run that produced this report. All three
    #: stay unset until a caller stamps them, keeping library output stable.
    audit_id: str | None = None
    created_utc: str | None = None
    config_hash: str | None = None
    #: Variance inflation factor per numeric column. Empty unless the opt-in
    #: VIF check ran. ``None`` means perfect collinearity (infinite VIF).
    vif_scores: dict[str, float | None] = field(default_factory=dict)
    #: Per-feature association with the label. Empty unless the opt-in label
    #: leakage check ran. ``correlation`` is absolute Pearson r for numeric
    #: pairs; ``mutual_information`` is the fraction of label entropy the
    #: feature explains. ``None`` means that score does not apply.
    label_leakage_scores: dict[str, dict[str, float | None]] = field(default_factory=dict)
    #: Numeric columns that match in-sample categorical target means. Empty
    #: unless the opt-in target-encoding leakage check ran. Keys are
    #: ``"{feature}|{categorical}"`` with match correlation and MAE.
    target_encoding_leakage_scores: dict[str, dict[str, float | None]] = field(
        default_factory=dict
    )

    @property
    def status(self) -> str:
        # `info` findings (a new column, an outlier note) describe the dataset
        # rather than fault it, so they must not turn the status — and with it
        # the CLI exit code — into a failure.
        return "warn" if self.blocking_issues else "pass"

    @property
    def blocking_issues(self) -> list[AuditIssue]:
        """Issues that count against the dataset: errors and warnings."""

        return [issue for issue in self.issues if issue.severity in {"error", "warning"}]

    def gated_issues(self, fail_on: str = "warning") -> list[AuditIssue]:
        """Return findings that should fail a quality gate.

        ``warning`` preserves the default behavior where warnings and errors
        fail.  ``error`` is useful for exploratory or staged pipelines that
        want to surface warnings without stopping execution.
        """

        if fail_on not in {"warning", "error"}:
            raise ValueError("fail_on must be 'warning' or 'error'")
        severities = {"warning", "error"} if fail_on == "warning" else {"error"}
        return [issue for issue in self.issues if issue.severity in severities]

    def exit_code(
        self, fail_on: str = "warning", *, max_risk: float | None = None
    ) -> int:
        """Return the process exit code for a configurable quality gate.

        ``max_risk`` adds a weighted-score ceiling: the run fails when the
        risk score exceeds it even though every individual finding sits
        below ``fail_on``. Staged pipelines use it to tolerate scattered
        warnings but stop once they accumulate.
        """

        ceiling = _checked_max_risk(max_risk)
        if ceiling is not None and self.risk_score > ceiling:
            return 1
        return 1 if self.gated_issues(fail_on) else 0

    @property
    def quality_score(self) -> int:
        score = 100
        for issue in self.issues:
            if issue.severity == "error":
                score -= 15
            elif issue.severity == "warning":
                score -= 5
        return max(0, score)

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "status": self.status,
            "quality_score": self.quality_score,
            "risk_score": self.risk_score,
            "rows": self.rows,
            "columns": self.columns,
            "duplicate_rows": self.duplicate_rows,
            "missing_cells": self.missing_cells,
            "missingness": self.missingness,
            "label_distribution": self.label_distribution,
            "drift_scores": self.drift_scores,
            "column_profiles": self.column_profiles,
            "issues": [issue.__dict__ for issue in self.issues],
            "rule_cooccurrence": self.rule_cooccurrence(),
            "outlier_summary": self.outlier_summary(),
            "vif_scores": self.vif_scores,
            "label_leakage_scores": self.label_leakage_scores,
            "target_encoding_leakage_scores": self.target_encoding_leakage_scores,
        }
        if any((self.audit_id, self.created_utc, self.config_hash)):
            payload["meta"] = {
                "audit_id": self.audit_id,
                "created_utc": self.created_utc,
                "config_hash": self.config_hash,
            }
        return payload

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def to_sarif(self, *, artifact_uri: str = "dataset") -> str:
        """Serialize findings as a SARIF 2.1.0 log for CI integrations."""

        checks = sorted({issue.check for issue in self.issues})
        rules = [
            {
                "id": check,
                "name": check.replace("_", " ").title(),
                "shortDescription": {"text": f"Dataset audit check: {check}"},
            }
            for check in checks
        ]
        levels = {"error": "error", "warning": "warning", "info": "note"}
        results: list[dict[str, object]] = []
        for issue in self.issues:
            properties: dict[str, object] = {}
            if issue.column is not None:
                properties["column"] = issue.column
            if issue.observed is not None:
                properties["observed"] = issue.observed
            if issue.threshold is not None:
                properties["threshold"] = issue.threshold
            result: dict[str, object] = {
                "ruleId": issue.check,
                "level": levels.get(issue.severity, "warning"),
                "message": {"text": issue.message},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": artifact_uri}
                        }
                    }
                ],
            }
            if properties:
                result["properties"] = properties
            results.append(result)

        payload = {
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "version": "2.1.0",
            "runs": [
                {
                    "tool": {
                        "driver": {
                            "name": "dataset-audit-kit",
                            "informationUri": (
                                "https://github.com/Muhtasim-Munif-Fahim/"
                                "dataset-audit-kit"
                            ),
                            "rules": rules,
                        }
                    },
                    "results": results,
                    "properties": _sarif_run_properties(self),
                }
            ],
        }
        return json.dumps(payload, indent=2, sort_keys=True)

    def to_junit_xml(self, *, suite_name: str = "dataset-audit") -> str:
        """Serialize audit findings as JUnit XML for CI test reporters."""

        blocking = self.blocking_issues
        cases = self.issues or [
            AuditIssue(check="audit", severity="info", message="No issues found.")
        ]
        suite = ElementTree.Element(
            "testsuite",
            {
                "name": suite_name,
                "tests": str(len(cases)),
                "failures": str(len(blocking)),
                "skipped": str(sum(issue.severity == "info" for issue in self.issues)),
            },
        )
        properties = ElementTree.SubElement(suite, "properties")
        ElementTree.SubElement(
            properties, "property", {"name": "status", "value": self.status}
        )
        ElementTree.SubElement(
            properties,
            "property",
            {"name": "quality_score", "value": str(self.quality_score)},
        )
        for issue in cases:
            name = issue.check if issue.column is None else f"{issue.check}[{issue.column}]"
            case = ElementTree.SubElement(
                suite, "testcase", {"classname": "dataset_audit", "name": name}
            )
            if issue.severity in {"error", "warning"}:
                failure = ElementTree.SubElement(
                    case, "failure", {"type": issue.severity, "message": issue.message}
                )
                failure.text = issue.message
            elif self.issues:
                ElementTree.SubElement(case, "skipped", {"message": issue.message})
        return ElementTree.tostring(suite, encoding="unicode")

    def to_csv(self) -> str:
        """Serialize each finding as one flat CSV row.

        JSON and HTML are useful for people, while a flat findings table is
        easier for CI jobs and spreadsheet tools to consume. A clean audit
        still emits the header so downstream jobs can rely on a stable schema.
        """

        fields = ["severity", "check", "column", "message", "observed", "threshold"]
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for issue in self.issues:
            writer.writerow(
                {
                    "severity": issue.severity,
                    "check": issue.check,
                    "column": issue.column or "",
                    "message": issue.message,
                    "observed": "" if issue.observed is None else issue.observed,
                    "threshold": "" if issue.threshold is None else issue.threshold,
                }
            )
        return output.getvalue()

    def to_jsonl(self) -> str:
        """Serialize each finding as one JSON object per line (NDJSON).

        Unlike ``to_json``, which nests findings inside the full report, every
        line here is a standalone finding in the same shape as the ``issues``
        array of the JSON report, so a downstream job can stream the file line
        by line instead of parsing a nested document. A clean audit emits an
        empty file, which is the JSONL convention for zero records.
        """

        return "".join(
            json.dumps(issue.__dict__) + "\n" for issue in self.issues
        )

    def to_yaml(self, *, indent: int = 2) -> str:
        """Serialize the report as YAML for pipeline-consumption.

        Uses the same payload as :meth:`to_dict`, so the output is stable
        across JSON and YAML consumers. Requires PyYAML.
        """

        import yaml

        return yaml.safe_dump(self.to_dict(), sort_keys=True, indent=indent, default_flow_style=False)

    def to_markdown(self) -> str:
        lines = [
            "# Dataset Audit Report",
            "",
            f"- Status: **{self.status}**",
            f"- Quality score: **{self.quality_score}/100**",
            f"- Rows: **{self.rows}**",
            f"- Columns: **{self.columns}**",
            f"- Duplicate rows: **{self.duplicate_rows}**",
            f"- Missing cells: **{self.missing_cells}**",
        ]

        if self.column_profiles:
            lines.extend(["", "## Column profiles"])
            for col, profile in self.column_profiles.items():
                dtype = profile.get("dtype", "?")
                count = profile.get("count", "?")
                missing_pct = f"{float(profile.get('missing', 0)) / max(int(count), 1) * 100:.1f}%" if count else "?"
                lines.append(f"\n### {col} ({dtype})")
                lines.append(f"- Count: {count}, Missing: {profile.get('missing', 0)} ({missing_pct}), Unique: {profile.get('unique', '?')}")
                if dtype == "numeric":
                    lines.append(f"- Range: {profile.get('min', '?')} - {profile.get('max', '?')}")
                    lines.append(
                        f"- Mean: {_format_stat(profile.get('mean'))}, "
                        f"Std: {_format_stat(profile.get('std'))}"
                    )
                    lines.append(f"- Quartiles: Q1={profile.get('q25', '?')} Q2={profile.get('q50', '?')} Q3={profile.get('q75', '?')}")
                    if profile.get("outliers_iqr") is not None:
                        lines.append(
                            f"- IQR outliers: {profile.get('outliers_iqr', 0)} "
                            f"({float(profile.get('outlier_ratio') or 0.0):.1%})"
                        )
                elif dtype == "datetime":
                    lines.append(f"- Range: {profile.get('min', '?')} - {profile.get('max', '?')}")
                    lines.append(f"- Mean: {profile.get('mean', '?')}")
                    std_s = profile.get("std_seconds")
                    if std_s is not None:
                        lines.append(f"- Std: {_format_stat(std_s)} seconds")
                    rng_s = profile.get("range_seconds")
                    if rng_s is not None:
                        lines.append(f"- Span: {_format_stat(rng_s)} seconds")
                elif dtype == "categorical":
                    top_val = profile.get("top", "?")
                    top_freq = profile.get("freq", "?")
                    lines.append(f"- Top value: {top_val} ({top_freq})")
                    if "entropy" in profile:
                        lines.append(
                            f"- Entropy: {_format_stat(profile.get('entropy'))} "
                            f"(normalized: {_format_stat(profile.get('normalized_entropy'))})"
                        )

        if self.label_distribution:
            lines.extend(["", "## Label distribution"])
            for label, count in self.label_distribution.items():
                lines.append(f"- `{label}`: {count}")

        if self.missingness:
            lines.extend(["", "## Missingness"])
            for column, ratio in self.missingness.items():
                lines.append(f"- `{column}`: {ratio:.1%}")

        if self.drift_scores:
            lines.extend(["", "## Drift scores"])
            for column, score in self.drift_scores.items():
                lines.append(f"- `{column}`: {score:.3f}")

        outlier_rows = [
            row
            for row in self.outlier_detail_report(
                top=max(len(self.column_profiles), 1), min_ratio=0.0
            )
            if int(row.get("outliers") or 0) > 0
        ]
        if outlier_rows:
            lines.extend(["", "## Outliers"])
            for row in outlier_rows:
                lines.append(
                    f"- `{row['column']}`: {row['outliers']} IQR outlier(s) "
                    f"({float(row['outlier_ratio']):.1%} of values); "
                    f"fences [{_format_stat(row['lower_fence'])}, "
                    f"{_format_stat(row['upper_fence'])}]"
                )

        if self.vif_scores:
            lines.extend(["", "## Variance inflation factors"])
            for column, score in _sorted_vif_items(self.vif_scores):
                lines.append(f"- `{column}`: {_format_vif(score)}")

        if self.label_leakage_scores:
            lines.extend(["", "## Label leakage"])
            for column, score in _sorted_leakage_items(self.label_leakage_scores):
                lines.append(
                    f"- `{column}`: |r|={_format_association(score.get('correlation'))}, "
                    f"mutual information={_format_association(score.get('mutual_information'))}"
                )

        if self.target_encoding_leakage_scores:
            lines.extend(["", "## Target-encoding leakage"])
            items = sorted(
                self.target_encoding_leakage_scores.items(),
                key=lambda item: (
                    -(item[1].get("match_correlation") or 0.0),
                    item[0],
                ),
            )
            for key, score in items:
                lines.append(
                    f"- `{key}`: match |r|={_format_association(score.get('match_correlation'))}, "
                    f"MAE={_format_association(score.get('match_mae'))}"
                )

        if self.issues:
            lines.extend(["", "## Issues"])
            for issue in self.issues:
                parts = [f"- **{issue.severity.upper()}**", f"`{issue.check}`", issue.message]
                if issue.column:
                    parts.insert(2, f"column `{issue.column}`")
                lines.append(" ".join(parts))

            # Summary counts by check type
            from collections import Counter
            check_counts = Counter(i.check for i in self.issues)
            lines.append("")
            lines.append("*Issue summary:*")
            for check, count in check_counts.most_common():
                lines.append(f"  - `{check}`: {count} issue(s)")
        else:
            lines.extend(["", "_No issues found._"])

        rule_cooccurrence = self.rule_cooccurrence()
        if rule_cooccurrence:
            lines.extend(["", "## Rule co-occurrence"])
            lines.append(
                "Columns flagged by more than one check, and the counts behind each pair:"
            )
            for entry in rule_cooccurrence:
                checks = ", ".join(f"`{check}`" for check in entry["checks"])
                lines.append(
                    f"- **{entry['column']}**: {entry['findings']} finding(s) across {checks}"
                )
                for pair in entry["pairs"]:
                    left, right = pair["checks"]
                    lines.append(
                        f"  - `{left}` ({pair['counts'][left]}) & `{right}` ({pair['counts'][right]})"
                    )

        return "\n".join(lines)

    def to_html(self) -> str:
        """Render the report as a standalone HTML document."""

        def esc(value: object) -> str:
            return html.escape(str(value), quote=True)

        issue_rows = []
        if self.issues:
            for issue in self.issues:
                issue_rows.append(
                    "<tr>"
                    f"<td>{esc(issue.severity.upper())}</td>"
                    f"<td>{esc(issue.check)}</td>"
                    f"<td>{esc(issue.column or '')}</td>"
                    f"<td>{esc(issue.message)}</td>"
                    f"<td>{esc(issue.observed if issue.observed is not None else '')}</td>"
                    f"<td>{esc(issue.threshold if issue.threshold is not None else '')}</td>"
                    "</tr>"
                )
        else:
            issue_rows.append('<tr><td colspan="6"><em>No issues found.</em></td></tr>')

        missingness_rows = []
        for column, ratio in self.missingness.items():
            missingness_rows.append(f"<tr><td>{esc(column)}</td><td>{ratio:.1%}</td></tr>")

        drift_rows = []
        for column, score in self.drift_scores.items():
            drift_rows.append(f"<tr><td>{esc(column)}</td><td>{score:.3f}</td></tr>")

        label_rows = []
        label_total = sum(self.label_distribution.values())
        label_peak = max(self.label_distribution.values(), default=0)
        for label, count in self.label_distribution.items():
            share = count / label_total if label_total else 0.0
            # Bars are scaled against the largest class, so the smallest class
            # stays visible instead of collapsing to nothing.
            width = (count / label_peak * 100) if label_peak else 0.0
            label_rows.append(
                f"<tr><td>{esc(label)}</td><td>{count}</td>"
                f"<td>{share:.1%}</td>"
                f'<td class="bar-cell">'
                f'<span class="bar" style="width:{width:.2f}%"'
                f' title="{esc(label)}: {count} ({share:.1%})"></span>'
                f"</td></tr>"
            )

        meta_parts = []
        if self.audit_id:
            meta_parts.append(f"Audit ID <code>{esc(self.audit_id)}</code>")
        if self.created_utc:
            meta_parts.append(f"Generated {esc(self.created_utc)}")
        if self.config_hash:
            meta_parts.append(f"Config hash <code>{esc(self.config_hash)}</code>")
        meta_line = (
            [f'<p class="muted">{" &middot; ".join(meta_parts)}</p>']
            if meta_parts
            else []
        )

        sections = [
            "<!doctype html>",
            "<html lang=\"en\">",
            "<head>",
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            "<title>Dataset Audit Report</title>",
            "<style>",
            "body{font-family:system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;margin:32px;line-height:1.5;color:#1f2937;background:#f8fafc;}",
            "main{max-width:960px;margin:0 auto;background:#fff;border:1px solid #e5e7eb;border-radius:16px;padding:32px;box-shadow:0 8px 24px rgba(15,23,42,.06);}",
            "h1,h2{line-height:1.2;}",
            "table{width:100%;border-collapse:collapse;margin:12px 0 24px;}",
            "th,td{border:1px solid #e5e7eb;padding:10px 12px;text-align:left;vertical-align:top;}",
            "th{background:#f9fafb;}",
            ".metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:16px 0 24px;}",
            ".metric{border:1px solid #e5e7eb;border-radius:12px;padding:12px;background:#f9fafb;}",
            ".metric strong{display:block;font-size:1.4rem;margin-top:4px;}",
            ".pass{color:#166534;}",
            ".warn{color:#b45309;}",
            ".muted{color:#6b7280;}",
            # Label distribution bars: pure CSS, no scripts or images, so the
            # report stays a single self-contained file that opens offline.
            ".label-table td:nth-child(2),.label-table td:nth-child(3){text-align:right;white-space:nowrap;}",
            ".label-table .bar-cell{width:55%;padding:10px 12px;}",
            ".bar{display:block;height:14px;min-width:2px;border-radius:7px;background:linear-gradient(90deg,#2563eb,#60a5fa);}",
            "@media print{.bar{background:#2563eb;-webkit-print-color-adjust:exact;print-color-adjust:exact;}}",
            "</style>",
            "</head>",
            "<body>",
            "<main>",
            "<h1>Dataset Audit Report</h1>",
            f'<p class="muted">Status: <strong class="{esc(self.status)}">{esc(self.status)}</strong></p>',
            *meta_line,
            '<div class="metrics">',
            f'<div class="metric"><span>Rows</span><strong>{self.rows}</strong></div>',
            f'<div class="metric"><span>Columns</span><strong>{self.columns}</strong></div>',
            f'<div class="metric"><span>Duplicate rows</span><strong>{self.duplicate_rows}</strong></div>',
            f'<div class="metric"><span>Missing cells</span><strong>{self.missing_cells}</strong></div>',
            f'<div class="metric"><span>Quality score</span><strong>{self.quality_score}/100</strong></div>',
            "</div>",
        ]

        if label_rows:
            sections.extend([
                "<h2>Label distribution</h2>",
                '<table class="label-table"><thead><tr><th>Label</th><th>Count</th>'
                '<th>Share</th><th>Distribution</th></tr></thead><tbody>',
                *label_rows,
                "</tbody></table>",
            ])

        if missingness_rows:
            sections.extend([
                "<h2>Missingness</h2>",
                "<table><thead><tr><th>Column</th><th>Missing share</th></tr></thead><tbody>",
                *missingness_rows,
                "</tbody></table>",
            ])

        if self.column_profiles:
            profile_sections = ["<h2>Column profiles</h2>"]
            for col, profile in self.column_profiles.items():
                dtype = profile.get("dtype", "?")
                profile_sections.append(
                    f"<details><summary>{esc(col)} ({dtype})</summary>"
                    f"<table>"
                    f"<tr><td>Count</td><td>{profile.get('count', '?')}</td></tr>"
                    f"<tr><td>Missing</td><td>{profile.get('missing', 0)}</td></tr>"
                    f"<tr><td>Unique</td><td>{profile.get('unique', '?')}</td></tr>"
                )
                if dtype == "numeric":
                    # A column that is entirely missing has no statistics at
                    # all, so every value goes through _format_stat rather than
                    # a bare float format that would raise on the placeholder.
                    profile_sections.extend([
                        f"<tr><td>Min</td><td>{esc(_format_stat(profile.get('min')))}</td></tr>",
                        f"<tr><td>Max</td><td>{esc(_format_stat(profile.get('max')))}</td></tr>",
                        f"<tr><td>Mean</td><td>{esc(_format_stat(profile.get('mean')))}</td></tr>",
                        f"<tr><td>Std</td><td>{esc(_format_stat(profile.get('std')))}</td></tr>",
                        f"<tr><td>Q1</td><td>{esc(_format_stat(profile.get('q25')))}</td></tr>",
                        f"<tr><td>Q2 (median)</td><td>{esc(_format_stat(profile.get('q50')))}</td></tr>",
                        f"<tr><td>Q3</td><td>{esc(_format_stat(profile.get('q75')))}</td></tr>",
                        f"<tr><td>IQR outliers</td><td>{esc(profile.get('outliers_iqr', 0))} "
                        f"({float(profile.get('outlier_ratio') or 0.0):.1%})</td></tr>",
                    ])
                elif dtype == "datetime":
                    profile_sections.extend([
                        f"<tr><td>Min</td><td>{esc(profile.get('min', '?'))}</td></tr>",
                        f"<tr><td>Max</td><td>{esc(profile.get('max', '?'))}</td></tr>",
                        f"<tr><td>Mean</td><td>{esc(profile.get('mean', '?'))}</td></tr>",
                        f"<tr><td>Std (seconds)</td><td>{esc(_format_stat(profile.get('std_seconds')))}</td></tr>",
                        f"<tr><td>Span (seconds)</td><td>{esc(_format_stat(profile.get('range_seconds')))}</td></tr>",
                    ])
                elif dtype == "categorical":
                    top_val = profile.get("top", "?")
                    top_freq = profile.get("freq", "?")
                    profile_sections.extend([
                        f"<tr><td>Top value</td><td>{esc(str(top_val))} ({top_freq})</td></tr>",
                    ])
                    if "entropy" in profile:
                        profile_sections.extend([
                            f"<tr><td>Entropy</td><td>{esc(_format_stat(profile.get('entropy')))}</td></tr>",
                            f"<tr><td>Normalized entropy</td><td>{esc(_format_stat(profile.get('normalized_entropy')))}</td></tr>",
                        ])
                profile_sections.append("</table></details>")
            sections.extend(profile_sections)

        if drift_rows:
            sections.extend([
                "<h2>Drift scores</h2>",
                "<table><thead><tr><th>Column</th><th>Score</th></tr></thead><tbody>",
                *drift_rows,
                "</tbody></table>",
            ])

        outlier_html_rows: list[str] = []
        for row in self.outlier_detail_report(
            top=max(len(self.column_profiles), 1), min_ratio=0.0
        ):
            if int(row.get("outliers") or 0) <= 0:
                continue
            outlier_html_rows.append(
                "<tr>"
                f"<td>{esc(row['column'])}</td>"
                f"<td>{esc(row['outliers'])}</td>"
                f"<td>{float(row['outlier_ratio']):.1%}</td>"
                f"<td>{esc(_format_stat(row['lower_fence']))}</td>"
                f"<td>{esc(_format_stat(row['upper_fence']))}</td>"
                "</tr>"
            )
        if outlier_html_rows:
            sections.extend([
                "<h2>Outliers</h2>",
                "<table><thead><tr><th>Column</th><th>IQR outliers</th>"
                "<th>Ratio</th><th>Lower fence</th><th>Upper fence</th>"
                "</tr></thead><tbody>",
                *outlier_html_rows,
                "</tbody></table>",
            ])

        if self.vif_scores:
            vif_html_rows = [
                "<tr>"
                f"<td>{esc(column)}</td>"
                f"<td>{esc(_format_vif(score))}</td>"
                "</tr>"
                for column, score in _sorted_vif_items(self.vif_scores)
            ]
            sections.extend([
                "<h2>Variance inflation factors</h2>",
                "<table><thead><tr><th>Column</th><th>VIF</th></tr></thead><tbody>",
                *vif_html_rows,
                "</tbody></table>",
            ])

        if self.label_leakage_scores:
            leakage_html_rows = [
                "<tr>"
                f"<td>{esc(column)}</td>"
                f"<td>{esc(_format_association(score.get('correlation')))}</td>"
                f"<td>{esc(_format_association(score.get('mutual_information')))}</td>"
                "</tr>"
                for column, score in _sorted_leakage_items(self.label_leakage_scores)
            ]
            sections.extend([
                "<h2>Label leakage</h2>",
                "<table><thead><tr><th>Column</th><th>|correlation|</th>"
                "<th>Mutual information</th></tr></thead><tbody>",
                *leakage_html_rows,
                "</tbody></table>",
            ])

        rule_cooccurrence = self.rule_cooccurrence()
        if rule_cooccurrence:
            cooccurrence_rows: list[str] = []
            for entry in rule_cooccurrence:
                for pair in entry["pairs"]:
                    left, right = pair["checks"]
                    cooccurrence_rows.append(
                        "<tr>"
                        f"<td>{esc(entry['column'])}</td>"
                        f"<td>{esc(left)}</td>"
                        f"<td>{pair['counts'][left]}</td>"
                        f"<td>{esc(right)}</td>"
                        f"<td>{pair['counts'][right]}</td>"
                        "</tr>"
                    )
            sections.extend([
                "<h2>Rule co-occurrence</h2>",
                "<table><thead><tr><th>Column</th><th>Check</th>"
                "<th>Findings</th><th>Check</th><th>Findings</th></tr></thead><tbody>",
                *cooccurrence_rows,
                "</tbody></table>",
            ])

        sections.extend([
            "<h2>Issues</h2>",
            '<table><thead><tr><th>Severity</th><th>Check</th><th>Column</th><th>Message</th><th>Observed</th><th>Threshold</th></tr></thead><tbody>',
            *issue_rows,
            "</tbody></table>",
            "</main>",
            "</body>",
            "</html>",
        ])
        return "\n".join(sections)


    @property
    def fix_suggestions(self) -> list[dict[str, str]]:
        """Generate actionable fix suggestions for each issue in the report."""
        suggestions: list[dict[str, str]] = []
        seen: set[str] = set()

        for issue in self.issues:
            key = f"{issue.check}:{issue.column or ''}"
            if key in seen:
                continue
            seen.add(key)

            suggestion: dict[str, str] = {
                "issue": issue.message,
                "severity": issue.severity,
            }

            if issue.check == "duplicates":
                suggestion["action"] = "drop_duplicates"
                suggestion["code"] = "df = df.drop_duplicates()"
                suggestion["description"] = "Remove duplicate rows from the dataset."
            elif issue.check == "missingness":
                col = issue.column or ""
                suggestion["action"] = "impute_median"
                suggestion["code"] = f"df['{col}'] = df['{col}'].fillna(df['{col}'].median())"
                suggestion["description"] = f"Impute missing values in '{col}' with the median."
            elif issue.check == "schema" and "Missing expected columns" in issue.message:
                suggestion["action"] = "add_columns"
                suggestion["code"] = "df = df.reindex(columns=expected_columns)"
                suggestion["description"] = "Add missing columns with NaN values."
            elif issue.check == "schema" and "Unexpected columns" in issue.message:
                suggestion["action"] = "drop_columns"
                suggestion["code"] = "df = df[expected_columns]"
                suggestion["description"] = "Drop columns not in the expected schema."
            elif issue.check == "rule" and "above maximum" in issue.message:
                suggestion["action"] = "clip_values"
                col = issue.column or ""
                suggestion["code"] = f"df['{col}'] = df['{col}'].clip(upper=max_value)"
                suggestion["description"] = f"Clip values in '{col}' to the allowed maximum."
            elif issue.check == "rule" and "below minimum" in issue.message:
                suggestion["action"] = "clip_values"
                col = issue.column or ""
                suggestion["code"] = f"df['{col}'] = df['{col}'].clip(lower=min_value)"
                suggestion["description"] = f"Clip values in '{col}' to the allowed minimum."
            elif issue.check == "rule" and "Unexpected values" in issue.message:
                suggestion["action"] = "replace_values"
                col = issue.column or ""
                suggestion["code"] = f"df['{col}'] = df['{col}'].where(df['{col}'].isin(allowed_values), other=default)"
                suggestion["description"] = f"Replace unexpected values in '{col}' with a default."
            elif issue.check == "rule" and "missing column" in issue.message:
                suggestion["action"] = "remove_rule"
                col = issue.column or ""
                suggestion["code"] = f"# Remove rule for '{col}' from rules config"
                suggestion["description"] = f"Column '{col}' defined in rules but not in dataset."
            elif issue.check == "labels" and "missing label" in issue.message:
                suggestion["action"] = "drop_missing_labels"
                col = issue.column or ""
                suggestion["code"] = f"df = df.dropna(subset=['{col}'])"
                suggestion["description"] = f"Drop rows with missing label values in '{col}'."
            elif issue.check == "labels" and "imbalanced" in issue.message:
                suggestion["action"] = "resample"
                col = issue.column or ""
                suggestion["code"] = "# Consider stratified sampling or class weighting"
                suggestion["description"] = f"Address label imbalance in '{col}' via resampling or weighting."
            elif issue.check in {"drift", "psi", "ks_drift"}:
                suggestion["action"] = "investigate_drift"
                suggestion["code"] = "# Review data pipeline for distribution shift source"
                suggestion["description"] = "Investigate root cause of distribution drift."
            elif issue.check == "correlation_drift":
                suggestion["action"] = "investigate_correlation_shift"
                suggestion["code"] = "# Compare feature generation logic between reference and current"
                suggestion["description"] = "Investigate pairwise correlation structure change."
            elif issue.check == "uniqueness":
                col = issue.column or ""
                suggestion["action"] = "deduplicate_column"
                suggestion["code"] = f"df = df.drop_duplicates(subset=['{col}'])"
                suggestion["description"] = f"Remove rows with duplicate values in '{col}'."
            elif issue.check == "outliers":
                col = issue.column or ""
                suggestion["action"] = "winsorize"
                suggestion["code"] = (
                    f"q1, q3 = df['{col}'].quantile(0.25), df['{col}'].quantile(0.75)\n"
                    f"iqr = q3 - q1\n"
                    f"df['{col}'] = df['{col}'].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)"
                )
                suggestion["description"] = (
                    f"Clip extreme values in '{col}' to the IQR fences, or investigate them."
                )
            elif issue.check == "vif":
                col = issue.column or ""
                suggestion["action"] = "drop_collinear"
                suggestion["code"] = f"df = df.drop(columns=['{col}'])"
                suggestion["description"] = (
                    f"Drop '{col}' or another numeric column in the collinear "
                    "set before fitting a linear model."
                )
            elif issue.check == "label_leakage":
                col = issue.column or ""
                suggestion["action"] = "drop_leaking_feature"
                suggestion["code"] = f"df = df.drop(columns=['{col}'])"
                suggestion["description"] = (
                    f"Drop '{col}' before training; it tracks the label closely "
                    "enough to leak the target into the features."
                )
            elif issue.check == "target_encoding_leakage":
                col = issue.column or ""
                suggestion["action"] = "refit_target_encoding_out_of_fold"
                suggestion["code"] = (
                    f"# Recompute target encoding for '{col}' with out-of-fold "
                    "means only\n"
                    "# (e.g. leave-one-out or K-fold) before joining it back."
                )
                suggestion["description"] = (
                    f"'{col}' matches in-sample category target means; refit "
                    "with out-of-fold / leave-one-out encodings to avoid leakage."
                )
            else:
                suggestion["action"] = "manual_review"
                suggestion["code"] = "# No automated fix available"
                suggestion["description"] = "Manual review required."

            suggestions.append(suggestion)

        return suggestions

    def rule_cooccurrence(self) -> list[dict[str, object]]:
        """Surface check pairs that fire together on the same column.

        A column flagged by several checks at once often means the checks are
        redundant or coupled: a ``rule`` bound that sits inside the missingness
        threshold fires on the same rows, so the user is warned twice about one
        underlying problem. Grouping findings by column and listing every check
        pair makes that coupling visible so the contract can be simplified.

        Only columns flagged by two or more distinct checks are included. The
        output is fully sorted, so it is stable across runs.
        """
        from collections import Counter

        by_column: dict[str, "Counter[str]"] = {}
        for issue in self.issues:
            if issue.column is None:
                continue
            if issue.column not in by_column:
                by_column[issue.column] = Counter()
            by_column[issue.column][issue.check] += 1

        result: list[dict[str, object]] = []
        for column in sorted(by_column):
            counts = by_column[column]
            if len(counts) < 2:
                continue
            checks = sorted(counts)
            pairs: list[dict[str, object]] = []
            for i, left in enumerate(checks):
                for right in checks[i + 1 :]:
                    pairs.append(
                        {
                            "checks": [left, right],
                            "counts": {left: counts[left], right: counts[right]},
                        }
                    )
            result.append(
                {
                    "column": column,
                    "checks": checks,
                    "findings": int(sum(counts.values())),
                    "pairs": pairs,
                }
            )
        return result

    def outlier_summary(
        self,
        *,
        top: int = 5,
        threshold: float = 0.05,
    ) -> list[dict[str, object]]:
        """Rank numeric columns by their IQR-based outlier ratio.

        Surfaces the columns most contaminated by IQR-flagged outliers so the
        audit consumer can see which fields would benefit from outlier
        treatment before modeling. Columns with no IQR outlier ratio in their
        profile (non-numeric or absent) are skipped, as are columns whose
        outlier ratio falls below ``threshold``. Returned rows are sorted by
        ``outlier_ratio`` descending then by ``outliers_iqr`` descending so
        ties are stable. ``top`` is clamped to a positive integer; ``top=0``
        raises ``ValueError``.
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")
        if (
            not isinstance(threshold, (int, float))
            or isinstance(threshold, bool)
            or not 0.0 <= float(threshold) <= 1.0
        ):
            raise ValueError("threshold must be a number between 0 and 1")

        rows: list[dict[str, object]] = []
        for column, profile in self.column_profiles.items():
            ratio = profile.get("outlier_ratio")
            count = profile.get("outliers_iqr")
            if ratio is None or count is None:
                continue
            if profile.get("dtype") != "numeric":
                continue
            ratio_f = float(ratio)
            if ratio_f < float(threshold):
                continue
            rows.append(
                {
                    "column": column,
                    "outliers_iqr": int(count),
                    "outlier_ratio": ratio_f,
                    "non_null": int(profile.get("count", 0)) - int(profile.get("missing", 0)),
                    "q1": profile.get("q25"),
                    "q3": profile.get("q75"),
                    "mean": profile.get("mean"),
                    "std": profile.get("std"),
                }
            )
        rows.sort(key=lambda row: (-float(row["outlier_ratio"]), -int(row["outliers_iqr"]), row["column"]))
        return rows[:top]

    def correlation_summary(
        self,
        *,
        top: int = 10,
        min_correlation: float = 0.0,
    ) -> list[dict[str, object]]:
        """Surface highly correlated numeric column pairs from the audit report.

        Extracts the redundancy findings already captured during the audit
        pass (column pairs whose absolute Pearson correlation exceeded the
        configured ``correlation_threshold``) and presents them as a
        structured, sorted table. Only findings whose correlation meets
        ``min_correlation`` are returned, so callers can widen or narrow the
        lens without re-running the audit. Results are sorted by descending
        correlation then alphabetically by column pair, making the most
        redundant features appear first.

        Parameters
        ----------
        top:
            Maximum number of pairs to return (must be a positive integer).
        min_correlation:
            Minimum absolute correlation for a pair to be included (0.0–1.0).
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")
        if (
            not isinstance(min_correlation, (int, float))
            or isinstance(min_correlation, bool)
            or not 0.0 <= float(min_correlation) <= 1.0
        ):
            raise ValueError("min_correlation must be a number between 0 and 1")

        rows: list[dict[str, object]] = []
        for issue in self.issues:
            if issue.check != "redundancy":
                continue
            r = float(issue.observed) if issue.observed is not None else 0.0
            if r < float(min_correlation):
                continue
            cols = issue.message.split("'")[1::2]
            if len(cols) != 2:
                continue
            col_a, col_b = sorted(cols)
            rows.append(
                {
                    "column_a": col_a,
                    "column_b": col_b,
                    "correlation": r,
                    "threshold": issue.threshold,
                    "message": issue.message,
                }
            )
        rows.sort(key=lambda row: (-float(row["correlation"]), row["column_a"], row["column_b"]))
        return rows[:top]

    def missingness_report(
        self,
        *,
        top: int = 20,
        min_ratio: float = 0.0,
    ) -> list[dict[str, object]]:
        """Surface columns with the highest missing-value ratios.

        Reads the per-column missing ratios recorded during the audit pass
        (``self.missingness``) and joins them with the column profiles so the
        caller gets the absolute missing count alongside the ratio, dtype, and
        total row count. Results are sorted by descending missing ratio then
        alphabetically by column name for stable output.

        Parameters
        ----------
        top:
            Maximum number of columns to return (must be a positive integer).
        min_ratio:
            Only include columns whose missing ratio is at least this value
            (0.0–1.0).
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")
        if (
            not isinstance(min_ratio, (int, float))
            or isinstance(min_ratio, bool)
            or not 0.0 <= float(min_ratio) <= 1.0
        ):
            raise ValueError("min_ratio must be a number between 0 and 1")

        rows: list[dict[str, object]] = []
        for column, ratio in self.missingness.items():
            ratio_f = float(ratio)
            if ratio_f < float(min_ratio):
                continue
            profile = self.column_profiles.get(column, {})
            rows.append(
                {
                    "column": column,
                    "missing_ratio": ratio_f,
                    "missing_count": int(profile.get("missing", 0)),
                    "total_rows": int(profile.get("count", self.rows)),
                    "dtype": str(profile.get("dtype", "other")),
                }
            )
        rows.sort(key=lambda row: (-float(row["missing_ratio"]), str(row["column"])))
        return rows[:top]

    def cardinality_report(
        self,
        *,
        top: int = 20,
        min_unique_ratio: float = 0.0,
        include: tuple[str, ...] | None = None,
    ) -> list[dict[str, object]]:
        """Classify columns by distinct-value count to guide encoding choices.

        Reads ``unique``, ``count`` and ``missing`` from the column profiles
        and derives ``unique_ratio`` — distinct values over non-null values —
        then assigns each column a ``cardinality`` label:

        ``constant``
            One distinct value (or none). Carries no signal and can be dropped.
        ``binary``
            Exactly two distinct values.
        ``identifier``
            Every non-null value is distinct. Usually a key, not a feature.
        ``low`` / ``medium`` / ``high``
            Otherwise, bucketed at ``unique_ratio`` of 0.05 and 0.5.

        The labels are what make this useful ahead of modeling: ``identifier``
        and ``constant`` columns should leave the feature set, while ``high``
        categoricals are the ones that make one-hot encoding explode. Columns
        with no profile entry are skipped. Results are sorted by descending
        ``unique_ratio`` then alphabetically by column for stable output.

        Parameters
        ----------
        top:
            Maximum number of columns to return (must be a positive integer).
        min_unique_ratio:
            Only include columns whose unique ratio is at least this value
            (0.0-1.0).
        include:
            Restrict the result to these cardinality labels. ``None`` (the
            default) keeps every label; an empty tuple raises ``ValueError``.
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")
        if (
            not isinstance(min_unique_ratio, (int, float))
            or isinstance(min_unique_ratio, bool)
            or not 0.0 <= float(min_unique_ratio) <= 1.0
        ):
            raise ValueError("min_unique_ratio must be a number between 0 and 1")
        labels = {"constant", "binary", "identifier", "low", "medium", "high"}
        if include is not None:
            if not include:
                raise ValueError("include must name at least one cardinality label")
            unknown = sorted(set(include) - labels)
            if unknown:
                raise ValueError(f"unknown cardinality label(s): {', '.join(unknown)}")

        rows: list[dict[str, object]] = []
        for column, profile in self.column_profiles.items():
            unique = int(profile.get("unique", 0))
            total = int(profile.get("count", self.rows))
            non_null = total - int(profile.get("missing", 0))
            # An all-null column has no non-null values to divide by; treat it
            # as constant rather than letting the ratio blow up.
            ratio = float(unique / non_null) if non_null > 0 else 0.0
            if unique <= 1:
                label = "constant"
            elif non_null > 0 and unique == non_null:
                label = "identifier"
            elif unique == 2:
                label = "binary"
            elif ratio >= 0.5:
                label = "high"
            elif ratio >= 0.05:
                label = "medium"
            else:
                label = "low"
            if include is not None and label not in include:
                continue
            if ratio < float(min_unique_ratio):
                continue
            rows.append(
                {
                    "column": column,
                    "cardinality": label,
                    "unique": unique,
                    "unique_ratio": round(ratio, 4),
                    "non_null": non_null,
                    "total_rows": total,
                    "dtype": str(profile.get("dtype", "other")),
                }
            )
        rows.sort(key=lambda row: (-float(row["unique_ratio"]), str(row["column"])))
        return rows[:top]

    def row_duplicates_report(
        self,
        *,
        top: int = 20,
    ) -> list[dict[str, object]]:
        """Return the duplicate-row groups captured during the audit pass.

        Each entry represents a set of rows that share identical values
        across every column. The list is sorted by descending group size so
        the largest duplicate clusters appear first. ``indices`` holds the
        original row labels; ``count`` is the number of rows in that group.

        Parameters
        ----------
        top:
            Maximum number of duplicate groups to return (must be a positive
            integer).
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")
        groups = [
            {
                "indices": [int(i) for i in group["indices"]],
                "count": int(group["count"]),
                "columns": list(group["columns"]),
            }
            for group in self.duplicate_groups
        ]
        groups.sort(key=lambda g: -int(g["count"]))
        return groups[:top]

    def dtype_summary(
        self,
        *,
        top: int = 20,
    ) -> list[dict[str, object]]:
        """Group columns by their inferred dtype.

        Reads ``dtype`` from each column profile and clusters columns
        into buckets (``numeric``, ``categorical``, ``datetime``,
        ``other``). Useful for a quick sanity check before feature
        engineering: how many columns fall into each type, and which
        names carry it. Results are sorted by descending column count
        then alphabetically by dtype label.

        Parameters
        ----------
        top:
            Maximum number of dtype groups to return (must be a positive
            integer).
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")

        groups: dict[str, list[str]] = {}
        for column, profile in self.column_profiles.items():
            dtype = str(profile.get("dtype", "other"))
            groups.setdefault(dtype, []).append(column)

        rows: list[dict[str, object]] = []
        for dtype, columns in groups.items():
            columns.sort()
            rows.append(
                {
                    "dtype": dtype,
                    "column_count": len(columns),
                    "columns": columns,
                }
            )
        rows.sort(key=lambda r: (-int(r["column_count"]), str(r["dtype"])))
        return rows[:top]

    def data_quality_checklist(self) -> list[dict[str, object]]:
        """Return a pass/fail checklist of quality checks run during the audit.

        Each item represents a quality-check category. Checks that
        produced at least one error or warning are marked ``fail``;
        all others (passing or not run) are marked ``pass``.
        ``issues`` reports how many findings fall into each category.
        Core checks are always listed; additional categories appear
        when they have findings. Results are sorted alphabetically
        by check name.
        """
        issue_counts: dict[str, int] = {}
        failing: set[str] = set()
        for issue in self.issues:
            issue_counts[issue.check] = issue_counts.get(issue.check, 0) + 1
            if issue.severity in {"error", "warning"}:
                failing.add(issue.check)

        core_checks = (
            "schema",
            "rows",
            "columns",
            "missing_cells",
            "duplicates",
            "missingness",
            "column_names",
            "uniqueness",
            "composite_uniqueness",
            "labels",
        )

        rows: list[dict[str, object]] = []
        all_checks = set(core_checks) | set(issue_counts.keys())
        for check in sorted(all_checks):
            rows.append(
                {
                    "check": check,
                    "status": "fail" if check in failing else "pass",
                    "issues": int(issue_counts.get(check, 0)),
                }
            )
        return rows

    def issue_priority_report(self, *, top: int = 20) -> list[dict[str, object]]:
        """Group audit findings into a remediation-first work queue.

        Repeated findings for one check and column are collapsed, preserving
        the highest severity and the first actionable message.  This makes a
        wide audit practical to triage without hiding how many records were
        affected by the same root cause.
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")
        ranks = {"error": 0, "warning": 1, "info": 2}
        grouped: dict[tuple[str, str | None], list[AuditIssue]] = {}
        for issue in self.issues:
            grouped.setdefault((issue.check, issue.column), []).append(issue)
        rows: list[dict[str, object]] = []
        for (check, column), issues in grouped.items():
            issues.sort(key=lambda item: ranks.get(item.severity, 3))
            first = issues[0]
            rows.append({
                "check": check,
                "column": column,
                "severity": first.severity,
                "count": len(issues),
                "message": first.message,
            })
        rows.sort(key=lambda row: (ranks.get(str(row["severity"]), 3), -int(row["count"]), str(row["check"]), str(row["column"])))
        return rows[:top]

    def empty_columns_report(self, *, top: int = 20) -> list[dict[str, object]]:
        """Report columns where every value is null.

        Iterates the column profiles and returns those whose missing
        count equals their total row count — the columns that carry
        zero signal and can usually be dropped without loss. Results
        are sorted alphabetically by column name.

        Parameters
        ----------
        top:
            Maximum number of columns to return (must be a positive
            integer).
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")

        rows: list[dict[str, object]] = []
        for column, profile in self.column_profiles.items():
            missing = int(profile.get("missing", 0))
            count = int(profile.get("count", self.rows))
            if missing == count:
                rows.append(
                    {
                        "column": column,
                        "missing": missing,
                        "total_rows": count,
                        "missing_ratio": 1.0,
                    }
                )
        rows.sort(key=lambda r: str(r["column"]))
        return rows[:top]

    def high_missing_report(self, *, top: int = 20, threshold: float = 0.1) -> list[dict[str, object]]:
        """Report columns whose missing-value ratio exceeds a threshold.

        Parameters
        ----------
        top:
            Maximum number of columns to return (must be a positive
            integer).
        threshold:
            Minimum missing ratio (0.0–1.0) for a column to be
            included.
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")
        if (
            not isinstance(threshold, (int, float))
            or isinstance(threshold, bool)
            or not 0.0 <= float(threshold) <= 1.0
        ):
            raise ValueError("threshold must be a number between 0 and 1")

        rows: list[dict[str, object]] = []
        for column, profile in self.column_profiles.items():
            missing = int(profile.get("missing", 0))
            count = int(profile.get("count", self.rows))
            ratio = missing / count if count > 0 else 0.0
            if ratio >= float(threshold):
                rows.append(
                    {
                        "column": column,
                        "missing": missing,
                        "missing_ratio": round(ratio, 4),
                        "dtype": str(profile.get("dtype", "other")),
                    }
                )
        rows.sort(key=lambda r: (-float(r["missing_ratio"]), str(r["column"])))
        return rows[:top]

    def zero_variance_report(self, *, top: int = 20) -> list[dict[str, object]]:
        """Report columns where all non-null values are identical.

        A column with at most one distinct non-null value carries no
        information for modeling — it is constant or empty. The report
        surfaces each such column along with its single value (when
        available) and the count of non-null rows.

        Parameters
        ----------
        top:
            Maximum number of columns to return (must be a positive
            integer).
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")

        rows: list[dict[str, object]] = []
        for column, profile in self.column_profiles.items():
            unique = int(profile.get("unique", 0))
            if unique <= 1:
                rows.append(
                    {
                        "column": column,
                        "unique": unique,
                        "top_value": profile.get("top", None),
                        "non_null": int(profile.get("count", 0))
                        - int(profile.get("missing", 0)),
                    }
                )
        rows.sort(key=lambda r: str(r["column"]))
        return rows[:top]

    def numeric_stats_report(self, *, top: int = 20) -> list[dict[str, object]]:
        """Summarize statistic-bearing numeric columns.

        For each numeric column the report surfaces min, max, mean,
        median, std, quartiles, skewness, kurtosis, and IQR-outlier
        count. Columns whose profile lacks numeric fields are skipped.
        Results are sorted by descending absolute skewness, surfacing
        the most asymmetric distributions first.

        Parameters
        ----------
        top:
            Maximum number of columns to return (must be a positive
            integer).
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")

        rows: list[dict[str, object]] = []
        for column, profile in self.column_profiles.items():
            if str(profile.get("dtype", "other")) != "numeric":
                continue
            if "mean" not in profile:
                continue
            rows.append(
                {
                    "column": column,
                    "min": profile.get("min"),
                    "max": profile.get("max"),
                    "mean": profile.get("mean"),
                    "median": profile.get("median", profile.get("q50")),
                    "std": profile.get("std"),
                    "q25": profile.get("q25"),
                    "q50": profile.get("q50"),
                    "q75": profile.get("q75"),
                    "skewness": profile.get("skewness"),
                    "kurtosis": profile.get("kurtosis"),
                    "outliers_iqr": profile.get("outliers_iqr", 0),
                    "outlier_ratio": profile.get("outlier_ratio", 0.0),
                }
            )
        rows.sort(key=lambda r: abs(float(r.get("skewness") or 0.0)), reverse=True)
        return rows[:top]

    def categorical_stats_report(self, *, top: int = 20) -> list[dict[str, object]]:
        """Summarize categorical (incl. datetime) columns.

        For each non-numeric column the report surfaces unique count,
        entropy, normalized entropy, and the most frequent value with
        its count. Results are sorted by descending normalized entropy,
        surfacing the columns with the most uniform category
        distribution first.

        Parameters
        ----------
        top:
            Maximum number of columns to return (must be a positive
            integer).
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")

        rows: list[dict[str, object]] = []
        for column, profile in self.column_profiles.items():
            if str(profile.get("dtype", "other")) == "numeric":
                continue
            if "unique" not in profile:
                continue
            rows.append(
                {
                    "column": column,
                    "unique": int(profile.get("unique", 0)),
                    "entropy": profile.get("entropy"),
                    "normalized_entropy": profile.get("normalized_entropy"),
                    "top_value": profile.get("top"),
                    "top_freq": profile.get("freq"),
                    "dtype": str(profile.get("dtype", "other")),
                }
            )
        rows.sort(
            key=lambda r: float(r.get("normalized_entropy") or 0.0),
            reverse=True,
        )
        return rows[:top]

    def high_cardinality_report(self, *, top: int = 20, min_ratio: float = 0.5) -> list[dict[str, object]]:
        """Report columns whose unique-value ratio is at least ``min_ratio``.

        Columns whose every non-null value is distinct (``identifier``
        cardinality) and the upper tail of ``high`` cardinality columns
        are surfaced here. Useful for spotting accidental ID columns or
        free-text fields that will not tokenize cleanly.

        Parameters
        ----------
        top:
            Maximum number of columns to return (must be a positive
            integer).
        min_ratio:
            Minimum unique ratio (0.0–1.0) required to include a column.
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")
        if (
            not isinstance(min_ratio, (int, float))
            or isinstance(min_ratio, bool)
            or not 0.0 <= float(min_ratio) <= 1.0
        ):
            raise ValueError("min_ratio must be a number between 0 and 1")

        rows: list[dict[str, object]] = []
        for column, profile in self.column_profiles.items():
            unique = int(profile.get("unique", 0))
            total = int(profile.get("count", self.rows))
            non_null = total - int(profile.get("missing", 0))
            ratio = unique / non_null if non_null > 0 else 0.0
            if ratio >= float(min_ratio):
                rows.append(
                    {
                        "column": column,
                        "unique": unique,
                        "unique_ratio": round(ratio, 4),
                        "dtype": str(profile.get("dtype", "other")),
                    }
                )
        rows.sort(key=lambda r: (-float(r["unique_ratio"]), str(r["column"])))
        return rows[:top]

    def outlier_detail_report(self, *, top: int = 20, min_ratio: float = 0.0) -> list[dict[str, object]]:
        """Report numeric columns with IQR-flagged outliers.

        Each row carries the outlier count, ratio, and the IQR fence
        bounds (lower / upper) so the caller can decide whether to
        clip, cap, or transform. Columns are sorted by descending
        outlier ratio.

        Parameters
        ----------
        top:
            Maximum number of columns to return (must be a positive
            integer).
        min_ratio:
            Minimum outlier ratio (0.0–1.0) required to include a
            column.
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")

        rows: list[dict[str, object]] = []
        for column, profile in self.column_profiles.items():
            if str(profile.get("dtype", "other")) != "numeric":
                continue
            ratio = profile.get("outlier_ratio")
            count = profile.get("outliers_iqr")
            if ratio is None or count is None:
                continue
            ratio_f = float(ratio)
            if ratio_f < float(min_ratio):
                continue
            q1 = profile.get("q25")
            q3 = profile.get("q75")
            iqr = float(q3) - float(q1) if q1 is not None and q3 is not None else None
            rows.append(
                {
                    "column": column,
                    "outliers": int(count),
                    "outlier_ratio": ratio_f,
                    "lower_fence": float(q1) - 1.5 * iqr if iqr is not None else None,
                    "upper_fence": float(q3) + 1.5 * iqr if iqr is not None else None,
                    "q1": q1,
                    "q3": q3,
                }
            )
        rows.sort(key=lambda r: (-float(r["outlier_ratio"]), str(r["column"])))
        return rows[:top]

    def drift_summary_report(self, *, top: int = 20, min_score: float = 0.0) -> list[dict[str, object]]:
        """Summarize drift scores by column.

        Reads the drift dictionary recorded during the audit pass and
        returns one row per column whose drift score meets
        ``min_score``. Results are sorted by descending drift score so
        the most-shifted columns appear first.

        Parameters
        ----------
        top:
            Maximum number of columns to return (must be a positive
            integer).
        min_score:
            Minimum drift score (0.0–1.0) required to include a column.
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")

        rows: list[dict[str, object]] = []
        for column, score in self.drift_scores.items():
            score_f = float(score)
            if score_f < float(min_score):
                continue
            rows.append(
                {
                    "column": column,
                    "drift_score": round(score_f, 4),
                }
            )
        rows.sort(key=lambda r: (-float(r["drift_score"]), str(r["column"])))
        return rows[:top]

    def column_entropy_report(self, *, top: int = 20) -> list[dict[str, object]]:
        """Report categorical columns ranked by entropy.

        Normalized entropy (0–1) measures how unpredictable or noisy a
        column's value distribution is — 0 is perfectly imbalanced
        (one dominant value), 1 is uniform. Columns are sorted by
        descending normalized entropy.

        Parameters
        ----------
        top:
            Maximum number of columns to return (must be a positive
            integer).
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")

        rows: list[dict[str, object]] = []
        for column, profile in self.column_profiles.items():
            if "normalized_entropy" not in profile:
                continue
            rows.append(
                {
                    "column": column,
                    "entropy": profile.get("entropy"),
                    "normalized_entropy": profile.get("normalized_entropy"),
                    "unique": int(profile.get("unique", 0)),
                    "dtype": str(profile.get("dtype", "other")),
                }
            )
        rows.sort(
            key=lambda r: (-float(r.get("normalized_entropy") or 0.0), str(r["column"]))
        )
        return rows[:top]

    def low_cardinality_report(self, *, top: int = 20, max_ratio: float = 0.05) -> list[dict[str, object]]:
        """Report columns whose unique-value ratio is below ``max_ratio``.

        Companion to ``high_cardinality_report``: surfaces the columns
        most likely to benefit from grouping, encoding, or feature
        engineering. Columns are sorted by descending unique ratio so
        the boundary cases appear first.

        Parameters
        ----------
        top:
            Maximum number of columns to return (must be a positive
            integer).
        max_ratio:
            Maximum unique ratio (0.0–1.0) for a column to be
            included.
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")
        if (
            not isinstance(max_ratio, (int, float))
            or isinstance(max_ratio, bool)
            or not 0.0 <= float(max_ratio) <= 1.0
        ):
            raise ValueError("max_ratio must be a number between 0 and 1")

        rows: list[dict[str, object]] = []
        for column, profile in self.column_profiles.items():
            unique = int(profile.get("unique", 0))
            total = int(profile.get("count", self.rows))
            non_null = total - int(profile.get("missing", 0))
            ratio = unique / non_null if non_null > 0 else 0.0
            if ratio <= float(max_ratio):
                rows.append(
                    {
                        "column": column,
                        "unique": unique,
                        "unique_ratio": round(ratio, 4),
                        "dtype": str(profile.get("dtype", "other")),
                    }
                )
        rows.sort(key=lambda r: (-float(r["unique_ratio"]), str(r["column"])))
        return rows[:top]

    def column_overlap_summary(
        self,
        other: "AuditReport",
        *,
        normalize: bool = True,
    ) -> list[dict[str, object]]:
        """Identify columns whose names overlap between two reports.

        Overlap is computed after lowercasing and stripping whitespace from
        every column label. Exact normalized-name matches are treated as
        ``"exact"``; when both reports contain a normalized name but the
        original labels differ, the overlap is ``"normalized"``. Columns
        present in only one report are omitted from the result so the table
        reflects shared structure rather than schema drift.

        Parameters
        ----------
        other:
            The report to compare against.
        normalize:
            When ``True``, column names are lowercased and stripped before
            comparison, catching ``" User ID "`` and ``"user id"`` as the
            same column. When ``False``, only exact original-name matches are
            returned.
        """
        if other is None:
            raise ValueError("other report must not be None")

        left = self.column_profiles
        right = other.column_profiles
        if not normalize:
            shared = sorted(set(left).intersection(right))
            return [
                {
                    "column_left": name,
                    "column_right": name,
                    "normalized_name": name,
                    "match_type": "exact",
                }
                for name in shared
            ]

        left_norm: dict[str, str] = {}
        for name in left:
            norm = name.strip().lower()
            left_norm.setdefault(norm, name)
        right_norm: dict[str, str] = {}
        for name in right:
            norm = name.strip().lower()
            right_norm.setdefault(norm, name)

        shared_norms = sorted(set(left_norm).intersection(right_norm))
        rows: list[dict[str, object]] = []
        for norm in shared_norms:
            left_name = left_norm[norm]
            right_name = right_norm[norm]
            match_type = "exact" if left_name == right_name else "normalized"
            rows.append(
                {
                    "column_left": left_name,
                    "column_right": right_name,
                    "normalized_name": norm,
                    "match_type": match_type,
                }
            )
        return rows

    def profile_diff(
        self,
        other: "AuditReport",
        *,
        columns: list[str] | None = None,
        include_categorical: bool = True,
    ) -> list[dict[str, object]]:
        """Compare two reports' column profiles side by side.

        Reports are compared at the profile level rather than as issue lists:
        the consumer gets one row per shared column with the captured summary
        statistics from both sides (counts, missing rates, numeric means/std
        and quantiles, categorical top-key frequencies, and IQR outlier
        ratios). Columns are sorted alphabetically for stability, and only
        columns present in both reports are included. ``columns`` restricts
        the comparison to a chosen subset of those shared columns; raising
        ``ValueError`` for an unknown name so callers fail fast. The
        ``include_categorical`` flag keeps the table numeric-only when set to
        ``False`` so consumers can avoid mixing scales.

        Unlike :class:`DatasetBaseline.compare`, this method does not raise
        an issue list: the goal is a stable table that downstream code can
        render as-is.
    """
        if other is None:
            raise ValueError("other report must not be None")
        if not isinstance(columns, list) and columns is not None:
            raise ValueError("columns must be a list of column names")

        before = self.column_profiles
        after = other.column_profiles
        shared = sorted(set(before).intersection(after))
        if columns is not None:
            requested = [str(name) for name in columns]
            missing = [name for name in requested if name not in shared]
            if missing:
                raise ValueError(
                    "unknown columns not present in both reports: " + ", ".join(missing)
                )
            selected = requested
        else:
            selected = shared

        rows: list[dict[str, object]] = []
        for column in selected:
            left = before[column]
            right = after[column]
            left_dtype = str(left.get("dtype", "other"))
            right_dtype = str(right.get("dtype", "other"))
            if not include_categorical and (left_dtype != "numeric" or right_dtype != "numeric"):
                continue

            def _num(value: object) -> float | None:
                if isinstance(value, bool):
                    return None
                if isinstance(value, (int, float)):
                    return float(value)
                return None

            def _missing_rate(profile: dict[str, object]) -> float | None:
                count = profile.get("count")
                missing = profile.get("missing")
                num_count = _num(count)
                num_missing = _num(missing)
                if num_count is None or num_missing is None or num_count <= 0:
                    return None
                return float(num_missing) / float(num_count)

            row: dict[str, object] = {
                "column": column,
                "dtype_before": left_dtype,
                "dtype_after": right_dtype,
                "count_before": left.get("count"),
                "count_after": right.get("count"),
                "missing_rate_before": _missing_rate(left),
                "missing_rate_after": _missing_rate(right),
            }

            for stat in ("mean", "std", "min", "max", "median", "q25", "q75"):
                before_val = _num(left.get(stat))
                after_val = _num(right.get(stat))
                row[f"{stat}_before"] = before_val
                row[f"{stat}_after"] = after_val
                if before_val is not None and after_val is not None:
                    row[f"{stat}_delta"] = round(after_val - before_val, 6)
                else:
                    row[f"{stat}_delta"] = None

            for stat in ("unique",):
                before_val = left.get(stat)
                after_val = right.get(stat)
                if isinstance(before_val, (int, float)) and not isinstance(before_val, bool) \
                    and isinstance(after_val, (int, float)) and not isinstance(after_val, bool):
                    row[f"{stat}_delta"] = int(after_val) - int(before_val)
                else:
                    row[f"{stat}_delta"] = None

            before_ratio = _num(left.get("outlier_ratio"))
            after_ratio = _num(right.get("outlier_ratio"))
            row["outlier_ratio_before"] = before_ratio
            row["outlier_ratio_after"] = after_ratio
            if before_ratio is not None and after_ratio is not None:
                row["outlier_ratio_delta"] = round(after_ratio - before_ratio, 6)
            else:
                row["outlier_ratio_delta"] = None

            if left_dtype == "categorical" and right_dtype == "categorical":
                row["top_before"] = left.get("top")
                row["top_after"] = right.get("top")

            rows.append(row)
        return rows

    def to_file(self, path: str) -> str:
        """Write the report to a file, auto-detecting format from extension.

        Supported extensions:
        - ``.json`` — JSON format
        - ``.md`` — Markdown format
        - ``.html`` — HTML format
        - ``.xml`` — JUnit XML format
        - ``.csv`` — CSV format
        - ``.jsonl`` — JSON Lines format
        - ``.yaml`` / ``.yml`` — YAML format

        Parameters
        ----------
        path : str
            Output file path.

        Returns
        -------
        str
            The path that was written to.
        """
        path_obj = Path(path)
        suffix = path_obj.suffix.lower()

        if suffix == ".json":
            content = self.to_json()
        elif suffix == ".md":
            content = self.to_markdown()
        elif suffix == ".html":
            content = self.to_html()
        elif suffix == ".xml":
            content = self.to_junit_xml()
        elif suffix == ".csv":
            content = self.to_csv()
        elif suffix == ".jsonl":
            content = self.to_jsonl()
        elif suffix in (".yaml", ".yml"):
            content = self.to_yaml()
        else:
            raise ValueError(
                f"Unsupported report format '{suffix}'. "
                "Supported formats are .json, .md, .html, .xml, .csv, .jsonl, .yaml, .yml."
            )

        # `--save-json reports/today.json` should not fail because `reports/`
        # does not exist yet; the caller named a destination, not a directory.
        if path_obj.parent != Path(""):
            path_obj.parent.mkdir(parents=True, exist_ok=True)
        path_obj.write_text(content, encoding="utf-8")
        return path

    def to_html_table(self) -> str:
        """Render a single-file HTML page with the report's headline numbers.

        The page is intentionally minimal (no external CSS/JS) so the
        output renders in a notebook, on GitHub, or in a static-file
        preview. It is the same compact view as
        :meth:`profile_to_dict_compact` rendered as an HTML table.
        """
        payload = self.profile_to_dict_compact()
        column_types = payload["column_types"]

        def _rows(items: list[str]) -> str:
            return "".join(
                f"<tr><td>{html.escape(name)}</td></tr>" for name in items
            )

        def _list_rows(items: list[dict[str, object]], value_key: str) -> str:
            return "".join(
                f"<tr><td>{html.escape(str(item['column']))}</td>"
                f"<td>{html.escape(str(item[value_key]))}</td></tr>"
                for item in items
            )

        return (
            "<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<title>dataset-audit-kit report - {html.escape(str(payload['audit_id']) or 'report')}</title>"
            "<style>body{font-family:sans-serif;margin:2em auto;max-width:60em}"
            "table{border-collapse:collapse;margin:1em 0}th,td{border:1px solid #ccc;padding:0.3em 0.6em}"
            "th{background:#f4f4f4}</style></head><body>"
            f"<h1>dataset-audit-kit report</h1>"
            f"<p><strong>audit_id:</strong> {html.escape(str(payload['audit_id']) or '-')}<br>"
            f"<strong>created_utc:</strong> {html.escape(str(payload['created_utc']) or '-')}<br>"
            f"<strong>status:</strong> {html.escape(str(payload['status']))}<br>"
            f"<strong>rows:</strong> {int(payload['rows'])} "
            f"<strong>columns:</strong> {int(payload['columns'])} "
            f"<strong>missing_cells:</strong> {int(payload['missing_cells'])} "
            f"<strong>duplicate_rows:</strong> {int(payload['duplicate_rows'])}<br>"
            f"<strong>blocking_issues:</strong> {int(payload['blocking_issue_count'])} "
            f"<strong>risk_score:</strong> {float(payload['risk_score']):.4f}</p>"
            "<h2>Column types</h2><table><thead><tr><th>Numeric</th></tr></thead>"
            f"<tbody>{_rows(column_types['numeric'])}</tbody></table>"
            "<table><thead><tr><th>Categorical</th></tr></thead>"
            f"<tbody>{_rows(column_types['categorical'])}</tbody></table>"
            "<table><thead><tr><th>Other</th></tr></thead>"
            f"<tbody>{_rows(column_types['other'])}</tbody></table>"
            "<h2>High-missingness columns (rate &gt; 5%)</h2>"
            "<table><thead><tr><th>Column</th><th>Missing rate</th></tr></thead>"
            f"<tbody>{_list_rows(payload['high_missingness_columns'], 'rate')}</tbody></table>"
            "<h2>High-outlier columns (ratio &gt; 5%)</h2>"
            "<table><thead><tr><th>Column</th><th>Outlier ratio</th></tr></thead>"
            f"<tbody>{_list_rows(payload['high_outlier_columns'], 'ratio')}</tbody></table>"
            "<h2>Checks seen</h2><ul>"
            + "".join(
                f"<li>{html.escape(check)}</li>"
                for check in payload["checks_seen"]
            )
            + "</ul></body></html>"
        )

    def profile_to_dict_compact(self) -> dict[str, object]:
        """Return a view-friendly dict of the report's headline numbers.

        Intended for API/UI consumers that do not need the full per-column
        profile payload. The shape is::

            {
              "audit_id": str | None,
              "created_utc": str | None,
              "rows": int,
              "columns": int,
              "duplicate_rows": int,
              "missing_cells": int,
              "risk_score": float,
              "status": str,
              "column_types": {"numeric": [...], "categorical": [...], "other": [...]},
              "high_missingness_columns": [{"column": str, "rate": float}, ...],
              "high_outlier_columns": [{"column": str, "ratio": float}, ...],
              "blocking_issue_count": int,
              "checks_seen": [str, ...],
            }

        The two ``*_columns`` lists are sorted descending by their rate /
        ratio and clipped at 10 rows so the response stays compact.
        """
        column_types: dict[str, list[str]] = {"numeric": [], "categorical": [], "other": []}
        high_missing: list[dict[str, float]] = []
        high_outliers: list[dict[str, float]] = []
        for name, profile in self.column_profiles.items():
            dtype = str(profile.get("dtype", "other"))
            if dtype in column_types:
                bucket = column_types[dtype]
            else:
                bucket = column_types["other"]
            bucket.append(name)
            missing_rate = float(profile.get("missing", 0) or 0)
            count = float(profile.get("count", 0) or 0)
            if count > 0:
                rate = missing_rate / count
            else:
                rate = 0.0
            if rate > 0.05:
                high_missing.append({"column": name, "rate": round(rate, 4)})
            outlier_ratio = profile.get("outlier_ratio")
            if isinstance(outlier_ratio, (int, float)) and outlier_ratio > 0.05:
                high_outliers.append({
                    "column": name,
                    "ratio": round(float(outlier_ratio), 4),
                })
        high_missing.sort(key=lambda row: row["rate"], reverse=True)
        high_outliers.sort(key=lambda row: row["ratio"], reverse=True)
        return {
            "audit_id": self.audit_id,
            "created_utc": self.created_utc,
            "rows": self.rows,
            "columns": self.columns,
            "duplicate_rows": self.duplicate_rows,
            "missing_cells": self.missing_cells,
            "risk_score": round(float(self.risk_score), 4),
            "status": self.status,
            "column_types": {k: sorted(v) for k, v in column_types.items()},
            "high_missingness_columns": high_missing[:10],
            "high_outlier_columns": high_outliers[:10],
            "blocking_issue_count": len(self.blocking_issues),
            "checks_seen": sorted({issue.check for issue in self.issues}),
        }

    def batch_summary_csv(
        self,
        path: str,
        reports: list["AuditReport"] | None = None,
    ) -> str:
        """Write a per-report summary CSV (one row per report) to ``path``.

        ``reports`` defaults to ``[self]`` so the call doubles as a
        single-report summary writer. Each row carries the report's
        ``audit_id`` (when stamped), ``created_utc`` (when stamped), row
        and column counts, duplicate rows, missing cells, label
        distribution length, drift-score count, blocking-issue count, the
        list of failing checks, and the risk score. ``path`` is created
        with parents as needed. The CSV header is always written even when
        the input is empty so downstream parsers do not have to special-
        case zero reports.
        """
        target = Path(path)
        if target.parent != Path(""):
            target.parent.mkdir(parents=True, exist_ok=True)
        rows = reports if reports is not None else [self]
        fieldnames = [
            "audit_id", "created_utc", "rows", "columns", "duplicate_rows",
            "missing_cells", "label_distribution_size", "drift_scores",
            "blocking_issues", "failing_checks", "risk_score",
        ]
        with open(target, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for report in rows:
                failing = sorted({
                    f"{issue.check}:{issue.column or ''}"
                    for issue in report.blocking_issues
                })
                writer.writerow({
                    "audit_id": report.audit_id or "",
                    "created_utc": report.created_utc or "",
                    "rows": report.rows,
                    "columns": report.columns,
                    "duplicate_rows": report.duplicate_rows,
                    "missing_cells": report.missing_cells,
                    "label_distribution_size": len(report.label_distribution),
                    "drift_scores": len(report.drift_scores),
                    "blocking_issues": len(report.blocking_issues),
                    "failing_checks": "|".join(failing),
                    "risk_score": round(float(report.risk_score), 4),
                })
        return str(target)

    def column_overlap_table(
        self,
        other: "AuditReport",
        *,
        columns: list[str] | None = None,
        levels_left: dict[str, list[str]] | None = None,
        levels_right: dict[str, list[str]] | None = None,
    ) -> list[dict[str, object]]:
        """Quantify how categorical levels overlap with another report.

        When ``levels_left`` / ``levels_right`` are provided, they are used
        to compute Jaccard and overlap counts per column. Otherwise the
        report falls back to the ``top_5`` field captured in the report's
        column_profiles, which is enough to flag large mismatches between
        the most-frequent categories of two related datasets. Only columns
        present in both reports are considered; ``columns`` restricts the
        comparison to a chosen subset. ``columns`` referencing a name that
        is not in both reports raises ``ValueError`` so callers fail fast.

        Returned rows are sorted alphabetically by column name and carry
        ``column``, ``dtype_left``, ``dtype_right``, ``levels_left``,
        ``levels_right``, ``intersection``, ``union_size``, ``jaccard``,
        ``only_left``, and ``only_right``. ``only_left`` and ``only_right``
        are empty strings when no caller-supplied level sets were given.
        """

        def _coerce_levels(values: object) -> set[str]:
            if values is None:
                return set()
            if isinstance(values, (list, tuple, set)):
                return {str(item) for item in values}
            if isinstance(values, dict):
                return {str(k) for k in values.keys()}
            return {str(values)}

        left = self.column_profiles
        right = other.column_profiles
        shared = sorted(set(left).intersection(right))
        if columns is not None:
            requested = [str(name) for name in columns]
            missing = [name for name in requested if name not in shared]
            if missing:
                raise ValueError(
                    "unknown columns not present in both reports: " + ", ".join(missing)
                )
            selected = requested
        else:
            selected = shared

        rows: list[dict[str, object]] = []
        for column in selected:
            left_levels = (
                _coerce_levels(levels_left.get(column)) if levels_left else set()
            )
            right_levels = (
                _coerce_levels(levels_right.get(column)) if levels_right else set()
            )
            if not left_levels:
                left_levels = set(str(k) for k in (left[column].get("top_5") or {}).keys())
            if not right_levels:
                right_levels = set(str(k) for k in (right[column].get("top_5") or {}).keys())

            intersection = sorted(left_levels & right_levels)
            union = left_levels | right_levels
            jaccard = (len(intersection) / len(union)) if union else 1.0
            rows.append({
                "column": column,
                "dtype_left": str(left[column].get("dtype", "other")),
                "dtype_right": str(right[column].get("dtype", "other")),
                "levels_left": sorted(left_levels),
                "levels_right": sorted(right_levels),
                "intersection": intersection,
                "union_size": len(union),
                "jaccard": round(float(jaccard), 4),
                "only_left": sorted(left_levels - right_levels),
                "only_right": sorted(right_levels - left_levels),
            })
        return rows

    @classmethod
    def diff(cls, before: 'AuditReport', after: 'AuditReport') -> 'AuditReport':
        issues_diff = []
        before_keys = {(i.check, i.column or '') for i in before.issues}
        after_keys = {(i.check, i.column or '') for i in after.issues}
        for issue in after.issues:
            key = (issue.check, issue.column or '')
            if key not in before_keys:
                issues_diff.append(issue)
        for issue in before.issues:
            key = (issue.check, issue.column or '')
            if key not in after_keys:
                issues_diff.append(
                    AuditIssue(
                        check=issue.check,
                        severity='info',
                        message=f'Resolved: {issue.message}',
                        column=issue.column,
                    )
                )
        return cls(
            rows=after.rows - before.rows,
            columns=after.columns - before.columns,
            duplicate_rows=after.duplicate_rows - before.duplicate_rows,
            missing_cells=after.missing_cells - before.missing_cells,
            issues=issues_diff,
        )


@dataclass
class BatchAuditReport:
    """Deterministic collection of reports produced by :meth:`audit_many`."""

    reports: dict[str, AuditReport] = field(default_factory=dict)

    @property
    def status(self) -> str:
        return "warn" if any(report.status == "warn" for report in self.reports.values()) else "pass"

    @property
    def failed_paths(self) -> list[str]:
        """Return input paths with at least one warning or error."""

        return [path for path, report in self.reports.items() if report.blocking_issues]

    def gated_paths(self, fail_on: str = "warning") -> list[str]:
        """Return input paths that fail the requested severity gate."""

        return [path for path, report in self.reports.items() if report.gated_issues(fail_on)]

    def exit_code(
        self, fail_on: str = "warning", *, max_risk: float | None = None
    ) -> int:
        ceiling = _checked_max_risk(max_risk)
        if ceiling is not None and any(
            report.risk_score > ceiling for report in self.reports.values()
        ):
            return 1
        return 1 if self.gated_paths(fail_on) else 0

    def issue_counts(self) -> dict[str, int]:
        """Count blocking findings by check across every file in the batch.

        The rollup is what a caller scanning twenty files actually wants
        first: which checks fire at all, and how loudly.
        """

        counts: dict[str, int] = {}
        for report in self.reports.values():
            for issue in report.blocking_issues:
                counts[issue.check] = counts.get(issue.check, 0) + 1
        return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    def consistency(self) -> dict[str, object]:
        """Compare column sets and order across every audited file.

        The first file in the batch is the reference schema; every later file
        is checked against it for columns that are missing, columns that were
        added, and ordering changes. A batch of daily exports that silently
        loses or reorders a column slips past per-file audits, because each
        file alone looks fine, but the consistency report surfaces it.

        Returns a summary with the reference path, whether the batch is
        consistent, and per-file status plus a human-readable detail list.
        """

        paths = list(self.reports)
        summary: dict[str, object] = {
            "reference": paths[0] if paths else None,
            "consistent": True,
            "files": {},
        }
        if not paths:
            return summary
        reference_columns = list(self.reports[paths[0]].column_profiles)
        for path in paths:
            columns = list(self.reports[path].column_profiles)
            missing = [column for column in reference_columns if column not in columns]
            extra = [column for column in columns if column not in reference_columns]
            reordered = not missing and not extra and columns != reference_columns
            if path != paths[0] and (missing or extra or reordered):
                summary["consistent"] = False
            details: list[str] = []
            if missing:
                details.append(f"missing {', '.join(missing)}")
            if extra:
                details.append(f"extra {', '.join(extra)}")
            if reordered:
                details.append("same columns in a different order")
            summary["files"][path] = {
                "columns": columns,
                "status": "ok" if not (missing or extra or reordered) else "deviates",
                "details": details,
            }
        return summary

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "files": {path: report.to_dict() for path, report in self.reports.items()},
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

class DatasetAuditor:
    """Run a small battery of quality checks over tabular data."""

    def __init__(
        self,
        *,
        missing_threshold: float = 0.05,
        drift_threshold: float = 0.20,
        redundancy_threshold: float = 0.95,
        label_min_share: float = 0.05,
        max_duplicate_ratio: float = 0.0,
        min_rows: int | None = None,
        max_rows: int | None = None,
        max_missing_cells: int | None = None,
        max_columns: int | None = None,
        rules: ValidationRules | None = None,
        severity_weights: dict[str, float] | None = None,
        progress: bool | None = None,
        whitespace_check: bool = False,
        null_pattern_check: bool = False,
        null_pattern_threshold: float = DEFAULT_NULL_PATTERN_THRESHOLD,
        sensitive_check: bool = False,
        max_category_share: float | None = None,
        rare_category_share: float | None = None,
        missing_cooccurrence_check: bool = False,
        missing_cooccurrence_min_count: int = 1,
        missing_cooccurrence_top: int | None = 10,
        ks_alpha: float = DEFAULT_KS_ALPHA,
        ks_threshold: float = DEFAULT_KS_THRESHOLD,
        psi_threshold: float | None = None,
        psi_bins: int = DEFAULT_PSI_BINS,
        outlier_check: bool = False,
        outlier_method: str = "iqr",
        outlier_threshold: float | None = None,
        outlier_max_ratio: float = 0.0,
        vif_check: bool = False,
        vif_threshold: float = DEFAULT_VIF_THRESHOLD,
        label_leakage_check: bool = False,
        label_leakage_threshold: float = DEFAULT_LABEL_LEAKAGE_THRESHOLD,
        target_encoding_leakage_check: bool = False,
        target_encoding_leakage_threshold: float = DEFAULT_TARGET_ENCODING_LEAKAGE_THRESHOLD,
    ) -> None:
        if not 0.0 <= redundancy_threshold <= 1.0:
            raise ValueError("redundancy_threshold must be between 0 and 1")
        if not 0.0 <= max_duplicate_ratio <= 1.0:
            raise ValueError("max_duplicate_ratio must be between 0 and 1")
        if not 0.0 <= null_pattern_threshold <= 1.0:
            raise ValueError("null_pattern_threshold must be between 0 and 1")
        if (
            isinstance(ks_alpha, bool)
            or not isinstance(ks_alpha, (int, float))
            or not math.isfinite(float(ks_alpha))
            or not 0.0 <= float(ks_alpha) <= 1.0
        ):
            raise ValueError("ks_alpha must be a number between 0 and 1")
        if (
            isinstance(ks_threshold, bool)
            or not isinstance(ks_threshold, (int, float))
            or not math.isfinite(float(ks_threshold))
            or not 0.0 <= float(ks_threshold) <= 1.0
        ):
            raise ValueError("ks_threshold must be a number between 0 and 1")
        if psi_threshold is not None and (
            isinstance(psi_threshold, bool)
            or not isinstance(psi_threshold, (int, float))
            or not math.isfinite(float(psi_threshold))
            or float(psi_threshold) < 0.0
        ):
            raise ValueError("psi_threshold must be a non-negative finite number")
        if (
            isinstance(psi_bins, bool)
            or not isinstance(psi_bins, int)
            or psi_bins < 2
        ):
            raise ValueError("psi_bins must be an integer of at least 2")
        if (
            isinstance(missing_cooccurrence_min_count, bool)
            or not isinstance(missing_cooccurrence_min_count, int)
            or missing_cooccurrence_min_count < 1
        ):
            raise ValueError("missing_cooccurrence_min_count must be a positive integer")
        if missing_cooccurrence_top is not None and (
            isinstance(missing_cooccurrence_top, bool)
            or not isinstance(missing_cooccurrence_top, int)
            or missing_cooccurrence_top < 1
        ):
            raise ValueError("missing_cooccurrence_top must be a positive integer or None")
        for name, value in (
            ("max_category_share", max_category_share),
            ("rare_category_share", rare_category_share),
        ):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0.0 < float(value) <= 1.0
            ):
                raise ValueError(f"{name} must be a fraction between 0 and 1")
        for name, value in (
            ("min_rows", min_rows),
            ("max_rows", max_rows),
            ("max_missing_cells", max_missing_cells),
            ("max_columns", max_columns),
        ):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                raise ValueError(f"{name} must be a non-negative integer or None")
        if min_rows is not None and max_rows is not None and min_rows > max_rows:
            raise ValueError("min_rows must not exceed max_rows")
        if not isinstance(outlier_method, str) or outlier_method not in OUTLIER_METHODS:
            raise ValueError("outlier_method must be 'iqr' or 'zscore'")
        if outlier_threshold is not None and (
            isinstance(outlier_threshold, bool)
            or not isinstance(outlier_threshold, (int, float))
            or not math.isfinite(float(outlier_threshold))
            or float(outlier_threshold) <= 0.0
        ):
            raise ValueError("outlier_threshold must be a positive finite number")
        if (
            isinstance(outlier_max_ratio, bool)
            or not isinstance(outlier_max_ratio, (int, float))
            or not 0.0 <= float(outlier_max_ratio) <= 1.0
        ):
            raise ValueError("outlier_max_ratio must be a fraction between 0 and 1")
        if (
            isinstance(vif_threshold, bool)
            or not isinstance(vif_threshold, (int, float))
            or not math.isfinite(float(vif_threshold))
            or float(vif_threshold) <= 0.0
        ):
            raise ValueError("vif_threshold must be a positive finite number")
        if (
            isinstance(label_leakage_threshold, bool)
            or not isinstance(label_leakage_threshold, (int, float))
            or not math.isfinite(float(label_leakage_threshold))
            or not 0.0 < float(label_leakage_threshold) <= 1.0
        ):
            raise ValueError("label_leakage_threshold must be a number in (0, 1]")
        if (
            isinstance(target_encoding_leakage_threshold, bool)
            or not isinstance(target_encoding_leakage_threshold, (int, float))
            or not math.isfinite(float(target_encoding_leakage_threshold))
            or not 0.0 < float(target_encoding_leakage_threshold) <= 1.0
        ):
            raise ValueError(
                "target_encoding_leakage_threshold must be a number in (0, 1]"
            )
        validated_weights: dict[str, float] = {}
        for check, weight in (severity_weights or {}).items():
            if (
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not math.isfinite(float(weight))
                or float(weight) < 0.0
            ):
                raise ValueError(
                    f"severity weight for '{check}' must be a non-negative finite number"
                )
            validated_weights[str(check)] = float(weight)
        self.missing_threshold = missing_threshold
        self.drift_threshold = drift_threshold
        self.redundancy_threshold = redundancy_threshold
        self.label_min_share = label_min_share
        self.max_duplicate_ratio = max_duplicate_ratio
        self.min_rows = min_rows
        self.max_rows = max_rows
        self.max_missing_cells = max_missing_cells
        self.max_columns = max_columns
        self.rules = rules
        self.severity_weights = validated_weights
        #: None means "decide from the row count"; True/False force it.
        self.progress = progress
        self.whitespace_check = whitespace_check
        self.null_pattern_check = null_pattern_check
        self.null_pattern_threshold = null_pattern_threshold
        self.sensitive_check = sensitive_check
        self.max_category_share = (
            float(max_category_share) if max_category_share is not None else None
        )
        self.rare_category_share = (
            float(rare_category_share) if rare_category_share is not None else None
        )
        self.missing_cooccurrence_check = missing_cooccurrence_check
        self.missing_cooccurrence_min_count = missing_cooccurrence_min_count
        self.missing_cooccurrence_top = missing_cooccurrence_top
        self.ks_alpha = float(ks_alpha)
        self.ks_threshold = float(ks_threshold)
        self.psi_threshold = (
            float(psi_threshold) if psi_threshold is not None else None
        )
        self.psi_bins = int(psi_bins)
        self.outlier_check = bool(outlier_check)
        self.outlier_method = outlier_method
        if outlier_threshold is None:
            self.outlier_threshold = (
                DEFAULT_IQR_FENCE if outlier_method == "iqr" else DEFAULT_ZSCORE_THRESHOLD
            )
        else:
            self.outlier_threshold = float(outlier_threshold)
        self.outlier_max_ratio = float(outlier_max_ratio)
        self.vif_check = bool(vif_check)
        self.vif_threshold = float(vif_threshold)
        self.label_leakage_check = bool(label_leakage_check)
        self.label_leakage_threshold = float(label_leakage_threshold)
        self.target_encoding_leakage_check = bool(target_encoding_leakage_check)
        self.target_encoding_leakage_threshold = float(
            target_encoding_leakage_threshold
        )

    def _progress_reporter(self, data: pd.DataFrame) -> "_Progress":
        enabled = (
            self.progress
            if self.progress is not None
            else len(data) >= PROGRESS_ROW_THRESHOLD
        )
        return _Progress(enabled, total=len(_AUDIT_PHASES))

    def audit_dataframe(
        self,
        data: pd.DataFrame,
        *,
        reference: pd.DataFrame | None = None,
        label_column: str | None = None,
        expected_columns: Sequence[str] | None = None,
        require_column_order: bool = False,
        unique_columns: Sequence[str] | None = None,
        unique_together: Sequence[Sequence[str]] | None = None,
        sample_rows: int | None = None,
        sample_seed: int | None = None,
    ) -> AuditReport:
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas.DataFrame")
        if sample_rows is not None and (
            isinstance(sample_rows, bool)
            or not isinstance(sample_rows, int)
            or sample_rows < 1
        ):
            raise ValueError("sample_rows must be a positive integer")
        if sample_seed is not None and (
            isinstance(sample_seed, bool) or not isinstance(sample_seed, int)
        ):
            raise ValueError("sample_seed must be an integer")
        if sample_seed is not None and sample_rows is None:
            raise ValueError("sample_seed requires sample_rows")

        issues: list[AuditIssue] = []

        original_rows = len(data)
        if sample_rows is not None and original_rows > sample_rows:
            data = data.sample(n=sample_rows, random_state=sample_seed)
            issues.append(
                AuditIssue(
                    check="sampling",
                    severity="info",
                    message=(
                        f"Audited a random sample of {sample_rows} of "
                        f"{original_rows} row(s)"
                        + (
                            f" (seed {sample_seed})."
                            if sample_seed is not None
                            else "."
                        )
                    ),
                )
            )

        row_count = len(data)
        if self.min_rows is not None and row_count < self.min_rows:
            issues.append(
                AuditIssue(
                    check="rows",
                    severity="error",
                    message=f"Dataset has {row_count} row(s); expected at least {self.min_rows}.",
                    observed=row_count,
                    threshold=self.min_rows,
                )
            )
        if self.max_rows is not None and row_count > self.max_rows:
            issues.append(
                AuditIssue(
                    check="rows",
                    severity="error",
                    message=f"Dataset has {row_count} row(s); expected at most {self.max_rows}.",
                    observed=row_count,
                    threshold=self.max_rows,
                )
            )
        column_count = len(data.columns)
        if self.max_columns is not None and column_count > self.max_columns:
            issues.append(
                AuditIssue(
                    check="columns",
                    severity="warning",
                    message=(
                        f"Dataset has {column_count} column(s); allowed at most "
                        f"{self.max_columns}."
                    ),
                    observed=column_count,
                    threshold=self.max_columns,
                )
            )
        progress = self._progress_reporter(data)
        progress.advance("missingness")
        missingness = self._missingness(data, issues)
        progress.advance("missing_cooccurrence")
        self._check_missing_cooccurrence(data, issues)
        missing_cells = int(data.isna().sum().sum())
        if (
            self.max_missing_cells is not None
            and missing_cells > self.max_missing_cells
        ):
            issues.append(
                AuditIssue(
                    check="missing_cells",
                    severity="warning",
                    message=(
                        f"Dataset has {missing_cells} missing cell(s); allowed at most "
                        f"{self.max_missing_cells}."
                    ),
                    observed=missing_cells,
                    threshold=self.max_missing_cells,
                )
            )
        progress.advance("duplicates")
        duplicate_rows = int(data.duplicated().sum())
        duplicate_ratio = duplicate_rows / max(len(data), 1)
        duplicate_groups: list[dict[str, object]] = []
        if duplicate_rows:
            dup_mask = data.duplicated(keep=False)
            dup_df = data[dup_mask]
            grouped = dup_df.groupby(list(data.columns), sort=False)
            for _, group in grouped:
                if len(group) < 2:
                    continue
                duplicate_groups.append(
                    {
                        "indices": group.index.tolist(),
                        "count": len(group),
                        "columns": list(data.columns),
                    }
                )
            duplicate_groups.sort(key=lambda g: -int(g["count"]))
        if duplicate_rows and duplicate_ratio > self.max_duplicate_ratio:
            issues.append(
                AuditIssue(
                    check="duplicates",
                    severity="warning",
                    message=(
                        f"Duplicate ratio {duplicate_ratio:.1%} exceeds allowed "
                        f"{self.max_duplicate_ratio:.1%} ({duplicate_rows} row(s))."
                    ),
                    observed=duplicate_rows,
                    threshold=self.max_duplicate_ratio,
                )
            )

        progress.advance("column names")
        self._check_column_names(data, issues)

        progress.advance("schema")
        if expected_columns is not None:
            self._check_schema(
                data, expected_columns, issues, require_column_order=require_column_order
            )

        progress.advance("uniqueness")
        if unique_columns is not None:
            self._check_uniqueness(data, unique_columns, issues)
        if unique_together is not None:
            self._check_composite_uniqueness(data, unique_together, issues)

        progress.advance("label balance")
        label_distribution: dict[str, int] = {}
        if label_column is not None and label_column in data.columns:
            label_distribution = self._check_label_balance(data, label_column, issues)

        progress.advance("drift")
        drift_scores: dict[str, float] = {}
        correlation_drift_scores: dict[str, float] = {}
        if reference is not None:
            drift_scores = self._check_drift(data, reference, issues, label_column=label_column)
            correlation_drift_scores = self._correlation_drift(
                data, reference, issues, drift_threshold=self.drift_threshold
            )
            self._schema_diff(data, reference, issues)

        progress.advance("rules")
        # Per-column validation rules
        self._apply_rules(data, issues)
        # Relational constraints between column pairs
        self._check_cross_rules(data, issues)

        progress.advance("whitespace")
        if self.whitespace_check:
            self._check_whitespace_values(data, issues)

        progress.advance("null_patterns")
        if self.null_pattern_check:
            self._check_null_patterns(data, issues, threshold=self.null_pattern_threshold)

        progress.advance("special_codes")
        self._check_special_codes(data, issues)

        progress.advance("sensitive")
        if self.sensitive_check:
            self._check_sensitive_values(data, issues)

        progress.advance("outliers")
        if self.outlier_check:
            self._check_outliers(data, issues)

        progress.advance("profiles")
        column_profiles = self._profile_columns(data)

        progress.advance("category_share")
        self._check_category_share(data, issues)

        progress.advance("redundancy")
        # Redundancy / collinearity check
        self._check_redundancy(
            data, issues, correlation_threshold=self.redundancy_threshold
        )

        # Identical-content columns that correlation cannot see
        self._check_duplicate_columns(data, issues)

        progress.advance("vif")
        vif_scores: dict[str, float | None] = {}
        if self.vif_check:
            vif_scores = self._check_vif(data, issues, label_column=label_column)

        progress.advance("label leakage")
        label_leakage_scores: dict[str, dict[str, float | None]] = {}
        if self.label_leakage_check:
            label_leakage_scores = self._check_label_leakage(
                data, issues, label_column=label_column
            )

        progress.advance("target encoding leakage")
        target_encoding_leakage_scores: dict[str, dict[str, float | None]] = {}
        if self.target_encoding_leakage_check:
            target_encoding_leakage_scores = self._check_target_encoding_leakage(
                data, issues, label_column=label_column
            )

        progress.close()

        all_drift_scores = {**drift_scores, **correlation_drift_scores}

        report = AuditReport(
            rows=int(len(data)),
            columns=column_count,
            duplicate_rows=duplicate_rows,
            duplicate_groups=duplicate_groups,
            missing_cells=missing_cells,
            missingness=missingness,
            column_profiles=column_profiles,
            label_distribution=label_distribution,
            drift_scores=all_drift_scores,
            issues=issues,
            vif_scores=vif_scores,
            label_leakage_scores=label_leakage_scores,
            target_encoding_leakage_scores=target_encoding_leakage_scores,
        )
        report.risk_score = self._risk_score(issues)
        return report


    def benford_law_report(
        self,
        data: pd.DataFrame,
        *,
        columns: Sequence[str] | None = None,
        top: int = 20,
        min_samples: int = DEFAULT_BENFORD_MIN_SAMPLES,
    ) -> list[dict[str, object]]:
        """Compare leading-digit frequencies to Benford's law.

        For each numeric column, extract the leading significant digit of
        absolute non-zero finite values and compare the empirical
        distribution to Benford's ``log10(1 + 1/d)`` probabilities with a
        Pearson chi-square test (9 digits, 8 degrees of freedom). Columns
        with fewer than ``min_samples`` usable values are skipped.

        Parameters
        ----------
        data:
            Tabular frame to inspect.
        columns:
            Optional subset of column names. Defaults to every numeric
            column.
        top:
            Maximum number of columns to return, ordered by ascending
            p-value (largest deviation first).
        min_samples:
            Minimum count of usable leading digits required to score a
            column.
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")
        if (
            not isinstance(min_samples, int)
            or isinstance(min_samples, bool)
            or min_samples < 9
        ):
            raise ValueError("min_samples must be an integer >= 9")

        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        if columns is None:
            numeric_cols = [
                c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])
            ]
        else:
            numeric_cols = list(columns)
            missing = [c for c in numeric_cols if c not in frame.columns]
            if missing:
                raise ValueError(f"unknown columns: {missing}")

        expected = list(BENFORD_EXPECTED)
        rows: list[dict[str, object]] = []
        for column in numeric_cols:
            series = pd.to_numeric(frame[column], errors="coerce")
            values = series.to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            values = values[values != 0.0]
            if values.size < min_samples:
                continue
            # Leading digit via scientific mantissa.
            abs_vals = np.abs(values)
            log10 = np.log10(abs_vals)
            mantissa = abs_vals / np.power(10.0, np.floor(log10))
            digits = np.clip(mantissa.astype(int), 1, 9)
            observed = np.bincount(digits, minlength=10)[1:10].astype(float)
            n = float(observed.sum())
            exp_counts = n * np.asarray(expected, dtype=float)
            # Pearson chi-square
            with np.errstate(divide="ignore", invalid="ignore"):
                chi = float(np.sum((observed - exp_counts) ** 2 / exp_counts))
            pvalue = DatasetAuditor.chi_square_sf(chi, 8)
            mad = float(np.mean(np.abs(observed / n - expected)))
            rows.append(
                {
                    "column": column,
                    "n": int(n),
                    "chi_square": chi,
                    "p_value": pvalue,
                    "mean_abs_deviation": mad,
                    "digit_shares": {
                        str(d): float(observed[d - 1] / n) for d in range(1, 10)
                    },
                    "benford_shares": {
                        str(d): float(expected[d - 1]) for d in range(1, 10)
                    },
                    "suspect": bool(pvalue < DEFAULT_BENFORD_PVALUE)
                    if pvalue == pvalue
                    else False,
                }
            )

        rows.sort(
            key=lambda r: (
                float(r["p_value"]) if r["p_value"] == r["p_value"] else 1.0,
                str(r["column"]),
            )
        )
        return rows[:top]

    def class_imbalance_report(
        self,
        data: pd.DataFrame,
        target: str,
        *,
        by: str | None = None,
        beta: float = 0.999,
        ir_threshold: float = 3.0,
        minority_ratio: float = 0.5,
        min_count: int = 10,
        max_classes: int = 1000,
    ) -> dict[str, object]:
        """Quantify label imbalance in a classification target.

        Missing labels are dropped (and counted). For the ``K`` observed
        classes with counts ``n_c`` and shares ``p_c`` the report gives:

        * ``imbalance_ratio`` – ``max n_c / min n_c`` (``imbalanced`` when it
          exceeds ``ir_threshold``) and a ``severity`` band: ``balanced``
          (IR < 1.5), ``mild`` (< 3), ``moderate`` (< 10), ``severe`` (< 100)
          or ``extreme``.
        * ``evenness`` – Pielou's normalized Shannon entropy
          ``-sum p log p / log K`` (1 = perfectly balanced) and the normalized
          Gini–Simpson index ``(1 - sum p^2) / (1 - 1/K)``.
        * ``effective_number`` – Cui et al. (2019) effective number of samples
          ``(1 - beta^n_c) / (1 - beta)`` per class, with the resulting
          *class-balanced* loss weights ``∝ 1 / E_c`` and the classic
          inverse-frequency weights ``n / (K n_c)`` (scikit-learn's
          ``"balanced"``). Class-balanced weights are normalized to sum to
          ``K`` as in the paper; inverse-frequency weights give every class
          the same total weight and average 1 over rows.
        * ``minority_classes`` – classes whose share is below
          ``minority_ratio / K``, and ``too_few`` – classes with fewer than
          ``min_count`` rows (too rare for stratified K-fold or reliable
          per-class metrics).

        With ``by`` the class shares are also broken down per level of that
        column (e.g. site, month), together with a chi-square test of
        independence between ``target`` and ``by`` (label shift across
        segments) and Cramér's V.
        """
        if target not in data.columns:
            raise ValueError(f"unknown column: {target!r}")
        if by is not None and by not in data.columns:
            raise ValueError(f"unknown column: {by!r}")
        if by is not None and by == target:
            raise ValueError("by must differ from target")
        if not 0.0 <= float(beta) < 1.0:
            raise ValueError("beta must be in [0, 1)")
        if float(ir_threshold) < 1.0:
            raise ValueError("ir_threshold must be >= 1")
        if not 0.0 < float(minority_ratio) <= 1.0:
            raise ValueError("minority_ratio must be in (0, 1]")
        if not isinstance(min_count, int) or isinstance(min_count, bool) or min_count < 1:
            raise ValueError("min_count must be a positive integer")

        labels = data[target]
        n_missing = int(labels.isna().sum())
        observed = labels.dropna()
        n = int(observed.size)
        if n == 0:
            raise ValueError(f"column {target!r} has no non-missing labels")
        counts_series = observed.value_counts(sort=False)
        if len(counts_series) > max_classes:
            raise ValueError(
                f"column {target!r} has {len(counts_series)} classes (> max_classes={max_classes}); "
                "it does not look like a classification target"
            )
        order = sorted(counts_series.index, key=lambda c: (-int(counts_series[c]), str(c)))
        counts = np.array([int(counts_series[c]) for c in order], dtype=float)
        k = len(order)
        shares = counts / n

        if k > 1:
            entropy = float(-np.sum(shares * np.log(shares)))
            evenness = entropy / math.log(k)
            gini_simpson = float(1.0 - np.sum(shares**2)) / (1.0 - 1.0 / k)
        else:
            entropy, evenness, gini_simpson = 0.0, 1.0, 1.0
        imbalance_ratio = float(counts.max() / counts.min())
        if imbalance_ratio < 1.5:
            severity = "balanced"
        elif imbalance_ratio < 3.0:
            severity = "mild"
        elif imbalance_ratio < 10.0:
            severity = "moderate"
        elif imbalance_ratio < 100.0:
            severity = "severe"
        else:
            severity = "extreme"

        beta_f = float(beta)
        if beta_f == 0.0:
            effective = np.ones(k)
        else:
            effective = -np.expm1(counts * math.log(beta_f)) / (1.0 - beta_f)
        cb = 1.0 / effective
        cb = cb * k / cb.sum()
        inv = n / (k * counts)

        cut = float(minority_ratio) / k
        classes = []
        for i, c in enumerate(order):
            classes.append(
                {
                    "class": c.item() if hasattr(c, "item") else c,
                    "count": int(counts[i]),
                    "share": float(shares[i]),
                    "effective_number": float(effective[i]),
                    "class_balanced_weight": float(cb[i]),
                    "inverse_frequency_weight": float(inv[i]),
                    "minority": bool(k > 1 and shares[i] < cut),
                    "too_few": bool(counts[i] < min_count),
                }
            )
        result: dict[str, object] = {
            "target": target,
            "n_rows": n,
            "n_missing": n_missing,
            "n_classes": k,
            "majority_class": classes[0]["class"],
            "minority_class": classes[-1]["class"],
            "imbalance_ratio": imbalance_ratio,
            "imbalanced": bool(imbalance_ratio > float(ir_threshold)),
            "severity": severity,
            "entropy": entropy,
            "evenness": float(evenness),
            "gini_simpson": float(gini_simpson),
            "beta": beta_f,
            "classes": classes,
            "minority_classes": [r["class"] for r in classes if r["minority"]],
            "too_few": [r["class"] for r in classes if r["too_few"]],
        }

        if by is not None:
            frame = data.loc[labels.notna(), [target, by]].dropna()
            table = pd.crosstab(frame[by], frame[target])
            table = table.reindex(columns=[c for c in order if c in table.columns])
            groups = []
            for level, row in table.iterrows():
                total = int(row.sum())
                group_counts = row.to_numpy(dtype=float)
                present = group_counts[group_counts > 0]
                groups.append(
                    {
                        "level": level.item() if hasattr(level, "item") else level,
                        "n_rows": total,
                        "shares": {
                            (c.item() if hasattr(c, "item") else c): float(v / total) for c, v in zip(table.columns, group_counts)
                        },
                        "imbalance_ratio": float(present.max() / present.min()) if present.size else float("nan"),
                        "missing_classes": [
                            (c.item() if hasattr(c, "item") else c) for c, v in zip(table.columns, group_counts) if v == 0
                        ],
                    }
                )
            obs = table.to_numpy(dtype=float)
            stat, p_value, dof, cramer = float("nan"), float("nan"), 0, float("nan")
            if obs.shape[0] > 1 and obs.shape[1] > 1:
                expected = obs.sum(axis=1, keepdims=True) * obs.sum(axis=0, keepdims=True) / obs.sum()
                stat = float(np.sum((obs - expected) ** 2 / expected))
                dof = (obs.shape[0] - 1) * (obs.shape[1] - 1)
                p_value = DatasetAuditor.chi_square_sf(stat, dof)
                cramer = math.sqrt(stat / (obs.sum() * (min(obs.shape) - 1)))
            result["by"] = {
                "column": by,
                "groups": groups,
                "chi_square": stat,
                "dof": int(dof),
                "p_value": p_value,
                "cramers_v": cramer,
            }
        return result

    def digit_heaping_report(
        self,
        data: pd.DataFrame,
        *,
        columns: Sequence[str] | None = None,
        top: int = 20,
        min_samples: int = 50,
        decimals: int | None = None,
        min_range_units: int = 50,
        alpha: float = 0.05,
    ) -> list[dict[str, object]]:
        """Detect terminal-digit preference ("heaping") in numeric columns.

        Values recorded by people (ages, weights, blood pressure, hours,
        self-reported income) pile up on round numbers: last digits 0 and 5
        are over-represented. For a quantity measured at resolution
        ``10**-decimals`` that spans many units, the last recorded digit
        should be close to uniform over 0-9, so heaping signals rounding,
        estimation or fabrication.

        For each numeric column the recording resolution is inferred as the
        fewest decimals (0-6) at which every finite value is an integer
        multiple of ``10**-decimals`` (override with ``decimals``). The last
        digit of ``round(|x| * 10**decimals)`` is tested for uniformity with a
        Pearson chi-square test (9 degrees of freedom). The report also
        gives a Whipple-style index ``share(0 or 5) / 0.2`` (1 means no
        heaping, 5 means every value ends in 0 or 5) and the most
        over-represented digit.

        Columns with fewer than ``min_samples`` finite values, or whose
        range covers fewer than ``min_range_units`` recording units (where
        the last digit cannot be uniform), are skipped. Rows are sorted by
        ascending p-value and the first ``top`` are returned.
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")
        if not isinstance(min_samples, int) or isinstance(min_samples, bool) or min_samples < 10:
            raise ValueError("min_samples must be an integer >= 10")
        if decimals is not None and (
            not isinstance(decimals, int) or isinstance(decimals, bool) or not 0 <= decimals <= 6
        ):
            raise ValueError("decimals must be an integer in [0, 6]")
        if not isinstance(min_range_units, int) or isinstance(min_range_units, bool) or min_range_units < 1:
            raise ValueError("min_range_units must be a positive integer")
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must be in (0, 1)")

        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        if columns is None:
            numeric_cols = [
                c
                for c in frame.columns
                if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])
            ]
        else:
            numeric_cols = list(columns)
            missing = [c for c in numeric_cols if c not in frame.columns]
            if missing:
                raise ValueError(f"unknown columns: {missing}")

        rows: list[dict[str, object]] = []
        for column in numeric_cols:
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if values.size < min_samples:
                continue
            abs_vals = np.abs(values)
            if decimals is None:
                resolution = None
                for d in range(7):
                    scaled = abs_vals * 10.0**d
                    if np.all(np.abs(scaled - np.round(scaled)) <= 1e-6 * np.maximum(1.0, scaled)):
                        resolution = d
                        break
                if resolution is None:
                    continue  # continuous / unrounded values: no terminal digit
            else:
                resolution = decimals
            units = np.round(abs_vals * 10.0**resolution)
            if float(values.max() - values.min()) * 10.0**resolution < min_range_units:
                continue
            digits = np.mod(units, 10).astype(int)
            observed = np.bincount(digits, minlength=10).astype(float)
            n = float(observed.sum())
            expected = n / 10.0
            chi = float(np.sum((observed - expected) ** 2 / expected))
            pvalue = DatasetAuditor.chi_square_sf(chi, 9)
            shares = observed / n
            whipple = float((shares[0] + shares[5]) / 0.2)
            preferred = int(np.argmax(observed))
            rows.append(
                {
                    "column": column,
                    "n": int(n),
                    "decimals": int(resolution),
                    "chi_square": chi,
                    "p_value": pvalue,
                    "whipple_index": whipple,
                    "preferred_digit": preferred,
                    "preferred_share": float(shares[preferred]),
                    "digit_shares": {str(d): float(shares[d]) for d in range(10)},
                    "suspect": bool(pvalue < float(alpha)),
                }
            )

        rows.sort(key=lambda r: (float(r["p_value"]), str(r["column"])))
        return rows[:top]

    @staticmethod
    def _mmd_unbiased_stats(K: np.ndarray, labels_list: list[np.ndarray]) -> list[float]:
        """Unbiased MMD^2 for each boolean ``labels`` vector (True = reference) over Gram ``K``."""
        diag = np.diag(K)
        out = []
        for lab in labels_list:
            a = lab.astype(float)
            b = 1.0 - a
            n1, n2 = a.sum(), b.sum()
            Ka = K @ a
            Kb = K @ b
            sxx = (a @ Ka - a @ diag) / (n1 * (n1 - 1.0))
            syy = (b @ Kb - b @ diag) / (n2 * (n2 - 1.0))
            sxy = (b @ Ka) / (n1 * n2)
            out.append(float(sxx + syy - 2.0 * sxy))
        return out

    @staticmethod
    def _rbf_median_gram(Z: np.ndarray) -> tuple[np.ndarray, float]:
        sq = np.sum(Z * Z, axis=1)
        d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * Z @ Z.T, 0.0)
        upper = d2[np.triu_indices(len(Z), k=1)]
        upper = upper[upper > 0]
        h2 = float(np.median(upper)) if upper.size else 1.0
        return np.exp(-d2 / h2), math.sqrt(h2 / 2.0)

    def data_complexity_report(
        self,
        data: pd.DataFrame,
        target: str,
        *,
        features: Sequence[str] | None = None,
        max_rows: int = 2000,
        n3_threshold: float = 0.2,
        seed: int = 0,
    ) -> dict[str, object]:
        """Classification data-complexity measures (Ho & Basu, 2002).

        Answers "how hard is this labelled dataset, independent of any model?"
        using the classic geometric measures, with the conventions of the
        Lorena et al. (2019) survey (every measure lies in ``[0, 1]`` and
        *higher means harder*):

        * **Feature overlap** – ``F1`` maximum Fisher's discriminant ratio,
          reported as ``1 / (1 + max_j r_j)`` with
          ``r_j = sum_c n_c (mu_cj - mu_j)^2 / sum_c sum_i (x_ij - mu_cj)^2``
          (``max_fisher_ratio`` gives the raw ``max r_j``); ``F2`` volume of
          the per-feature overlap region of each class pair and ``F3`` the
          maximum individual feature efficiency (fraction of rows still in the
          overlap of the *best* feature), both averaged over class pairs.
        * **Neighbourhood** – ``N1`` fraction of rows joined to a row of
          another class in the Euclidean minimum spanning tree; ``N2``
          ``r / (1 + r)`` with ``r`` the ratio of summed intra-class to
          extra-class nearest-neighbour distances; ``N3`` leave-one-out 1-NN
          error rate.
        * **Dimensionality** – ``T2`` = features / rows.

        Numeric feature columns are min-max scaled; rows with a missing
        feature or label are dropped. At most ``max_rows`` rows (random
        sample with ``seed``) are used, because ``N1``–``N3`` need the full
        pairwise distance matrix. ``hard_to_separate`` is ``N3 > n3_threshold``.
        """
        if target not in data.columns:
            raise ValueError(f"unknown column: {target!r}")
        if not isinstance(max_rows, int) or isinstance(max_rows, bool) or max_rows < 4:
            raise ValueError("max_rows must be an integer >= 4")
        if not 0.0 <= float(n3_threshold) <= 1.0:
            raise ValueError("n3_threshold must be in [0, 1]")
        if features is None:
            cols = [c for c in data.columns if c != target and pd.api.types.is_numeric_dtype(data[c])
                    and not pd.api.types.is_bool_dtype(data[c])]
        else:
            cols = list(features)
            missing = [c for c in cols if c not in data.columns]
            if missing:
                raise ValueError(f"unknown column(s): {missing}")
            if target in cols:
                raise ValueError("target must not be listed in features")
            bad = [c for c in cols if not pd.api.types.is_numeric_dtype(data[c])]
            if bad:
                raise ValueError(f"non-numeric feature column(s): {bad}")
        if not cols:
            raise ValueError("no numeric feature columns to analyse")
        excluded = [c for c in data.columns if c != target and c not in cols]

        frame = data[cols + [target]].dropna()
        n_dropped = int(len(data) - len(frame))
        if len(frame) > max_rows:
            frame = frame.sample(n=max_rows, random_state=seed)
        y_raw = frame[target].to_numpy()
        classes, y = np.unique(y_raw.astype(str), return_inverse=True)
        if classes.size < 2:
            raise ValueError("need at least two classes with complete rows")
        X = frame[cols].to_numpy(dtype=float)
        lo, hi = X.min(axis=0), X.max(axis=0)
        span = np.where(hi > lo, hi - lo, 1.0)
        X = (X - lo) / span
        n, d = X.shape
        k = int(classes.size)

        # F1: maximum Fisher discriminant ratio (multi-class form).
        mu = X.mean(axis=0)
        between = np.zeros(d)
        within = np.zeros(d)
        for c in range(k):
            Xc = X[y == c]
            between += Xc.shape[0] * (Xc.mean(axis=0) - mu) ** 2
            within += ((Xc - Xc.mean(axis=0)) ** 2).sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(within > 1e-12, between / np.where(within > 1e-12, within, 1.0),
                             np.where(between > 1e-12, np.inf, 0.0))
        max_ratio = float(ratio.max())
        f1 = 0.0 if math.isinf(max_ratio) else 1.0 / (1.0 + max_ratio)

        # F2 / F3 over class pairs (one-vs-one).
        f2_vals, f3_vals = [], []
        for a in range(k):
            for b in range(a + 1, k):
                Xa, Xb = X[y == a], X[y == b]
                minmax = np.minimum(Xa.max(axis=0), Xb.max(axis=0))
                maxmin = np.maximum(Xa.min(axis=0), Xb.min(axis=0))
                maxmax = np.maximum(Xa.max(axis=0), Xb.max(axis=0))
                minmin = np.minimum(Xa.min(axis=0), Xb.min(axis=0))
                overlap = np.maximum(0.0, minmax - maxmin)
                rng_ = maxmax - minmin
                frac = np.where(rng_ > 0, overlap / np.where(rng_ > 0, rng_, 1.0), 1.0)
                f2_vals.append(float(np.prod(frac)))
                Xab = np.vstack([Xa, Xb])
                inside = (Xab >= maxmin) & (Xab <= minmax)
                inside &= (minmax >= maxmin)  # no overlap region -> nobody inside
                f3_vals.append(float(inside.sum(axis=0).min() / Xab.shape[0]))
        f2 = float(np.mean(f2_vals))
        f3 = float(np.mean(f3_vals))

        # Pairwise distances for N1-N3.
        sq = np.sum(X * X, axis=1)
        D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * X @ X.T, 0.0))
        np.fill_diagonal(D, np.inf)

        # N1: Prim's MST, count rows touching a cross-class edge.
        in_tree = np.zeros(n, dtype=bool)
        best = np.full(n, np.inf)
        parent = np.full(n, -1)
        best[0] = 0.0
        borderline = np.zeros(n, dtype=bool)
        for _ in range(n):
            cand = np.where(in_tree, np.inf, best)
            u = int(np.argmin(cand))
            in_tree[u] = True
            if parent[u] >= 0 and y[parent[u]] != y[u]:
                borderline[u] = borderline[parent[u]] = True
            upd = (~in_tree) & (D[u] < best)
            best[upd] = D[u][upd]
            parent[upd] = u
        n1 = float(borderline.mean())

        # N2 and N3.
        same = y[:, None] == y[None, :]
        intra = np.where(same, D, np.inf).min(axis=1)
        extra = np.where(~same, D, np.inf).min(axis=1)
        finite_intra = np.isfinite(intra)
        intra_sum = float(intra[finite_intra].sum())
        extra_sum = float(extra.sum())
        r = intra_sum / extra_sum if extra_sum > 0 else float("inf")
        n2 = 1.0 if math.isinf(r) else r / (1.0 + r)
        nn = np.argmin(D, axis=1)
        n3 = float(np.mean(y[nn] != y))

        measures = {
            "F1": f1, "F2": f2, "F3": f3,
            "N1": n1, "N2": float(n2), "N3": n3,
            "T2": float(d / n),
        }
        return {
            "target": target,
            "features": cols,
            "excluded_columns": excluded,
            "n_rows_used": int(n),
            "n_rows_dropped_missing": n_dropped,
            "sampled": bool(len(data) - n_dropped > n),
            "n_classes": k,
            "classes": [str(c) for c in classes],
            "measures": measures,
            "max_fisher_ratio": max_ratio,
            "best_fisher_feature": cols[int(np.argmax(ratio))],
            "fisher_ratio_by_feature": {c: float(v) for c, v in zip(cols, ratio)},
            "borderline_rows": int(borderline.sum()),
            "n3_threshold": float(n3_threshold),
            "hard_to_separate": bool(n3 > float(n3_threshold)),
        }

    def mmd_drift_report(
        self,
        data: pd.DataFrame,
        reference: pd.DataFrame,
        *,
        columns: Sequence[str] | None = None,
        n_permutations: int = 200,
        alpha: float = 0.05,
        max_rows: int = 1000,
        random_state: int | None = 0,
        per_column: bool = True,
    ) -> dict[str, object]:
        """Multivariate drift test: kernel two-sample MMD with a permutation p-value.

        Per-column drift tests (PSI, KS, distances) cannot see a shift that
        only changes the *joint* distribution, e.g. a correlation flip that
        leaves every marginal unchanged. This report runs the kernel
        maximum mean discrepancy test (Gretton et al., JMLR 2012) on the
        shared numeric columns: rows with missing values are dropped, each
        side is subsampled to ``max_rows``, columns are standardized with the
        reference mean / standard deviation, and a Gaussian kernel with the
        median-heuristic bandwidth on the pooled sample is used. The statistic
        is the unbiased ``MMD^2_u``; its p-value comes from ``n_permutations``
        label permutations with the ``(b + 1) / (B + 1)`` correction.

        With ``per_column=True`` the same test is run on each column alone so
        you can tell whether the joint shift is explained by a marginal one.
        """
        if not isinstance(n_permutations, int) or isinstance(n_permutations, bool) or n_permutations < 1:
            raise ValueError("n_permutations must be a positive integer")
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must be strictly between 0 and 1")
        if not isinstance(max_rows, int) or isinstance(max_rows, bool) or max_rows < 5:
            raise ValueError("max_rows must be an integer >= 5")
        if columns is None:
            cols = [
                c for c in data.columns
                if c in reference.columns
                and pd.api.types.is_numeric_dtype(data[c])
                and pd.api.types.is_numeric_dtype(reference[c])
                and not pd.api.types.is_bool_dtype(data[c])
            ]
        else:
            cols = list(columns)
            for c in cols:
                if c not in data.columns or c not in reference.columns:
                    raise ValueError(f"column '{c}' is not in both datasets")
                if not (pd.api.types.is_numeric_dtype(data[c]) and pd.api.types.is_numeric_dtype(reference[c])):
                    raise ValueError(f"column '{c}' is not numeric")
        if not cols:
            raise ValueError("no shared numeric columns to compare")
        cur = data[cols].astype(float)
        ref = reference[cols].astype(float)
        cur_ok = cur.dropna()
        ref_ok = ref.dropna()
        if len(cur_ok) < 5 or len(ref_ok) < 5:
            raise ValueError("need at least 5 complete rows in each dataset")
        rng = np.random.default_rng(random_state)
        X = ref_ok.to_numpy()
        Y = cur_ok.to_numpy()
        if len(X) > max_rows:
            X = X[rng.choice(len(X), size=max_rows, replace=False)]
        if len(Y) > max_rows:
            Y = Y[rng.choice(len(Y), size=max_rows, replace=False)]
        mu = X.mean(axis=0)
        sd = X.std(axis=0, ddof=1)
        sd = np.where(sd > 0, sd, 1.0)
        Z = (np.vstack([X, Y]) - mu) / sd
        n1, n = len(X), len(X) + len(Y)
        base = np.zeros(n, dtype=bool)
        base[:n1] = True
        perms = [rng.permutation(base) for _ in range(n_permutations)]

        def _test(Zs: np.ndarray) -> tuple[float, float, float]:
            K, bw = DatasetAuditor._rbf_median_gram(Zs)
            stat = DatasetAuditor._mmd_unbiased_stats(K, [base])[0]
            null = np.asarray(DatasetAuditor._mmd_unbiased_stats(K, perms))
            p = (float(np.sum(null >= stat - 1e-12)) + 1.0) / (n_permutations + 1.0)
            return stat, p, bw

        stat, p_value, bandwidth = _test(Z)
        column_rows: list[dict[str, object]] = []
        if per_column:
            for j, c in enumerate(cols):
                s, p, _ = _test(Z[:, [j]])
                column_rows.append({"column": c, "mmd2": s, "p_value": p, "drift": bool(p < alpha)})
            column_rows.sort(key=lambda r: -float(r["mmd2"]))
        drift = bool(p_value < alpha)
        marginal = [r["column"] for r in column_rows if r["drift"]]
        if not drift:
            note = "No multivariate drift detected."
        elif per_column and not marginal:
            note = "Joint distribution shifted while no single column did: look at correlations / interactions."
        else:
            note = "Multivariate drift detected; marginally drifted columns: " + ", ".join(map(str, marginal)) if marginal else "Multivariate drift detected."
        return {
            "columns": cols,
            "n_reference": int(n1),
            "n_current": int(n - n1),
            "n_dropped_reference": int(len(ref) - len(ref_ok)),
            "n_dropped_current": int(len(cur) - len(cur_ok)),
            "bandwidth": bandwidth,
            "mmd2": stat,
            "p_value": p_value,
            "alpha": float(alpha),
            "n_permutations": n_permutations,
            "drift_detected": drift,
            "per_column": column_rows,
            "note": note,
        }

    def distribution_distance_report(
        self,
        data: pd.DataFrame,
        reference: pd.DataFrame,
        *,
        columns: Sequence[str] | None = None,
        bins: int = DEFAULT_DISTANCE_BINS,
        top: int = 20,
        js_threshold: float = DEFAULT_JS_DISTANCE_THRESHOLD,
    ) -> list[dict[str, object]]:
        """Bounded distribution distances between ``data`` and ``reference``.

        PSI and KS answer "did it move?"; these metrics answer "how far?" on
        scales that are comparable across columns. For every shared column:

        * ``js_distance``: Jensen-Shannon distance (base 2, so in ``[0, 1]``),
          the square root of the symmetric, smoothed KL divergence.
        * ``hellinger``: Hellinger distance, ``sqrt(1 - sum(sqrt(p * q)))``,
          also in ``[0, 1]``.
        * ``total_variation``: ``0.5 * sum(|p - q|)``, the largest possible
          difference in probability that the two samples give one event.

        Numeric columns are binned into ``bins`` equal-frequency buckets from
        the reference quantiles, with open outer edges so values outside the
        reference range land in the edge buckets. They also get an exact
        ``wasserstein`` (earth mover's / W1) distance on the raw values and
        ``wasserstein_scaled``, which is W1 divided by the reference standard
        deviation so it is unit-free. Categorical columns use level
        proportions over the union of observed levels, and their Wasserstein
        fields are ``None``.

        ``drifted`` is ``js_distance >= js_threshold``. Rows are sorted by
        descending ``js_distance`` and truncated to ``top``.
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")
        if not isinstance(bins, int) or isinstance(bins, bool) or bins < 2:
            raise ValueError("bins must be an integer >= 2")
        if (
            isinstance(js_threshold, bool)
            or not isinstance(js_threshold, (int, float))
            or not math.isfinite(float(js_threshold))
            or not 0.0 <= float(js_threshold) <= 1.0
        ):
            raise ValueError("js_threshold must be a number between 0 and 1")

        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        ref = reference if isinstance(reference, pd.DataFrame) else pd.DataFrame(reference)
        if columns is None:
            selected = [c for c in frame.columns if c in ref.columns]
        else:
            selected = list(columns)
            missing = [c for c in selected if c not in frame.columns or c not in ref.columns]
            if missing:
                raise ValueError(f"columns not present in both frames: {missing}")

        rows: list[dict[str, object]] = []
        for column in selected:
            current = frame[column]
            baseline = ref[column]
            numeric = DatasetAuditor._psi_use_numeric(baseline, current)
            wasserstein: float | None = None
            scaled: float | None = None
            if numeric:
                base_vals = pd.to_numeric(baseline, errors="coerce").to_numpy(dtype=float)
                cur_vals = pd.to_numeric(current, errors="coerce").to_numpy(dtype=float)
                base_vals = base_vals[np.isfinite(base_vals)]
                cur_vals = cur_vals[np.isfinite(cur_vals)]
                if base_vals.size < 1 or cur_vals.size < 1:
                    continue
                p, q = DatasetAuditor._quantile_bin_shares(base_vals, cur_vals, bins)
                wasserstein = DatasetAuditor.wasserstein_distance(base_vals, cur_vals)
                std = float(np.std(base_vals))
                scaled = wasserstein / std if std > 0.0 else None
                n_ref, n_cur = int(base_vals.size), int(cur_vals.size)
            else:
                base = baseline.dropna().astype(str)
                cur = current.dropna().astype(str)
                if base.size < 1 or cur.size < 1:
                    continue
                levels = sorted(set(base.unique()).union(cur.unique()))
                base_counts = base.value_counts()
                cur_counts = cur.value_counts()
                p = np.array([float(base_counts.get(lv, 0)) for lv in levels]) / base.size
                q = np.array([float(cur_counts.get(lv, 0)) for lv in levels]) / cur.size
                n_ref, n_cur = int(base.size), int(cur.size)
            js = DatasetAuditor._js_distance(p, q)
            hellinger = float(
                math.sqrt(max(0.0, 1.0 - float(np.sum(np.sqrt(p * q)))))
            )
            rows.append(
                {
                    "column": column,
                    "kind": "numeric" if numeric else "categorical",
                    "n_reference": n_ref,
                    "n_current": n_cur,
                    "js_distance": js,
                    "hellinger": min(hellinger, 1.0),
                    "total_variation": float(0.5 * np.sum(np.abs(p - q))),
                    "wasserstein": wasserstein,
                    "wasserstein_scaled": scaled,
                    "drifted": bool(js >= float(js_threshold)),
                }
            )

        rows.sort(key=lambda r: (-float(r["js_distance"]), str(r["column"])))
        return rows[:top]

    @staticmethod
    def wasserstein_distance(left: Sequence[float], right: Sequence[float]) -> float:
        """Exact 1-Wasserstein distance between two 1-D empirical samples.

        Integrates ``|F_left(x) - F_right(x)|`` over the merged support,
        which matches ``scipy.stats.wasserstein_distance`` for unweighted
        samples.
        """
        a = np.sort(np.asarray(left, dtype=float))
        b = np.sort(np.asarray(right, dtype=float))
        if a.size == 0 or b.size == 0:
            raise ValueError("both samples must be non-empty")
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            raise ValueError("samples must be finite")
        support = np.sort(np.concatenate([a, b]))
        widths = np.diff(support)
        cdf_a = np.searchsorted(a, support[:-1], side="right") / a.size
        cdf_b = np.searchsorted(b, support[:-1], side="right") / b.size
        return float(np.sum(np.abs(cdf_a - cdf_b) * widths))

    @staticmethod
    def _quantile_bin_shares(
        baseline: np.ndarray, current: np.ndarray, bins: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Shares per reference-quantile bucket, with open outer edges."""
        n_bins = max(1, min(int(bins), int(baseline.size)))
        inner = np.unique(
            np.quantile(baseline, [i / n_bins for i in range(1, n_bins)])
        ) if n_bins > 1 else np.array([], dtype=float)
        # Bucket i holds values in (edge[i-1], edge[i]]; ties stay together.
        base_idx = np.searchsorted(inner, baseline, side="left")
        cur_idx = np.searchsorted(inner, current, side="left")
        width = inner.size + 1
        p = np.bincount(base_idx, minlength=width).astype(float) / baseline.size
        q = np.bincount(cur_idx, minlength=width).astype(float) / current.size
        return p, q

    @staticmethod
    def _js_distance(p: np.ndarray, q: np.ndarray) -> float:
        """Jensen-Shannon distance (base 2) between two probability vectors."""
        m = 0.5 * (p + q)

        def _kl(a: np.ndarray) -> float:
            mask = a > 0
            return float(np.sum(a[mask] * np.log2(a[mask] / m[mask])))

        divergence = 0.5 * _kl(p) + 0.5 * _kl(q)
        return float(min(1.0, math.sqrt(max(0.0, divergence))))

    def _risk_score(self, issues: Sequence[AuditIssue]) -> float:
        """Fold every blocking finding into one bounded 0-100 score.

        An error contributes its check's weight in full and a warning half of
        it; ``info`` findings describe the dataset rather than fault it, so
        they add nothing. Checks without an explicit weight count at
        :data:`DEFAULT_RISK_WEIGHT`, and the total is capped so a pathological
        dataset cannot leave the fixed range.
        """

        total = 0.0
        for issue in issues:
            if issue.severity == "info":
                continue
            weight = self.severity_weights.get(issue.check, DEFAULT_RISK_WEIGHT)
            multiplier = 1.0 if issue.severity == "error" else RISK_WARNING_FACTOR
            total += weight * multiplier
        return round(min(total, MAX_RISK_SCORE), 1)

    def audit_csv(
        self,
        data_path: str,
        *,
        reference_path: str | None = None,
        label_column: str | None = None,
        expected_columns: Sequence[str] | None = None,
        require_column_order: bool = False,
        unique_together: Sequence[Sequence[str]] | None = None,
        encoding: str | None = None,
        delimiter: str | None = None,
    ) -> AuditReport:
        return self.audit_file(
            data_path,
            reference_path=reference_path,
            label_column=label_column,
            expected_columns=expected_columns,
            require_column_order=require_column_order,
            unique_together=unique_together,
            encoding=encoding,
            delimiter=delimiter,
        )

    def audit_file(
        self,
        data_path: str,
        *,
        reference_path: str | None = None,
        label_column: str | None = None,
        expected_columns: Sequence[str] | None = None,
        require_column_order: bool = False,
        unique_columns: Sequence[str] | None = None,
        unique_together: Sequence[Sequence[str]] | None = None,
        encoding: str | None = None,
        delimiter: str | None = None,
        sample_rows: int | None = None,
        sample_seed: int | None = None,
    ) -> AuditReport:
        """Audit a dataset on disk.

        ``encoding`` and ``delimiter`` are handed to the reader for both the
        dataset and the reference, so a latin-1 or semicolon-separated pair
        loads the same way through the file API as through ``load_dataframe``.
        """

        data = self.load_dataframe(data_path, encoding=encoding, delimiter=delimiter)
        reference = (
            self.load_dataframe(reference_path, encoding=encoding, delimiter=delimiter)
            if reference_path
            else None
        )
        return self.audit_dataframe(
            data,
            reference=reference,
            label_column=label_column,
            expected_columns=expected_columns,
            require_column_order=require_column_order,
            unique_columns=unique_columns,
            unique_together=unique_together,
            sample_rows=sample_rows,
            sample_seed=sample_seed,
        )

    def audit_many(
        self,
        data_paths: Sequence[str | Path],
        *,
        reference_path: str | Path | None = None,
        label_column: str | None = None,
        expected_columns: Sequence[str] | None = None,
        require_column_order: bool = False,
        unique_columns: Sequence[str] | None = None,
        unique_together: Sequence[Sequence[str]] | None = None,
        encoding: str | None = None,
        delimiter: str | None = None,
    ) -> BatchAuditReport:
        """Audit multiple datasets while preserving input order.

        The same optional reference and validation settings are applied to
        every path.  Results are keyed by the caller-provided path spelling so
        a batch can be joined back to its manifest without path rewriting.
        """

        reports = {
            str(path): self.audit_file(
                path,
                reference_path=str(reference_path) if reference_path is not None else None,
                label_column=label_column,
                expected_columns=expected_columns,
                require_column_order=require_column_order,
                unique_columns=unique_columns,
                unique_together=unique_together,
                encoding=encoding,
                delimiter=delimiter,
            )
            for path in data_paths
        }
        return BatchAuditReport(reports=reports)

    @staticmethod
    def load_dataframe(
        path: str | Path,
        encoding: str | None = None,
        delimiter: str | None = None,
    ) -> pd.DataFrame:
        """Load a tabular dataset from CSV, TSV, JSONL/NDJSON, Parquet, or Excel.

        Text formats may additionally carry a compression suffix, for example
        ``.csv.gz``. pandas infers the codec from the filename, so the suffix is
        only stripped here to work out which reader to dispatch to.

        ``encoding`` applies to the text formats only; Parquet and Excel carry
        their own encoding information and ignore it.

        ``delimiter`` overrides the separator for delimited text. Without it,
        ``.csv`` and ``.tsv`` use their conventional separators and ``.txt`` is
        sniffed, since the extension says nothing about the format.
        """

        if DatasetAuditor._is_remote(path):
            return DatasetAuditor._load_remote(str(path), encoding, delimiter)

        dataset_path = Path(path)
        suffix = DatasetAuditor._data_suffix(dataset_path)

        if suffix in {".csv", ".tsv", ".txt"}:
            sep = delimiter or DatasetAuditor._default_delimiter(
                suffix, dataset_path, encoding
            )
            return pd.read_csv(dataset_path, sep=sep, encoding=encoding)
        if suffix in {".jsonl", ".ndjson"}:
            return pd.read_json(dataset_path, lines=True, encoding=encoding)
        if suffix == ".parquet":
            return pd.read_parquet(dataset_path)
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(dataset_path, engine="openpyxl" if suffix == ".xlsx" else "xlrd")

        raise ValueError(
            f"Unsupported dataset format for `{dataset_path}`. "
            "Supported formats are .csv, .tsv, .txt, .jsonl, .ndjson, .parquet, "
            "and .xlsx/.xls, optionally compressed with "
            f"{', '.join(sorted(COMPRESSION_SUFFIXES))}."
        )

    @staticmethod
    def _default_delimiter(
        suffix: str, dataset_path: Path, encoding: str | None
    ) -> str:
        """Pick a separator for a delimited text file.

        ``.csv`` and ``.tsv`` name their separator by convention. ``.txt`` does
        not, so the first non-empty line is sniffed against the delimiters that
        actually occur in exported data. Sniffing failures fall back to a comma
        rather than raising, so a one-column ``.txt`` still loads.
        """

        if suffix == ".csv":
            return ","
        if suffix == ".tsv":
            return "\t"

        try:
            with open(
                dataset_path, "r", encoding=encoding or "utf-8", newline=""
            ) as handle:
                sample = handle.readline()
                while sample.strip() == "" and sample != "":
                    sample = handle.readline()
        except (OSError, UnicodeDecodeError):
            return ","

        if not sample.strip():
            return ","

        # csv.Sniffer misreads text containing prose, so count instead: the
        # candidate appearing most often on the header line wins.
        counts = {candidate: sample.count(candidate) for candidate in ("\t", "|", ";", ",")}
        best = max(counts, key=lambda candidate: counts[candidate])
        return best if counts[best] else ","

    @staticmethod
    def _is_remote(path: str | Path) -> bool:
        """True when the path is a URL pandas should fetch rather than open."""

        return str(path).startswith(REMOTE_SCHEMES)

    @staticmethod
    def _load_remote(
        url: str, encoding: str | None, delimiter: str | None
    ) -> pd.DataFrame:
        """Read a dataset from a remote URL.

        pandas delegates object-store URLs to fsspec, so the URL is handed over
        untouched — normalizing it through Path would collapse the `//` after
        the scheme. Only the suffix is inspected here, to pick a reader.
        """

        # Strip any query string before looking at the extension.
        without_query = url.split("?", 1)[0].split("#", 1)[0]
        suffix = DatasetAuditor._data_suffix(PurePosixPath(without_query))

        if suffix in {".csv", ".tsv", ".txt"}:
            sep = delimiter or (",", "\t")[suffix == ".tsv"]
            return pd.read_csv(url, sep=sep, encoding=encoding)
        if suffix in {".jsonl", ".ndjson"}:
            return pd.read_json(url, lines=True, encoding=encoding)
        if suffix == ".parquet":
            return pd.read_parquet(url)
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(url, engine="openpyxl" if suffix == ".xlsx" else "xlrd")

        raise ValueError(
            f"Unsupported dataset format for remote path `{url}`. "
            "Supported formats are .csv, .tsv, .txt, .jsonl, .ndjson, .parquet, "
            "and .xlsx/.xls."
        )

    @staticmethod
    def _data_suffix(dataset_path: Path | PurePosixPath) -> str:
        """Return the format suffix, ignoring a trailing compression suffix."""

        suffixes = [suffix.lower() for suffix in dataset_path.suffixes]
        if suffixes and suffixes[-1] in COMPRESSION_SUFFIXES:
            # `.csv.gz` -> `.csv`; a bare `.gz` leaves nothing to dispatch on.
            return suffixes[-2] if len(suffixes) > 1 else ""
        return dataset_path.suffix.lower()

    def _missingness(self, data: pd.DataFrame, issues: list[AuditIssue]) -> dict[str, float]:
        ratios = (data.isna().mean()).sort_values(ascending=False)
        missingness: dict[str, float] = {}
        for column, ratio in ratios.items():
            ratio = float(ratio)
            if ratio <= 0:
                continue
            missingness[column] = ratio
            if ratio >= self.missing_threshold:
                issues.append(
                    AuditIssue(
                        check="missingness",
                        severity="warning",
                        message=(
                            f"{ratio:.1%} missing values exceed the {self.missing_threshold:.1%} threshold."
                        ),
                        column=column,
                        observed=ratio,
                        threshold=self.missing_threshold,
                    )
                )
        return missingness

    def _check_missing_cooccurrence(
        self,
        data: pd.DataFrame,
        issues: list[AuditIssue],
    ) -> None:
        """Flag column pairs that are missing in the same rows.

        Two columns that are empty together are rarely an accident: a derived
        column computed from a sparsely populated source, a shared export bug,
        or an optional field gated behind the same condition. The per-column
        missingness check cannot see the pattern, so an opt-in scan looks at
        every pair of columns with any missing values and reports those whose
        missingness indicators are positively correlated. The score is the
        Pearson correlation of the two boolean masks (the phi coefficient for
        binary data), which reaches 1.0 when both columns are always empty
        together and is undefined — reported as zero — when either column is
        constant.
        """

        if not self.missing_cooccurrence_check:
            return
        missing_columns = [
            column for column in data.columns if bool(data[column].isna().any())
        ]
        if len(missing_columns) < 2:
            return

        missing = data[missing_columns].isna()
        pairs: list[tuple[int, float, str, str]] = []
        for i in range(len(missing_columns)):
            left = missing_columns[i]
            for right in missing_columns[i + 1:]:
                co_count = int((missing[left] & missing[right]).sum())
                if co_count < self.missing_cooccurrence_min_count:
                    continue
                score = float(missing[left].corr(missing[right]))
                if score != score:  # NaN: one mask is constant
                    score = 0.0
                pairs.append((co_count, score, str(left), str(right)))

        # Most joined first, then most strongly correlated, then by name so
        # the ordering stays deterministic across runs.
        pairs.sort(key=lambda pair: (-pair[0], -pair[1], pair[2], pair[3]))
        if self.missing_cooccurrence_top is not None:
            pairs = pairs[: self.missing_cooccurrence_top]

        for co_count, score, left, right in pairs:
            issues.append(
                AuditIssue(
                    check="missing_cooccurrence",
                    severity="warning",
                    message=(
                        f"Columns '{left}' and '{right}' are both missing in "
                        f"{co_count} row(s) (missingness correlation {score:.2f})."
                    ),
                    column=f"{left},{right}",
                    observed=co_count,
                    threshold=self.missing_cooccurrence_min_count,
                )
            )

    def _check_column_names(self, data: pd.DataFrame, issues: list[AuditIssue]) -> None:
        """Flag column names that tend to break downstream tooling.

        These are warnings, not errors: pandas is happy with any of them, but
        they routinely cause trouble once the frame reaches SQL, Parquet
        round-trips, ``df.query`` or attribute access.
        """

        seen: dict[str, str] = {}
        exact_seen: set[str] = set()
        for column in data.columns:
            name = str(column)

            if name in exact_seen:
                issues.append(
                    AuditIssue(
                        check="column_names",
                        severity="error",
                        message=(
                            "Duplicate column name: selecting it returns a frame "
                            "rather than a series, which breaks most downstream code."
                        ),
                        column=name,
                        observed=repr(name),
                    )
                )
                continue
            exact_seen.add(name)

            if name != name.strip():
                issues.append(
                    AuditIssue(
                        check="column_names",
                        severity="warning",
                        message="Column name has leading or trailing whitespace.",
                        column=name,
                        observed=repr(name),
                    )
                )

            if not name.strip():
                issues.append(
                    AuditIssue(
                        check="column_names",
                        severity="error",
                        message="Column name is empty or whitespace only.",
                        column=name,
                        observed=repr(name),
                    )
                )
                continue

            if any(char.isspace() for char in name.strip()):
                issues.append(
                    AuditIssue(
                        check="column_names",
                        severity="warning",
                        message=(
                            "Column name contains whitespace, which blocks "
                            "attribute access and needs quoting in df.query()."
                        ),
                        column=name,
                        observed=repr(name),
                    )
                )

            lowered = name.strip().lower()
            if lowered in seen and seen[lowered] != name:
                issues.append(
                    AuditIssue(
                        check="column_names",
                        severity="error",
                        message=(
                            f"Column name differs from `{seen[lowered]}` only by case "
                            "or surrounding whitespace, which collides in "
                            "case-insensitive stores such as SQL Server."
                        ),
                        column=name,
                        observed=repr(name),
                    )
                )
            else:
                seen.setdefault(lowered, name)

    def _check_whitespace_values(
        self, data: pd.DataFrame, issues: list[AuditIssue]
    ) -> None:
        """Flag text values damaged by padding or invisible characters.

        These characters survive copy-paste from spreadsheets and web forms;
        only textual columns are scanned, since numeric parsing rejects the
        padding on its own.
        """

        for position, column in enumerate(data.columns):
            col = data.iloc[:, position]
            if not (
                isinstance(col.dtype, pd.CategoricalDtype)
                or col.dtype == object
                or pd.api.types.is_string_dtype(col)
            ):
                continue
            values = col.dropna().astype(str)
            if values.empty:
                continue
            padded = int((values != values.str.strip()).sum())
            if padded:
                issues.append(
                    AuditIssue(
                        check="whitespace",
                        severity="warning",
                        message=f"{padded} value(s) have leading or trailing whitespace.",
                        column=str(column),
                        observed=padded,
                    )
                )
            mask = values.str.contains(INVISIBLE_CHAR_PATTERN, regex=True)
            invisible = int(mask.sum())
            if invisible:
                issues.append(
                    AuditIssue(
                        check="whitespace",
                        severity="warning",
                        message=(
                            f"{invisible} value(s) contain invisible characters "
                            "such as zero-width spaces."
                        ),
                        column=str(column),
                        observed=invisible,
                    )
                )

    def _check_special_codes(self, data: pd.DataFrame, issues: list[AuditIssue]) -> None:
        """Note survey codes such as 98 or 99 that were left in as measurements."""
        from .special_codes import special_codes_report

        for row in special_codes_report(data)["columns"]:  # type: ignore[attr-defined]
            codes = ", ".join(str(code["value"]) for code in row["codes"])
            issues.append(
                AuditIssue(
                    check="special_codes",
                    severity="info",
                    column=str(row["column"]),
                    message=(
                        f"{row['coded_rows']} row(s) ({row['coded_share']:.1%}) hold {codes}, "
                        "which look like survey codes, not measurements. The mean is "
                        f"{row['mean']:.4g} with them and {row['mean_without_codes']:.4g} "
                        "without. Check the codebook."
                    ),
                    observed=row["coded_rows"],
                )
            )

    def _check_null_patterns(
        self,
        data: pd.DataFrame,
        issues: list[AuditIssue],
        *,
        threshold: float = DEFAULT_NULL_PATTERN_THRESHOLD,
    ) -> None:
        """Flag text columns containing literal null-pattern strings.

        Many datasets encode missingness as literal strings like "NA", "NULL",
        "N/A", "", "None", "nan", etc. instead of using proper NaN/None.
        This check detects such patterns in text/categorical columns when they
        exceed a configured fraction of non-null values.
        """
        if threshold <= 0:
            return
        for position, column in enumerate(data.columns):
            col = data.iloc[:, position]
            if not (
                isinstance(col.dtype, pd.CategoricalDtype)
                or col.dtype == object
                or pd.api.types.is_string_dtype(col)
            ):
                continue
            values = col.dropna().astype(str)
            if values.empty:
                continue
            total = len(values)
            # Count values that match known null patterns (case-insensitive)
            lowered = values.str.lower()
            null_like = lowered.isin(NULL_PATTERNS_LOWER)
            count = int(null_like.sum())
            if count == 0:
                continue
            ratio = count / total
            if ratio >= threshold:
                examples = (
                    values[null_like]
                    .unique()[:5]
                    .tolist()
                )
                issues.append(
                    AuditIssue(
                        check="null_pattern",
                        severity="warning",
                        message=(
                            f"{count} value(s) ({ratio:.1%}) match common null "
                            f"patterns (e.g., {', '.join(repr(e) for e in examples)}). "
                            f"Consider converting to proper missing values."
                        ),
                        column=str(column),
                        observed=ratio,
                        threshold=threshold,
                    )
                )

    def _check_sensitive_values(
        self,
        data: pd.DataFrame,
        issues: list[AuditIssue],
    ) -> None:
        """Flag text values shaped like email, phone, or SSN records.

        Opt-in because false positives are possible: a code column could
        legitimately contain ``123-456-7890``. The scan is meant to surface
        payloads that need a data-governance decision, so each flagged column
        names the pattern kind and the number of matching values.
        """

        for position, column in enumerate(data.columns):
            col = data.iloc[:, position]
            if not (
                isinstance(col.dtype, pd.CategoricalDtype)
                or col.dtype == object
                or pd.api.types.is_string_dtype(col)
            ):
                continue
            values = col.dropna().astype(str)
            if values.empty:
                continue
            for kind, pattern in SENSITIVE_PATTERNS:
                mask = values.str.contains(pattern)
                count = int(mask.sum())
                if count:
                    issues.append(
                        AuditIssue(
                            check="sensitive",
                            severity="warning",
                            message=(
                                f"{count} value(s) match {kind} pattern "
                                f"(e.g., {values[mask].iloc[0]!r})."
                            ),
                            column=str(column),
                            observed=count,
                        )
                    )

    def _check_outliers(
        self,
        data: pd.DataFrame,
        issues: list[AuditIssue],
    ) -> None:
        """Flag numeric columns whose extreme-value share exceeds the allowance.

        Opt-in because many real-world columns have a legitimate long tail.
        Tukey IQR fences (the default) are robust to a few extremes; the
        z-score method is mean-based and more sensitive. Boolean columns are
        skipped: 0/1 is not an extreme-value problem. Non-finite values are
        dropped before the fences are computed.
        """

        method = self.outlier_method
        fence = self.outlier_threshold
        allowed = self.outlier_max_ratio

        for position, column in enumerate(data.columns):
            col = data.iloc[:, position]
            if not pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
                continue
            numeric = pd.to_numeric(col.dropna(), errors="coerce")
            numeric = numeric[np.isfinite(numeric.astype(float))]
            if numeric.empty:
                continue

            lower: float | None = None
            upper: float | None = None
            method_label: str
            if method == "iqr":
                if len(numeric) < 4:
                    continue
                q1 = float(numeric.quantile(0.25))
                q3 = float(numeric.quantile(0.75))
                iqr = q3 - q1
                if iqr <= 0:
                    continue
                lower = q1 - fence * iqr
                upper = q3 + fence * iqr
                mask = (numeric < lower) | (numeric > upper)
                method_label = "IQR"
            else:
                if len(numeric) < 2:
                    continue
                mean = float(numeric.mean())
                std = float(numeric.std(ddof=0))
                if std <= 0:
                    continue
                z_scores = (numeric - mean) / std
                mask = z_scores.abs() > fence
                method_label = "z-score"

            count = int(mask.sum())
            if count == 0:
                continue
            total = len(numeric)
            ratio = count / total
            if ratio <= allowed:
                continue

            flagged = numeric[mask]
            extremes: list[str] = []
            if lower is not None:
                lows = flagged[flagged < lower]
                highs = flagged[flagged > (upper if upper is not None else flagged.max())]
                if len(lows):
                    extremes.append(f"min={float(lows.min()):.4g}")
                if len(highs):
                    extremes.append(f"max={float(highs.max()):.4g}")
            else:
                extremes.append(f"min={float(flagged.min()):.4g}")
                extremes.append(f"max={float(flagged.max()):.4g}")

            if method == "iqr":
                detail = (
                    f"fences [{_format_stat(lower)}, {_format_stat(upper)}], "
                    f"k={fence:g}"
                )
            else:
                detail = f"|z| > {fence:g}"
            extreme_note = f"; extreme {', '.join(extremes)}" if extremes else ""

            issues.append(
                AuditIssue(
                    check="outliers",
                    severity="warning",
                    message=(
                        f"{count} {method_label} outlier(s) detected "
                        f"({ratio:.1%} of {total} values; {detail}{extreme_note})."
                    ),
                    column=str(column),
                    observed=count,
                    threshold=allowed,
                )
            )

    def _check_category_share(
        self,
        data: pd.DataFrame,
        issues: list[AuditIssue],
    ) -> None:
        """Flag categorical columns dominated by or starved of values.

        A column whose most frequent value accounts for more than
        ``max_category_share`` of the non-missing values carries almost no
        information, and one containing categories rarer than
        ``rare_category_share`` usually means the class is too sparse to learn
        from. Both thresholds are off unless configured.
        """

        if self.max_category_share is None and self.rare_category_share is None:
            return
        for position, column in enumerate(data.columns):
            col = data.iloc[:, position]
            if not (
                isinstance(col.dtype, pd.CategoricalDtype)
                or col.dtype == object
                or pd.api.types.is_string_dtype(col)
            ):
                continue
            values = col.dropna().astype(str)
            if len(values) == 0:
                continue
            shares = values.value_counts(normalize=True)
            if self.max_category_share is not None:
                top = str(shares.index[0])
                top_share = float(shares.iloc[0])
                if top_share > self.max_category_share:
                    issues.append(
                        AuditIssue(
                            check="category_share",
                            severity="warning",
                            message=(
                                f"Category '{top}' dominates column with "
                                f"{top_share:.1%} of non-missing values "
                                f"(allowed {self.max_category_share:.1%})."
                            ),
                            column=str(column),
                            observed=round(top_share, 4),
                            threshold=self.max_category_share,
                        )
                    )
            if self.rare_category_share is not None:
                rare = shares[shares < self.rare_category_share]
                if len(rare):
                    examples = ", ".join(repr(str(v)) for v in list(rare.index)[:5])
                    issues.append(
                        AuditIssue(
                            check="category_share",
                            severity="warning",
                            message=(
                                f"{len(rare)} rare category(ies) below the "
                                f"{self.rare_category_share:.1%} share "
                                f"(e.g., {examples})."
                            ),
                            column=str(column),
                            observed=len(rare),
                            threshold=self.rare_category_share,
                        )
                    )

    def _check_schema(
        self,
        data: pd.DataFrame,
        expected_columns: Sequence[str],
        issues: list[AuditIssue],
        *,
        require_column_order: bool = False,
    ) -> None:
        expected = list(expected_columns)
        observed = list(data.columns)
        missing = [column for column in expected if column not in observed]
        extra = [column for column in observed if column not in expected]

        if missing:
            issues.append(
                AuditIssue(
                    check="schema",
                    severity="error",
                    message=f"Missing expected columns: {', '.join(missing)}.",
                )
            )

        if extra:
            issues.append(
                AuditIssue(
                    check="schema",
                    severity="warning",
                    message=f"Unexpected columns present: {', '.join(extra)}.",
                )
            )
        if require_column_order and not missing and not extra and observed != expected:
            issues.append(
                AuditIssue(
                    check="schema",
                    severity="error",
                    message="Column order does not match the expected schema contract.",
                )
            )

    @staticmethod
    def _check_uniqueness(
        data: pd.DataFrame,
        unique_columns: Sequence[str],
        issues: list[AuditIssue],
    ) -> None:
        """Check that specified columns contain only unique values."""
        for col in unique_columns:
            if col not in data.columns:
                issues.append(
                    AuditIssue(
                        check="uniqueness",
                        severity="error",
                        message=f"Unique column '{col}' not found in dataset.",
                        column=col,
                    )
                )
                continue
            # Count the redundant rows: every occurrence after the first. The
            # old `duplicated(keep=False) // 2` undercounted whenever a value
            # repeated more than twice (three copies reported as one).
            duplicates = int(data[col].duplicated().sum())
            if duplicates > 0:
                repeated = int(data[col].duplicated(keep=False).sum()) - duplicates
                issues.append(
                    AuditIssue(
                        check="uniqueness",
                        severity="warning",
                        message=(
                            f"{duplicates} duplicate row(s) across {repeated} repeated "
                            f"value(s) in unique column '{col}'."
                        ),
                        column=col,
                        observed=duplicates,
                    )
                )

    @staticmethod
    def _check_composite_uniqueness(
        data: pd.DataFrame,
        groups: Sequence[Sequence[str]],
        issues: list[AuditIssue],
    ) -> None:
        """Validate uniqueness constraints spanning two or more columns."""

        for raw_group in groups:
            group = [str(column) for column in raw_group]
            if len(group) < 2:
                raise ValueError("unique_together groups must contain at least two columns")
            missing = [column for column in group if column not in data.columns]
            label = ", ".join(group)
            if missing:
                issues.append(
                    AuditIssue(
                        check="composite_uniqueness",
                        severity="error",
                        message=(
                            f"Composite key [{label}] references missing column(s): "
                            f"{', '.join(missing)}."
                        ),
                    )
                )
                continue
            duplicate_rows = int(data.duplicated(subset=group, keep="first").sum())
            if duplicate_rows:
                issues.append(
                    AuditIssue(
                        check="composite_uniqueness",
                        severity="error",
                        message=(
                            f"Composite key [{label}] has {duplicate_rows} duplicate row(s)."
                        ),
                        observed=duplicate_rows,
                        threshold=0,
                    )
                )

    def _check_label_balance(
        self,
        data: pd.DataFrame,
        label_column: str,
        issues: list[AuditIssue],
    ) -> dict[str, int]:
        labels = data[label_column]
        # Going through object first: filling a Categorical with a value that is
        # not one of its categories raises, so a categorical label column used
        # to crash the whole audit here.
        filled = labels.astype(object).where(labels.notna(), "<missing>").astype(str)
        counts = filled.value_counts()
        missing_count = int(labels.isna().sum())
        if missing_count:
            issues.append(
                AuditIssue(
                    check="labels",
                    severity="warning",
                    message=f"{missing_count} missing label value(s) in `{label_column}`.",
                    column=label_column,
                    observed=missing_count,
                )
            )

        # Balance is a property of the labels that exist; the `<missing>` bucket
        # is reported separately above and must not be mistaken for a class.
        real_counts = counts.drop(labels="<missing>", errors="ignore")
        real_total = int(real_counts.sum()) or 1

        if real_counts.empty:
            issues.append(
                AuditIssue(
                    check="labels",
                    severity="warning",
                    message=f"No label values found in `{label_column}`.",
                    column=label_column,
                    observed=0,
                )
            )
        elif real_counts.size < 2:
            issues.append(
                AuditIssue(
                    check="labels",
                    severity="warning",
                    message="Only one label value is present.",
                    column=label_column,
                    observed=int(real_counts.iloc[0]),
                )
            )
        else:
            minority_share = real_counts.min() / real_total
            if minority_share < self.label_min_share:
                issues.append(
                    AuditIssue(
                        check="labels",
                        severity="warning",
                        message=f"Label distribution is imbalanced (minority share {minority_share:.1%}).",
                        column=label_column,
                        observed=minority_share,
                        threshold=self.label_min_share,
                    )
                )

        return {str(label): int(count) for label, count in counts.items()}

    @staticmethod
    def _effective_date_formats(rule: ColumnRule) -> tuple[str, ...]:
        """Return the date formats a rule accepts, newest contract first.

        ``date_formats`` supersedes the single ``date_format`` key when both
        are present, mirroring how ``ValidationRules.from_dict`` resolves them.
        """

        if rule.date_formats is not None:
            return rule.date_formats
        if rule.date_format is not None:
            return (rule.date_format,)
        return ()

    @staticmethod
    def _validate_date_format(fmt: str) -> None:
        """Raise ValueError unless ``fmt`` round-trips a reference datetime.

        A format is usable when strftime can render a reference date and
        strptime can parse the rendering back. Directives neither understands
        (such as ``%Q``) raise, which is what guards the rules contract. The
        round-trip avoids the old sample-value probe, which rejected perfectly
        valid formats like ``%d/%m/%Y`` simply because they do not parse the
        literal probe ``2000-01-01``.
        """

        from datetime import datetime

        rendered = datetime(2000, 1, 1).strftime(fmt)
        datetime.strptime(rendered, fmt)

    def _apply_rules(
        self,
        data: pd.DataFrame,
        issues: list[AuditIssue],
    ) -> None:
        """Evaluate per-column validation rules against the dataset."""
        if self.rules is None:
            return

        for column_name, rule in self.rules.columns.items():
            if column_name not in data.columns:
                issues.append(
                    AuditIssue(
                        check="rule",
                        severity="error",
                        message=f"Rule defined for missing column '{column_name}'.",
                        column=column_name,
                    )
                )
                continue

            col_data = data[column_name]

            # --- dtype check ---
            if rule.dtype is not None:
                inferred = self._infer_dtype(col_data)
                if inferred != rule.dtype:
                    issues.append(
                        AuditIssue(
                            check="rule",
                            severity="error",
                            message=f"Expected dtype '{rule.dtype}', inferred '{inferred}'.",
                            column=column_name,
                        )
                    )

            # --- missingness check (per-column override) ---
            if rule.max_missing_ratio is not None:
                missing_ratio = float(col_data.isna().mean())
                if missing_ratio > rule.max_missing_ratio:
                    issues.append(
                        AuditIssue(
                            check="rule",
                            severity="warning",
                            message=f"Missing ratio {missing_ratio:.1%} exceeds allowed {rule.max_missing_ratio:.1%}.",
                            column=column_name,
                            observed=missing_ratio,
                            threshold=rule.max_missing_ratio,
                        )
                    )

            # --- cardinality bounds ---
            if rule.min_unique is not None or rule.max_unique is not None:
                unique_count = int(col_data.nunique(dropna=True))
                if rule.min_unique is not None and unique_count < rule.min_unique:
                    issues.append(
                        AuditIssue(
                            check="rule",
                            severity="warning",
                            message=(
                                f"Only {unique_count} unique value(s); expected at least "
                                f"{rule.min_unique}."
                            ),
                            column=column_name,
                            observed=unique_count,
                            threshold=rule.min_unique,
                        )
                    )
                if rule.max_unique is not None and unique_count > rule.max_unique:
                    issues.append(
                        AuditIssue(
                            check="rule",
                            severity="warning",
                            message=(
                                f"{unique_count} unique value(s); expected at most "
                                f"{rule.max_unique}."
                            ),
                            column=column_name,
                            observed=unique_count,
                            threshold=rule.max_unique,
                        )
                    )

            # --- text length bounds ---
            if rule.min_length is not None or rule.max_length is not None:
                lengths = col_data.dropna().astype(str).str.len()
                if rule.min_length is not None:
                    violations = int((lengths < rule.min_length).sum())
                    if violations:
                        issues.append(
                            AuditIssue(
                                check="rule",
                                severity="warning",
                                message=(
                                    f"{violations} value(s) shorter than minimum length "
                                    f"{rule.min_length}."
                                ),
                                column=column_name,
                                observed=violations,
                                threshold=rule.min_length,
                            )
                        )
                if rule.max_length is not None:
                    violations = int((lengths > rule.max_length).sum())
                    if violations:
                        issues.append(
                            AuditIssue(
                                check="rule",
                                severity="warning",
                                message=(
                                    f"{violations} value(s) longer than maximum length "
                                    f"{rule.max_length}."
                                ),
                                column=column_name,
                                observed=violations,
                                threshold=rule.max_length,
                            )
                        )

            # --- numeric bounds ---
            if rule.min_value is not None or rule.max_value is not None:
                numeric = pd.to_numeric(col_data.dropna(), errors="coerce")
                if rule.min_value is not None:
                    effective_min = rule.min_value - rule.value_tolerance
                    if rule.min_inclusive:
                        violations = int((numeric < effective_min).sum())
                    else:
                        violations = int((numeric <= effective_min).sum())
                    if violations:
                        modifier = " (exclusive bound)" if not rule.min_inclusive else ""
                        if rule.value_tolerance:
                            modifier += f" beyond {rule.value_tolerance:g} tolerance"
                        issues.append(
                            AuditIssue(
                                check="rule",
                                severity="warning",
                                message=(
                                    f"{violations} value(s) below minimum "
                                    f"{rule.min_value}{modifier}."
                                ),
                                column=column_name,
                                observed=float(violations),
                                threshold=rule.min_value,
                            )
                        )
                if rule.max_value is not None:
                    effective_max = rule.max_value + rule.value_tolerance
                    if rule.max_inclusive:
                        violations = int((numeric > effective_max).sum())
                    else:
                        violations = int((numeric >= effective_max).sum())
                    if violations:
                        modifier = " (exclusive bound)" if not rule.max_inclusive else ""
                        if rule.value_tolerance:
                            modifier += f" beyond {rule.value_tolerance:g} tolerance"
                        issues.append(
                            AuditIssue(
                                check="rule",
                                severity="warning",
                                message=(
                                    f"{violations} value(s) above maximum "
                                    f"{rule.max_value}{modifier}."
                                ),
                                column=column_name,
                                observed=float(violations),
                                threshold=rule.max_value,
                            )
                        )

            # --- outlier allowance (IQR or percentile fences) ---
            if (
                rule.max_outlier_ratio is not None
                or rule.min_value is not None
                or rule.max_value is not None
                or rule.percentile_fences is not None
            ):
                numeric = pd.to_numeric(col_data.dropna(), errors="coerce")
                if len(numeric) >= 4:
                    if rule.percentile_fences is not None:
                        lower_q, upper_q = rule.percentile_fences
                        lower_fence = float(numeric.quantile(lower_q))
                        upper_fence = float(numeric.quantile(upper_q))
                        method_label = "percentile"
                    else:
                        q1 = float(numeric.quantile(0.25))
                        q3 = float(numeric.quantile(0.75))
                        iqr = q3 - q1
                        if iqr <= 0:
                            lower_fence = upper_fence = None
                        else:
                            lower_fence = q1 - 1.5 * iqr
                            upper_fence = q3 + 1.5 * iqr
                        method_label = "IQR"
                    if lower_fence is not None and upper_fence is not None:
                        # Bounds act as a hard fence for outlier counting, so
                        # the tolerance slack applies to them just as it does
                        # to the bound check itself.
                        bound_min = (
                            rule.min_value - rule.value_tolerance
                            if rule.min_value is not None
                            else lower_fence
                        )
                        bound_max = (
                            rule.max_value + rule.value_tolerance
                            if rule.max_value is not None
                            else upper_fence
                        )
                        low_outliers = int((numeric < max(lower_fence, bound_min)).sum())
                        high_outliers = int((numeric > min(upper_fence, bound_max)).sum())
                        total_outliers = low_outliers + high_outliers
                        total = len(numeric)
                        outlier_ratio = total_outliers / max(total, 1)
                        allowed_ratio = (
                            rule.max_outlier_ratio
                            if rule.max_outlier_ratio is not None
                            else 0.01
                        )
                        if total_outliers > 0 and outlier_ratio > allowed_ratio:
                            if rule.max_outlier_ratio is None:
                                message = (
                                    f"{total_outliers} {method_label} outlier(s) detected "
                                    f"({outlier_ratio * 100:.1f}% of values)."
                                )
                            else:
                                message = (
                                    f"{method_label} outlier ratio {outlier_ratio:.1%} exceeds allowed "
                                    f"{allowed_ratio:.1%} ({total_outliers} value(s))."
                                )
                            issues.append(
                                AuditIssue(
                                    check="rule",
                                    severity="info",
                                    message=message,
                                    column=column_name,
                                    observed=total_outliers,
                                    threshold=allowed_ratio,
                                )
                            )

            # --- z-score outlier detection ---
            if rule.max_zscore is not None:
                numeric = pd.to_numeric(col_data.dropna(), errors="coerce")
                if len(numeric) >= 2:
                    mean = float(numeric.mean())
                    std = float(numeric.std(ddof=0))
                    if std > 0:
                        z_scores = (numeric - mean) / std
                        violations = int((z_scores.abs() > rule.max_zscore).sum())
                        if violations:
                            issues.append(
                                AuditIssue(
                                    check="rule",
                                    severity="warning",
                                    message=(
                                        f"{violations} value(s) exceed the z-score "
                                        f"threshold of {rule.max_zscore} "
                                        f"({violations / len(numeric):.1%} of values)."
                                    ),
                                    column=column_name,
                                    observed=float(violations),
                                    threshold=rule.max_zscore,
                                )
                            )

            # --- allowed values ---
            if rule.allowed_values is not None:
                allowed_set = set(str(v) for v in rule.allowed_values)
                actual_values = col_data.dropna().astype(str).unique()
                if rule.ignore_case:
                    folded = {value.casefold() for value in allowed_set}
                    unexpected = [
                        str(value)
                        for value in actual_values
                        if str(value).casefold() not in folded
                    ]
                else:
                    unexpected = [
                        str(value) for value in actual_values if str(value) not in allowed_set
                    ]
                if unexpected:
                    issues.append(
                        AuditIssue(
                            check="rule",
                            severity="warning",
                            message=f"Unexpected values found: {', '.join(sorted(unexpected)[:10])}.",
                            column=column_name,
                            observed=len(unexpected),
                        )
                    )

            # --- text pattern contract ---
            if rule.pattern is not None:
                try:
                    matcher = re.compile(rule.pattern)
                except re.error as exc:
                    raise ValueError(
                        f"Invalid pattern for column '{column_name}': {exc}"
                    ) from exc
                values = col_data.dropna().astype(str)
                violations = int((~values.map(lambda value: bool(matcher.fullmatch(value)))).sum())
                if violations:
                    issues.append(
                        AuditIssue(
                            check="rule",
                            severity="warning",
                            message=(
                                f"{violations} value(s) do not match pattern "
                                f"'{rule.pattern}'."
                            ),
                            column=column_name,
                            observed=violations,
                        )
                    )

            # --- datetime format contract ---
            formats = self._effective_date_formats(rule)
            if formats:
                from datetime import datetime

                for fmt in formats:
                    try:
                        self._validate_date_format(fmt)
                    except ValueError as exc:
                        raise ValueError(
                            f"Invalid date_format for column '{column_name}': {exc}"
                        ) from exc
                values = col_data.dropna().astype(str)
                violations = 0
                for value in values:
                    matched = False
                    for fmt in formats:
                        try:
                            datetime.strptime(value, fmt)
                        except (ValueError, TypeError):
                            continue
                        matched = True
                        break
                    if not matched:
                        violations += 1
                if violations:
                    if len(formats) == 1:
                        message = (
                            f"{violations} value(s) do not parse with date "
                            f"format '{formats[0]}'."
                        )
                    else:
                        message = (
                            f"{violations} value(s) do not parse with any of the "
                            f"configured date formats ({', '.join(formats)})."
                        )
                    issues.append(
                        AuditIssue(
                            check="rule",
                            severity="warning",
                            message=message,
                            column=column_name,
                            observed=violations,
                        )
                    )

            # --- date-range bounds ---
            if (
                rule.min_date is not None
                or rule.max_date is not None
                or rule.no_future_dates
            ):
                from datetime import datetime

                lower_bound = None
                if rule.min_date is not None:
                    try:
                        lower_bound = pd.Timestamp(rule.min_date)
                    except (ValueError, TypeError) as exc:
                        raise ValueError(
                            f"Invalid min_date for column '{column_name}': {exc}"
                        ) from exc
                upper_bound = None
                if rule.max_date is not None:
                    try:
                        upper_bound = pd.Timestamp(rule.max_date)
                    except (ValueError, TypeError) as exc:
                        raise ValueError(
                            f"Invalid max_date for column '{column_name}': {exc}"
                        ) from exc
                if (
                    lower_bound is not None
                    and upper_bound is not None
                    and lower_bound > upper_bound
                ):
                    raise ValueError(
                        f"min_date cannot exceed max_date for column '{column_name}'"
                    )

                raw = col_data.dropna()
                if raw.empty:
                    continue
                formats = self._effective_date_formats(rule)
                if formats:
                    parsed_values: list[pd.Timestamp | None] = []
                    for value in raw.astype(str):
                        parsed_value = None
                        for fmt in formats:
                            try:
                                parsed_value = pd.Timestamp(
                                    datetime.strptime(value, fmt)
                                )
                            except (ValueError, TypeError):
                                continue
                            break
                        parsed_values.append(parsed_value)
                    parsed = pd.Series(parsed_values, index=raw.index)
                else:
                    parsed = pd.to_datetime(raw, errors="coerce")
                if not parsed.notna().any():
                    continue
                if lower_bound is not None:
                    violations = int((parsed < lower_bound).sum())
                    if violations:
                        issues.append(
                            AuditIssue(
                                check="rule",
                                severity="warning",
                                message=(
                                    f"{violations} value(s) before minimum date "
                                    f"'{rule.min_date}'."
                                ),
                                column=column_name,
                                observed=violations,
                            )
                        )
                if upper_bound is not None:
                    violations = int((parsed > upper_bound).sum())
                    if violations:
                        issues.append(
                            AuditIssue(
                                check="rule",
                                severity="warning",
                                message=(
                                    f"{violations} value(s) after maximum date "
                                    f"'{rule.max_date}'."
                                ),
                                column=column_name,
                                observed=violations,
                            )
                        )
                if rule.no_future_dates:
                    now = pd.Timestamp.now()
                    violations = int((parsed > now).sum())
                    if violations:
                        issues.append(
                            AuditIssue(
                                check="rule",
                                severity="warning",
                                message=(
                                    f"{violations} value(s) lie in the future "
                                    f"(after {now.date()})."
                                ),
                                column=column_name,
                                observed=violations,
                            )
                        )

            # --- monotonicity contract ---
            if rule.monotonic is not None:
                ordered = col_data.dropna()
                is_ordered = pd.api.types.is_numeric_dtype(col_data) or pd.api.types.is_datetime64_any_dtype(
                    col_data
                )
                if is_ordered and len(ordered) >= 2:
                    if rule.monotonic == "increasing":
                        failed = not ordered.is_monotonic_increasing
                    elif rule.monotonic == "decreasing":
                        failed = not ordered.is_monotonic_decreasing
                    elif rule.monotonic == "strictly_increasing":
                        failed = not (ordered.is_monotonic_increasing and ordered.is_unique)
                    else:
                        failed = not (ordered.is_monotonic_decreasing and ordered.is_unique)
                    if failed:
                        issues.append(
                            AuditIssue(
                                check="rule",
                                severity="warning",
                                message=(
                                    f"Column '{column_name}' is not "
                                    f"{rule.monotonic.replace('_', ' ')} as required."
                                ),
                                column=column_name,
                            )
                        )

    def _check_cross_rules(
        self,
        data: pd.DataFrame,
        issues: list[AuditIssue],
    ) -> None:
        """Evaluate relational constraints between column pairs."""
        if self.rules is None or not self.rules.cross:
            return

        op_names = {
            "le": ("less than or equal to", lambda a, b: a <= b),
            "lt": ("less than", lambda a, b: a < b),
            "ge": ("greater than or equal to", lambda a, b: a >= b),
            "gt": ("greater than", lambda a, b: a > b),
            "eq": ("equal to", lambda a, b: a == b),
            "ne": ("not equal to", lambda a, b: a != b),
        }

        for rule in self.rules.cross:
            if rule.left not in data.columns:
                issues.append(
                    AuditIssue(
                        check="cross-rule",
                        severity="error",
                        message=(
                            f"Cross-column rule references missing column "
                            f"'{rule.left}'."
                        ),
                        column=rule.left,
                    )
                )
                continue
            if rule.right not in data.columns:
                issues.append(
                    AuditIssue(
                        check="cross-rule",
                        severity="error",
                        message=(
                            f"Cross-column rule references missing column "
                            f"'{rule.right}'."
                        ),
                        column=rule.right,
                    )
                )
                continue

            left = pd.to_numeric(data[rule.left], errors="coerce")
            right = pd.to_numeric(data[rule.right], errors="coerce")
            if rule.missing_ok:
                present = left.notna() & right.notna()
                violations = int((~op_names[rule.op][1](left, right) & present).sum())
            else:
                violations = int((~op_names[rule.op][1](left, right)).sum())
            if violations:
                issues.append(
                    AuditIssue(
                        check="cross-rule",
                        severity="warning",
                        message=(
                            f"{violations} row(s) violate '{rule.left} {rule.op} "
                            f"{rule.right}'."
                        ),
                        column=f"{rule.left},{rule.right}",
                        observed=violations,
                    )
                )

    @staticmethod
    def _infer_dtype(series: pd.Series) -> str:
        """Infer a human-readable type for a series."""
        """Infer a human-readable type for a series."""
        if pd.api.types.is_numeric_dtype(series):
            return "numeric"
        if (
            isinstance(series.dtype, pd.CategoricalDtype)
            or series.dtype == object
            or pd.api.types.is_string_dtype(series)
        ):
            # Check if mostly numeric
            numeric_count = pd.to_numeric(series.dropna(), errors="coerce").notna().sum()
            total_non_null = series.dropna().shape[0]
            if total_non_null > 0 and numeric_count / total_non_null > 0.8:
                return "numeric"
            return "categorical"
        return "string"

    def _check_drift(
        self,
        data: pd.DataFrame,
        reference: pd.DataFrame,
        issues: list[AuditIssue],
        *,
        label_column: str | None = None,
    ) -> dict[str, float]:
        drift_scores: dict[str, float] = {}
        shared_columns = [column for column in data.columns if column in reference.columns]

        for column in shared_columns:
            if label_column is not None and column == label_column:
                continue

            current = data[column]
            baseline = reference[column]

            psi_score = self.population_stability_index(
                baseline, current, bins=self.psi_bins
            )
            drift_scores[f"{column}__psi"] = psi_score

            if DatasetAuditor._ks_numeric(current) and DatasetAuditor._ks_numeric(baseline):
                score = self._numeric_drift(current, baseline)
                ks_stat, ks_pvalue = self.kolmogorov_smirnov_test(baseline, current)
                drift_scores[f"{column}__ks_stat"] = ks_stat
                drift_scores[f"{column}__ks_pvalue"] = ks_pvalue
                if (
                    ks_pvalue < self.ks_alpha
                    and ks_stat >= self.ks_threshold
                ):
                    issues.append(
                        AuditIssue(
                            check="ks_drift",
                            severity="warning",
                            message=(
                                f"KS test for '{column}' is significant "
                                f"(D={ks_stat:.3f}, p={ks_pvalue:.3g} < "
                                f"ks_alpha={self.ks_alpha}"
                                + (
                                    f", D >= ks_threshold={self.ks_threshold}"
                                    if self.ks_threshold > 0.0
                                    else ""
                                )
                                + ")."
                            ),
                            column=column,
                            observed=ks_pvalue,
                            threshold=self.ks_alpha,
                        )
                    )
            else:
                score = self._categorical_drift(current.astype(str), baseline.astype(str))
                self._categorical_level_drift(current, baseline, issues, column)

            drift_scores[column] = score
            rule = self.rules.columns.get(column) if self.rules is not None else None
            threshold = (
                rule.max_drift
                if rule is not None and rule.max_drift is not None
                else self.drift_threshold
            )
            psi_threshold = (
                rule.max_drift
                if rule is not None and rule.max_drift is not None
                else self.psi_threshold
                if self.psi_threshold is not None
                else self.drift_threshold
            )
            if score >= threshold:
                issues.append(
                    AuditIssue(
                        check="drift",
                        severity="warning",
                        message=f"Drift score {score:.3f} exceeds the {threshold:.3f} threshold.",
                        column=column,
                        observed=score,
                        threshold=threshold,
                    )
                )
            if psi_score >= psi_threshold:
                issues.append(
                    AuditIssue(
                        check="psi",
                        severity="warning",
                        message=f"PSI {psi_score:.3f} exceeds the {psi_threshold:.3f} threshold.",
                        column=column,
                        observed=psi_score,
                        threshold=psi_threshold,
                    )
                )

        return drift_scores

    @staticmethod
    def _numeric_drift(current: pd.Series, baseline: pd.Series) -> float:
        current_mean = float(current.mean())
        baseline_mean = float(baseline.mean())
        baseline_std = float(baseline.std(ddof=0)) or 1.0
        return abs(current_mean - baseline_mean) / max(abs(baseline_mean), baseline_std, 1e-9)

    @staticmethod
    def _correlation_drift(
        data: pd.DataFrame,
        reference: pd.DataFrame,
        issues: list[AuditIssue],
        *,
        drift_threshold: float = 0.20,
    ) -> dict[str, float]:
        """Compare pairwise Pearson correlations between shared numeric columns."""
        drift_scores: dict[str, float] = {}
        numeric_cols = [
            col for col in data.columns
            if col in reference.columns
            and pd.api.types.is_numeric_dtype(data[col])
            and pd.api.types.is_numeric_dtype(reference[col])
        ]
        if len(numeric_cols) < 2:
            return drift_scores

        data_corr = data[numeric_cols].corr()
        ref_corr = reference[numeric_cols].corr()

        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                col_i = numeric_cols[i]
                col_j = numeric_cols[j]
                pair_name = f"{col_i}~{col_j}"
                data_val = float(data_corr.loc[col_i, col_j]) if col_i in data_corr.index and col_j in data_corr.columns else 0.0
                ref_val = float(ref_corr.loc[col_i, col_j]) if col_i in ref_corr.index and col_j in ref_corr.columns else 0.0
                drift = abs(data_val - ref_val)
                drift_scores[pair_name] = drift
                if drift >= drift_threshold:
                    issues.append(
                        AuditIssue(
                            check="correlation_drift",
                            severity="warning",
                            message=(
                                f"Correlation between '{col_i}' and '{col_j}' "
                                f"shifted from {ref_val:.3f} to {data_val:.3f} "
                                f"(drift={drift:.3f})."
                            ),
                            observed=drift,
                            threshold=drift_threshold,
                        )
                    )
        return drift_scores

    @staticmethod
    def _profile_columns(data: pd.DataFrame) -> dict[str, dict[str, object]]:
        """Build statistical profiles for all columns in the dataset."""
        profiles: dict[str, dict[str, object]] = {}

        # Positional access: with a duplicated column name `data[name]` hands
        # back a frame instead of a series, and every statistic below would
        # blow up on it.
        for position, column in enumerate(data.columns):
            col = data.iloc[:, position]
            non_null = col.dropna()
            profile: dict[str, object] = {
                "count": int(len(col)),
                "missing": int(col.isna().sum()),
                "unique": int(non_null.nunique()) if len(non_null) > 0 else 0,
            }

            if pd.api.types.is_numeric_dtype(col):
                profile["dtype"] = "numeric"
                if len(non_null) > 0:
                    vals = non_null.astype(float)
                    q1 = float(vals.quantile(0.25))
                    q3 = float(vals.quantile(0.75))
                    iqr = q3 - q1
                    lower = q1 - 1.5 * iqr
                    upper = q3 + 1.5 * iqr
                    outliers = int(((vals < lower) | (vals > upper)).sum())
                    profile["min"] = float(vals.min())
                    profile["max"] = float(vals.max())
                    profile["mean"] = float(vals.mean())
                    profile["median"] = float(vals.median())
                    profile["std"] = float(vals.std(ddof=0))
                    profile["q25"] = q1
                    profile["q50"] = float(vals.quantile(0.50))
                    profile["q75"] = q3
                    profile["skewness"] = float(vals.skew())
                    profile["kurtosis"] = float(vals.kurtosis())
                    profile["outliers_iqr"] = outliers
                    profile["outlier_ratio"] = round(outliers / max(len(vals), 1), 4)
            elif pd.api.types.is_datetime64_any_dtype(col):
                profile["dtype"] = "datetime"
                if len(non_null) > 0:
                    profile["min"] = non_null.min().isoformat()
                    profile["max"] = non_null.max().isoformat()
                    profile["mean"] = non_null.mean().isoformat()
                    spread = non_null.std(ddof=0)
                    profile["std_seconds"] = (
                        float(spread.total_seconds()) if spread is not pd.NaT else 0.0
                    )
                    span = non_null.max() - non_null.min()
                    profile["range_seconds"] = float(span.total_seconds())
            elif isinstance(col.dtype, pd.CategoricalDtype) or col.dtype == object or pd.api.types.is_string_dtype(col):
                profile["dtype"] = "categorical"
                if len(non_null) > 0:
                    value_counts = non_null.astype(str).value_counts()
                    profile["top"] = value_counts.index[0]
                    profile["freq"] = int(value_counts.iloc[0])
                    profile["top_5"] = {
                        str(k): int(v) for k, v in value_counts.head(5).items()
                    }
                    counts = value_counts.to_numpy(dtype=float)
                    total = counts.sum()
                    probs = counts[total > 0] / total
                    probs = probs[probs > 0]
                    entropy = float(-np.sum(probs * np.log2(probs))) if probs.size else 0.0
                    n_unique = int(value_counts.shape[0])
                    norm = float(entropy / np.log2(n_unique)) if n_unique > 1 else 0.0
                    profile["entropy"] = entropy
                    profile["normalized_entropy"] = norm
            else:
                profile["dtype"] = "other"

            profiles[column] = profile

        return profiles

    @staticmethod
    def _categorical_drift(current: pd.Series, baseline: pd.Series) -> float:
        current_dist = current.value_counts(normalize=True, dropna=False)
        baseline_dist = baseline.value_counts(normalize=True, dropna=False)
        categories = set(current_dist.index).union(baseline_dist.index)
        divergence = 0.0
        for category in categories:
            divergence += abs(float(current_dist.get(category, 0.0)) - float(baseline_dist.get(category, 0.0)))
        return divergence / 2.0

    @staticmethod
    def _categorical_level_drift(
        current: pd.Series,
        baseline: pd.Series,
        issues: list[AuditIssue],
        column: str,
    ) -> None:
        """Flag categorical levels that exist in one sample but not the other.

        The total-variation drift score above collapses every level into a
        single number, so a brand-new (or dropped) category only nudges it
        depending on frequency. Level-set drift instead enumerates the exact
        labels that appeared or disappeared, which is the actionable signal for
        a categorical feature whose value domain has shifted. Numeric columns
        are skipped here because they take the PSI/KS path; stringifying a
        numeric column would manufacture spurious levels.
        """

        def _levels(series: pd.Series) -> set[str]:
            return {str(value) for value in series.dropna().unique()}

        if pd.api.types.is_numeric_dtype(current) or pd.api.types.is_numeric_dtype(baseline):
            return

        current_levels = _levels(current)
        baseline_levels = _levels(baseline)
        new_levels = sorted(current_levels - baseline_levels)
        removed_levels = sorted(baseline_levels - current_levels)
        if not new_levels and not removed_levels:
            return
        parts: list[str] = []
        if new_levels:
            parts.append(
                f"{len(new_levels)} new ({', '.join(new_levels[:5])}"
                + (" ..." if len(new_levels) > 5 else "")
                + ")"
            )
        if removed_levels:
            parts.append(
                f"{len(removed_levels)} removed ({', '.join(removed_levels[:5])}"
                + (" ..." if len(removed_levels) > 5 else "")
                + ")"
            )
        issues.append(
            AuditIssue(
                check="category_level_drift",
                severity="warning",
                message=(
                    f"Category level drift for '{column}': " + ", ".join(parts) + "."
                ),
                column=column,
                observed=len(new_levels) + len(removed_levels),
            )
        )

    @staticmethod
    def population_stability_index(
        baseline: pd.Series,
        current: pd.Series,
        bins: int = DEFAULT_PSI_BINS,
    ) -> float:
        """Population Stability Index (PSI) between two samples.

        Numeric samples are split into ``bins`` equal-frequency buckets using
        the *baseline* quantiles; the *current* sample is measured against
        those same buckets. Values outside the baseline range are folded into
        the nearest edge bucket, matching the standard PSI convention.
        Categorical (and other non-numeric) samples compare category
        proportions over the union of observed levels.

        PSI sums ``(p_current - p_base) * ln(p_current / p_base)`` over the
        buckets or categories.

        Conventional interpretation: PSI < 0.1 signals no material shift,
        0.1-0.25 a moderate one, and above 0.25 a large one. A value of 0.0
        means the two samples are distributionally identical within the
        chosen binning.
        """
        if DatasetAuditor._psi_use_numeric(baseline, current):
            return DatasetAuditor._numeric_psi(baseline, current, bins=bins)
        return DatasetAuditor._categorical_psi(baseline, current)

    @staticmethod
    def _psi_use_numeric(baseline: pd.Series, current: pd.Series) -> bool:
        """Return True when both samples should take the quantile-binned path."""

        return (
            DatasetAuditor._psi_numeric_share(baseline) > 0.8
            and DatasetAuditor._psi_numeric_share(current) > 0.8
        )

    @staticmethod
    def _psi_numeric_share(series: pd.Series) -> float:
        """Fraction of non-missing values that coerce to a number.

        Datetime/timedelta columns are treated as categorical even though
        ``pd.to_numeric`` can turn them into epoch integers. A numeric dtype
        (including bool) always takes the numeric path so a short or empty
        numeric sample returns 0.0 instead of falling through to categories.
        """

        if pd.api.types.is_datetime64_any_dtype(series) or pd.api.types.is_timedelta64_dtype(
            series
        ):
            return 0.0
        if pd.api.types.is_numeric_dtype(series):
            return 1.0
        dropped = series.dropna()
        if dropped.empty:
            return 0.0
        numeric = pd.to_numeric(dropped, errors="coerce")
        return float(numeric.notna().sum() / len(dropped))

    @staticmethod
    def _numeric_psi(baseline: pd.Series, current: pd.Series, bins: int) -> float:
        baseline_vals = pd.to_numeric(baseline, errors="coerce").dropna().to_numpy(
            dtype=float
        )
        current_vals = pd.to_numeric(current, errors="coerce").dropna().to_numpy(
            dtype=float
        )
        if baseline_vals.size < 2 or current_vals.size < 1:
            return 0.0
        n_bins = max(2, min(int(bins), baseline_vals.size))
        edges = np.quantile(baseline_vals, [i / n_bins for i in range(n_bins + 1)])
        edges = np.unique(edges)
        if edges.size < 2:
            return 0.0
        current_vals = np.clip(current_vals, edges[0], edges[-1])
        base_counts, _ = np.histogram(baseline_vals, bins=edges)
        current_counts, _ = np.histogram(current_vals, bins=edges)
        return DatasetAuditor._psi_from_counts(base_counts, current_counts)

    @staticmethod
    def _categorical_psi(baseline: pd.Series, current: pd.Series) -> float:
        base = baseline.dropna().astype(str)
        cur = current.dropna().astype(str)
        if base.size < 1 or cur.size < 1:
            return 0.0
        base_counts = base.value_counts()
        cur_counts = cur.value_counts()
        categories = sorted(set(base_counts.index).union(cur_counts.index))
        base_arr = np.array([float(base_counts.get(c, 0)) for c in categories])
        cur_arr = np.array([float(cur_counts.get(c, 0)) for c in categories])
        return DatasetAuditor._psi_from_counts(base_arr, cur_arr)

    @staticmethod
    def _psi_from_counts(base_counts: np.ndarray, current_counts: np.ndarray) -> float:
        base_total = float(np.sum(base_counts))
        current_total = float(np.sum(current_counts))
        if base_total <= 0.0 or current_total <= 0.0:
            return 0.0
        base_pct = np.clip(base_counts / base_total, PSI_PROPORTION_FLOOR, None)
        current_pct = np.clip(current_counts / current_total, PSI_PROPORTION_FLOOR, None)
        psi = float(np.sum((current_pct - base_pct) * np.log(current_pct / base_pct)))
        return max(psi, 0.0)

    @staticmethod
    def _ks_numeric(series: pd.Series) -> bool:
        """Return True when a column is eligible for the two-sample KS test.

        Boolean columns are numeric in pandas but are two-point category
        distributions, so they take the categorical drift path instead.
        """

        return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
            series
        )

    @staticmethod
    def kolmogorov_smirnov_test(
        baseline: pd.Series, current: pd.Series
    ) -> tuple[float, float]:
        """Two-sample Kolmogorov-Smirnov statistic and asymptotic p-value.

        Returns ``(D, p)`` where ``D`` is the maximum absolute difference
        between the empirical CDFs of the two samples and ``p`` is a
        two-sided p-value from the asymptotic Kolmogorov distribution. The
        test is distribution-shape aware, so unlike the mean-ratio and PSI
        signals it also flags location-preserving shape drift such as a
        bimodally-shifted or spread-out distribution. No scipy dependency:
        the p-value uses the standard Stephens continuity-corrected argument
        into the Kolmogorov survival series. Samples with fewer than two
        finite observed values return ``(0.0, 1.0)``.
        """

        base_vals = pd.to_numeric(baseline, errors="coerce").to_numpy(dtype=float)
        current_vals = pd.to_numeric(current, errors="coerce").to_numpy(dtype=float)
        base_vals = base_vals[np.isfinite(base_vals)]
        current_vals = current_vals[np.isfinite(current_vals)]
        n = base_vals.size
        m = current_vals.size
        if n < 2 or m < 2:
            return 0.0, 1.0
        x = np.sort(base_vals)
        y = np.sort(current_vals)
        combined = np.concatenate([x, y])
        cdf_base = np.searchsorted(x, combined, side="right") / n
        cdf_current = np.searchsorted(y, combined, side="right") / m
        d = float(np.max(np.abs(cdf_base - cdf_current)))
        p = float(DatasetAuditor._ks_asymptotic_pvalue(d, n, m))
        return d, p

    @staticmethod
    def _ks_asymptotic_pvalue(d: float, n: int, m: int) -> float:
        """Asymptotic two-sided p-value for the Kolmogorov-Smirnov statistic."""

        en = np.sqrt(n * m / (n + m))
        z = (en + 0.12 + 0.11 / en) * d
        if z <= 0.0:
            return 1.0
        series = 0.0
        k = 1
        while k <= 100:
            term = ((-1) ** (k - 1)) * np.exp(-2.0 * k * k * z * z)
            series += term
            if abs(term) < 1e-12:
                break
            k += 1
        return float(min(max(2.0 * series, 0.0), 1.0))

    def _check_vif(
        self,
        data: pd.DataFrame,
        issues: list[AuditIssue],
        *,
        label_column: str | None = None,
    ) -> dict[str, float | None]:
        """Flag numeric columns whose variance inflation factor is too high.

        Opt-in because a collinear feature set is a modeling problem, not
        always a data defect: trees ignore it, linear models do not. Boolean
        columns are skipped, and ``label_column`` is left out of the design
        matrix so a feature that tracks the target is not called
        multicollinearity. Scores are estimated from the correlation matrix
        of the complete numeric rows; a singular matrix (perfect
        collinearity) is reported as an infinite VIF.
        """

        pieces: list[pd.Series] = []
        seen: set[str] = set()
        label_name = None if label_column is None else str(label_column)
        for position, column in enumerate(data.columns):
            name = str(column)
            if name == label_name or name in seen:
                continue
            col = data.iloc[:, position]
            if not pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
                continue
            seen.add(name)
            numeric = pd.to_numeric(col, errors="coerce")
            numeric.index = data.index
            pieces.append(numeric.rename(name))
        if len(pieces) < 2:
            return {}

        frame = pd.concat(pieces, axis=1)
        scores, partners = DatasetAuditor._variance_inflation_factors(frame)
        if not scores:
            return {}

        reported: dict[str, float | None] = {}
        threshold = self.vif_threshold
        for name, vif in scores.items():
            if math.isfinite(vif):
                stored: float | None = round(float(vif), 6)
            else:
                stored = None
            reported[name] = stored
            if stored is not None and stored < threshold:
                continue
            partner_name, partner_r = partners.get(name, (None, None))
            if partner_name is None:
                alignment = ""
            else:
                alignment = (
                    f"; most aligned with '{partner_name}' "
                    f"(|r|={partner_r:.3f})"
                )
            if stored is None:
                message = (
                    f"VIF is infinite (perfect collinearity{alignment}), "
                    f"above the {threshold:g} threshold."
                )
                observed: float | None = None
            else:
                message = (
                    f"VIF {stored:.3f} exceeds the {threshold:g} threshold"
                    f"{alignment}."
                )
                observed = round(stored, 4)
            issues.append(
                AuditIssue(
                    check="vif",
                    severity="warning",
                    message=message,
                    column=name,
                    observed=observed,
                    threshold=threshold,
                )
            )
        return reported

    def _check_label_leakage(
        self,
        data: pd.DataFrame,
        issues: list[AuditIssue],
        *,
        label_column: str | None = None,
    ) -> dict[str, dict[str, float | None]]:
        """Flag features that are highly associated with the label.

        Opt-in because a strong feature is not always a defect: the same
        signal is the point of the model until it is a copy of the target.
        Two scores are reported, both on ``[0, 1]``:

        * ``correlation`` — absolute Pearson r, including the point-biserial
          case of a numeric feature and a boolean or 0/1 label. Unset when
          either side is not numeric.
        * ``mutual_information`` — the uncertainty coefficient
          ``I(feature; label) / H(label)``, the share of label entropy the
          feature explains. Numeric columns are split into quantile bins
          first. Unset for constants and for categorical columns that are
          distinct on nearly every row (a unique key determines any label).

        A warning is raised when either score is at or above
        ``label_leakage_threshold``. Rows with a missing or non-finite value
        in the pair are dropped. The label column itself is not scored.
        """

        if label_column is None:
            return {}
        label_name = str(label_column)
        label_pos: int | None = None
        for position, column in enumerate(data.columns):
            if str(column) == label_name:
                label_pos = position
                break
        if label_pos is None:
            return {}

        label_raw = data.iloc[:, label_pos]
        label_kind = DatasetAuditor._leakage_kind(label_raw)
        if label_kind is None:
            return {}

        reported: dict[str, dict[str, float | None]] = {}
        seen: set[str] = set()
        threshold = self.label_leakage_threshold
        for position, column in enumerate(data.columns):
            name = str(column)
            if position == label_pos or name == label_name or name in seen:
                continue
            feature_raw = data.iloc[:, position]
            feature_kind = DatasetAuditor._leakage_kind(feature_raw)
            if feature_kind is None:
                continue
            seen.add(name)
            scored = DatasetAuditor._label_association(
                feature_raw,
                label_raw,
                feature_numeric=feature_kind == "numeric",
                label_numeric=label_kind == "numeric",
            )
            if scored is None:
                continue
            correlation, mutual_information = scored
            stored_correlation = (
                None if correlation is None else round(float(correlation), 6)
            )
            stored_mi = (
                None
                if mutual_information is None
                else round(float(mutual_information), 6)
            )
            if stored_correlation is None and stored_mi is None:
                continue
            reported[name] = {
                "correlation": stored_correlation,
                "mutual_information": stored_mi,
            }
            triggering = [
                value
                for value in (stored_correlation, stored_mi)
                if value is not None and value >= threshold
            ]
            if not triggering:
                continue
            details: list[str] = []
            if stored_correlation is not None:
                details.append(f"|r|={stored_correlation:.3f}")
            if stored_mi is not None:
                details.append(f"mutual information={stored_mi:.3f}")
            issues.append(
                AuditIssue(
                    check="label_leakage",
                    severity="warning",
                    message=(
                        f"Feature '{name}' is highly associated with label "
                        f"'{label_name}' ({', '.join(details)}), at or above "
                        f"the {threshold:g} threshold."
                    ),
                    column=name,
                    observed=round(max(triggering), 4),
                    threshold=threshold,
                )
            )
        return reported


    def _check_target_encoding_leakage(
        self,
        data: pd.DataFrame,
        issues: list[AuditIssue],
        *,
        label_column: str | None = None,
    ) -> dict[str, dict[str, float | None]]:
        """Flag numeric features that match in-sample categorical target means.

        Classic target encoding replaces a category with the mean of the label
        over rows that share that category. When those means are fit on the
        full frame (including each row's own label), the encoded column leaks
        the target into the features. This opt-in check looks for numeric
        columns whose values closely track the *in-sample* category means of
        the label for some categorical column.

        For every categorical column ``C`` and numeric feature ``F`` the check
        builds the map ``mean(label | C)`` on all non-missing rows, projects
        it back onto each row, and scores Pearson correlation and MAE against
        ``F``. A warning is raised when the absolute correlation is at or
        above ``target_encoding_leakage_threshold``. Categories with fewer
        than two rows are skipped when forming means. The label column and
        constant numeric columns are ignored.
        """

        if label_column is None:
            return {}
        label_name = str(label_column)
        if label_name not in {str(c) for c in data.columns}:
            return {}

        label_raw = data[label_name]
        if not (
            pd.api.types.is_numeric_dtype(label_raw)
            or pd.api.types.is_bool_dtype(label_raw)
        ):
            # Binary / numeric labels only; multiclass strings need a prior
            # encoding step that this check does not invent.
            return {}

        label = pd.to_numeric(label_raw, errors="coerce")
        threshold = self.target_encoding_leakage_threshold
        categoricals: list[str] = []
        numerics: list[str] = []
        for column in data.columns:
            name = str(column)
            if name == label_name:
                continue
            series = data[column]
            if pd.api.types.is_datetime64_any_dtype(series) or pd.api.types.is_timedelta64_dtype(series):
                continue
            if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
                numerics.append(name)
            else:
                # object / string / categorical
                nunique = int(series.nunique(dropna=True))
                if 2 <= nunique < max(3, int(0.5 * len(series))):
                    categoricals.append(name)

        reported: dict[str, dict[str, float | None]] = {}
        for cat_name in categoricals:
            cats = data[cat_name]
            frame = pd.DataFrame({"c": cats, "y": label}).dropna()
            if len(frame) < 4:
                continue
            counts = frame.groupby("c", sort=False)["y"].size()
            means = frame.groupby("c", sort=False)["y"].mean()
            usable = counts[counts >= 2].index
            if len(usable) < 2:
                continue
            means = means.loc[usable]
            mapped = cats.map(means)
            for feat_name in numerics:
                feature = pd.to_numeric(data[feat_name], errors="coerce")
                paired = pd.DataFrame({"f": feature, "m": mapped}).dropna()
                if len(paired) < 4:
                    continue
                if float(paired["f"].std(ddof=0)) == 0.0:
                    continue
                if float(paired["m"].std(ddof=0)) == 0.0:
                    continue
                corr = float(paired["f"].corr(paired["m"]))
                if corr != corr:  # NaN
                    continue
                mae = float((paired["f"] - paired["m"]).abs().mean())
                key = f"{feat_name}|{cat_name}"
                stored = {
                    "match_correlation": round(abs(corr), 6),
                    "match_mae": round(mae, 6),
                }
                reported[key] = stored
                if abs(corr) < threshold:
                    continue
                issues.append(
                    AuditIssue(
                        check="target_encoding_leakage",
                        severity="warning",
                        message=(
                            f"Numeric feature '{feat_name}' matches in-sample "
                            f"target means of categorical '{cat_name}' "
                            f"(|r|={abs(corr):.3f}, MAE={mae:.4g}) at or above "
                            f"the {threshold:g} threshold — possible target-"
                            f"encoding leakage against label '{label_name}'."
                        ),
                        column=feat_name,
                        observed=round(abs(corr), 4),
                        threshold=threshold,
                    )
                )
        return reported

    @staticmethod
    def _leakage_kind(series: pd.Series) -> str | None:
        """Classify a column for the label-leakage check.

        ``numeric`` covers booleans, which are scored as 0/1. Datetimes and
        other types that are neither numeric nor categorical are skipped.
        """

        if (
            pd.api.types.is_datetime64_any_dtype(series)
            or pd.api.types.is_timedelta64_dtype(series)
            or pd.api.types.is_complex_dtype(series)
        ):
            return None
        if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
            return "numeric"
        if (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or isinstance(series.dtype, pd.CategoricalDtype)
        ):
            return "categorical"
        return None

    @staticmethod
    def _label_association(
        feature: pd.Series,
        label: pd.Series,
        *,
        feature_numeric: bool,
        label_numeric: bool,
    ) -> tuple[float | None, float | None] | None:
        """Absolute correlation and normalized mutual information for one pair.

        Returns ``None`` when fewer than three complete rows remain. Each
        score is ``None`` when it is undefined for that pair.
        """

        feature = feature.reset_index(drop=True)
        label = label.reset_index(drop=True)
        feature_values = DatasetAuditor._leakage_numeric_values(feature) if feature_numeric else None
        label_values = DatasetAuditor._leakage_numeric_values(label) if label_numeric else None
        mask = feature.notna().to_numpy() & label.notna().to_numpy()
        if feature_values is not None:
            mask &= np.isfinite(feature_values)
        if label_values is not None:
            mask &= np.isfinite(label_values)
        if int(mask.sum()) < 3:
            return None

        feature = feature[mask]
        label = label[mask]
        correlation: float | None = None
        if feature_values is not None and label_values is not None:
            correlation = DatasetAuditor._abs_pearson(
                feature_values[mask], label_values[mask]
            )
        mutual_information = DatasetAuditor._uncertainty_coefficient(
            DatasetAuditor._label_leakage_codes(feature, numeric=feature_numeric),
            DatasetAuditor._label_leakage_codes(label, numeric=label_numeric),
        )
        return correlation, mutual_information

    @staticmethod
    def _leakage_numeric_values(series: pd.Series) -> np.ndarray:
        """Float view of a numeric column, with booleans coded as 0/1."""

        if pd.api.types.is_bool_dtype(series):
            return series.astype(float).to_numpy(dtype=float)
        return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)

    @staticmethod
    def _label_leakage_codes(values: pd.Series, *, numeric: bool) -> np.ndarray:
        """Integer codes for mutual information.

        Categorical and boolean columns keep their observed levels. Numeric
        columns with more than :data:`_LABEL_LEAKAGE_BINS` distinct values
        are split into that many quantile bins; fewer levels are left as-is
        so a 0/1 target is not re-binned.
        """

        if not numeric or pd.api.types.is_bool_dtype(values):
            codes, _ = pd.factorize(values, sort=False)
            return np.asarray(codes, dtype=np.int64)
        array = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        if int(np.unique(array).size) <= _LABEL_LEAKAGE_BINS:
            codes, _ = pd.factorize(array, sort=False)
            return np.asarray(codes, dtype=np.int64)
        binned = pd.qcut(array, q=_LABEL_LEAKAGE_BINS, duplicates="drop")
        codes, _ = pd.factorize(binned, sort=False)
        return np.asarray(codes, dtype=np.int64)

    @staticmethod
    def _abs_pearson(left: np.ndarray, right: np.ndarray) -> float | None:
        """Absolute population Pearson correlation, or ``None`` if undefined."""

        if left.size < 3 or left.size != right.size:
            return None
        left = np.asarray(left, dtype=float)
        right = np.asarray(right, dtype=float)
        left_std = float(left.std(ddof=0))
        right_std = float(right.std(ddof=0))
        if left_std <= 0.0 or right_std <= 0.0:
            return None
        left_z = (left - float(left.mean())) / left_std
        right_z = (right - float(right.mean())) / right_std
        value = abs(float(np.dot(left_z, right_z) / left.size))
        if not math.isfinite(value):
            return None
        return float(min(value, 1.0))

    @staticmethod
    def _uncertainty_coefficient(
        feature_codes: np.ndarray, label_codes: np.ndarray
    ) -> float | None:
        """Share of label entropy explained by the feature, in ``[0, 1]``.

        This is ``I(feature; label) / H(label)``. It is ``None`` when the
        label does not vary, or when the feature has a distinct level on at
        least :data:`_LABEL_LEAKAGE_MAX_LEVEL_RATIO` of the rows: a near-key
        determines every label, so the coefficient would be 1 for an
        identifier as well as for a real leak.
        """

        feature_codes = np.asarray(feature_codes)
        label_codes = np.asarray(label_codes)
        n = int(feature_codes.size)
        if n < 3 or int(label_codes.size) != n:
            return None
        _, feature_inv = np.unique(feature_codes, return_inverse=True)
        _, label_inv = np.unique(label_codes, return_inverse=True)
        feature_levels = int(feature_inv.max()) + 1
        label_levels = int(label_inv.max()) + 1
        if feature_levels < 2 or label_levels < 2:
            return None
        if feature_levels / n >= _LABEL_LEAKAGE_MAX_LEVEL_RATIO:
            return None
        joint = np.zeros((feature_levels, label_levels), dtype=float)
        np.add.at(joint, (feature_inv, label_inv), 1.0)
        joint /= n
        px = joint.sum(axis=1, keepdims=True)
        py = joint.sum(axis=0, keepdims=True)
        py_nz = py.ravel()
        py_nz = py_nz[py_nz > 0.0]
        label_entropy = float(-(py_nz * np.log(py_nz)).sum())
        if label_entropy <= 1e-15:
            return None
        mask = joint > 0.0
        px_full = np.broadcast_to(px, joint.shape)
        py_full = np.broadcast_to(py, joint.shape)
        mutual_information = float(
            (
                joint[mask]
                * (
                    np.log(joint[mask])
                    - np.log(px_full[mask])
                    - np.log(py_full[mask])
                )
            ).sum()
        )
        if not math.isfinite(mutual_information) or mutual_information <= 0.0:
            return 0.0
        return float(min(max(mutual_information / label_entropy, 0.0), 1.0))

    @staticmethod
    def _variance_inflation_factors(
        frame: pd.DataFrame,
    ) -> tuple[dict[str, float], dict[str, tuple[str, float]]]:
        """VIF for each column, plus the strongest absolute correlation partner.

        Rows with any non-finite value are dropped. Constant columns are
        omitted because their VIF is undefined. The result is empty when
        fewer than two varying columns remain, or when complete rows do not
        outnumber the columns (the regressions would be saturated).

        An infinite VIF means the column is a linear combination of the
        others. Otherwise VIF comes from the diagonal of the inverse
        correlation matrix, which equals ``1 / (1 - R²)`` from regressing
        that column on the rest.
        """

        empty: tuple[dict[str, float], dict[str, tuple[str, float]]] = ({}, {})
        if frame.shape[1] < 2 or frame.empty:
            return empty
        values = frame.to_numpy(dtype=float, copy=True)
        keep_rows = np.isfinite(values).all(axis=1)
        values = values[keep_rows]
        if values.shape[0] < 3:
            return empty
        std = values.std(axis=0, ddof=0)
        keep_cols = std > 0.0
        values = values[:, keep_cols]
        names = [str(name) for name, ok in zip(frame.columns, keep_cols) if ok]
        n_rows, n_cols = values.shape
        if n_cols < 2 or n_rows < n_cols + 1:
            return empty

        centered = values - values.mean(axis=0, keepdims=True)
        scaled = centered / centered.std(axis=0, ddof=0, keepdims=True)
        corr = (scaled.T @ scaled) / n_rows
        corr = (corr + corr.T) / 2.0
        np.fill_diagonal(corr, 1.0)

        partners: dict[str, tuple[str, float]] = {}
        for index, name in enumerate(names):
            others = np.abs(corr[index]).copy()
            others[index] = -1.0
            partner_at = int(np.argmax(others))
            partner_r = float(others[partner_at])
            if partner_r < 0.0:
                continue
            partners[name] = (names[partner_at], partner_r)

        vifs = DatasetAuditor._vif_from_correlation(corr, names, scaled)
        return vifs, partners

    @staticmethod
    def _vif_from_correlation(
        corr: np.ndarray,
        names: list[str],
        scaled: np.ndarray,
    ) -> dict[str, float]:
        """Invert ``corr`` for VIF, falling back to least squares when singular."""

        try:
            if np.linalg.cond(corr) < _VIF_SINGULAR_CONDITION:
                diagonal = np.diag(np.linalg.inv(corr))
                if np.all(np.isfinite(diagonal)) and np.all(diagonal > 0.5):
                    return {
                        name: float(max(value, 1.0))
                        for name, value in zip(names, diagonal)
                    }
        except np.linalg.LinAlgError:
            pass

        result: dict[str, float] = {}
        for index, name in enumerate(names):
            target = scaled[:, index]
            design = np.delete(scaled, index, axis=1)
            coef, *_ = np.linalg.lstsq(design, target, rcond=None)
            residual = target - design @ coef
            ss_res = float(residual @ residual)
            ss_tot = float(target @ target)
            if ss_tot <= 1e-18:
                continue
            r_squared = 1.0 - ss_res / ss_tot
            if r_squared >= 1.0 - 1e-8:
                result[name] = math.inf
            else:
                r_squared = min(max(r_squared, 0.0), 1.0 - 1e-15)
                result[name] = 1.0 / (1.0 - r_squared)
        return result

    @staticmethod
    def _check_redundancy(
        data: pd.DataFrame,
        issues: list[AuditIssue],
        *,
        correlation_threshold: float = 0.95,
    ) -> None:
        """Detect highly correlated numeric column pairs (redundancy)."""
        numeric_cols = [
            col for col in data.columns
            if pd.api.types.is_numeric_dtype(data[col])
        ]
        if len(numeric_cols) < 2:
            return

        corr_matrix = data[numeric_cols].corr().abs()
        seen_pairs: set[tuple[str, str]] = set()

        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                col_i = numeric_cols[i]
                col_j = numeric_cols[j]
                r_val = float(corr_matrix.loc[col_i, col_j])
                if r_val >= correlation_threshold:
                    pair_key = tuple(sorted([col_i, col_j]))
                    if pair_key not in seen_pairs:
                        seen_pairs.add(pair_key)
                        issues.append(
                            AuditIssue(
                                check="redundancy",
                                severity="warning",
                                message=(
                                    f"Columns '{col_i}' and '{col_j}' are highly correlated "
                                    f"(|r| = {r_val:.3f}), suggesting redundancy."
                                ),
                                observed=round(r_val, 4),
                                threshold=correlation_threshold,
                            )
                        )

    @staticmethod
    def _check_duplicate_columns(
        data: pd.DataFrame,
        issues: list[AuditIssue],
    ) -> None:
        """Flag column pairs that hold identical values cell for cell.

        Correlation redundancy only sees numeric columns, so a copied text or
        categorical column slips past it; an exact content match is caught
        here regardless of dtype. Columns that are entirely missing are
        skipped, since two empty columns say nothing about each other.
        """

        if len(data) == 0:
            return
        for i in range(len(data.columns)):
            left = data.iloc[:, i]
            if left.notna().sum() == 0:
                continue
            for j in range(i + 1, len(data.columns)):
                right = data.iloc[:, j]
                if right.notna().sum() == 0:
                    continue
                same = (left == right) | (left.isna() & right.isna())
                if bool(same.all()):
                    name_i, name_j = str(data.columns[i]), str(data.columns[j])
                    issues.append(
                        AuditIssue(
                            check="duplicate_columns",
                            severity="warning",
                            message=(
                                f"Columns '{name_i}' and '{name_j}' contain "
                                "identical values."
                            ),
                            column=f"{name_i},{name_j}",
                        )
                    )

    @staticmethod
    def _schema_diff(
        data: pd.DataFrame,
        reference: pd.DataFrame,
        issues: list[AuditIssue],
    ) -> dict[str, dict[str, object]]:
        """Compare column schemas between current and reference datasets.

        Returns a dict mapping column names to a diff description:
        ``{"status": "added"|"removed"|"dtype_changed"|"same", "details": ...}``
        """
        diff: dict[str, dict[str, object]] = {}
        current_cols = set(data.columns)
        reference_cols = set(reference.columns)

        # Columns added in current data
        added_cols = current_cols - reference_cols
        for col in sorted(added_cols):
            diff[col] = {
                "status": "added",
                "dtype": str(data[col].dtype),
            }
            issues.append(
                AuditIssue(
                    check="schema_diff",
                    severity="info",
                    message=f"Column '{col}' added (dtype: {data[col].dtype}).",
                    column=col,
                )
            )

        # Columns removed from current data
        removed_cols = reference_cols - current_cols
        for col in sorted(removed_cols):
            diff[col] = {
                "status": "removed",
                "dtype": str(reference[col].dtype),
            }
            issues.append(
                AuditIssue(
                    check="schema_diff",
                    severity="warning",
                    message=f"Column '{col}' removed from dataset.",
                    column=col,
                )
            )

        # Columns with changed dtype
        shared_cols = current_cols & reference_cols
        for col in sorted(shared_cols):
            cur_dtype = str(data[col].dtype)
            ref_dtype = str(reference[col].dtype)
            if cur_dtype != ref_dtype:
                diff[col] = {
                    "status": "dtype_changed",
                    "from_dtype": ref_dtype,
                    "to_dtype": cur_dtype,
                }
                issues.append(
                    AuditIssue(
                        check="schema_diff",
                        severity="warning",
                        message=f"Column '{col}' dtype changed from '{ref_dtype}' to '{cur_dtype}'.",
                        column=col,
                        observed=cur_dtype,
                        threshold=ref_dtype,
                    )
                )
            else:
                diff[col] = {"status": "same", "dtype": cur_dtype}

        return diff

    @staticmethod
    def dataset_summary(data: pd.DataFrame) -> str:
        lines = [
            f'Shape: {data.shape[0]} rows x {data.shape[1]} columns',
            f'Memory usage: {data.memory_usage(deep=True).sum() / 1024:.1f} KB',
            '',
            'Column dtypes:',
        ]
        for dtype, count in data.dtypes.value_counts().items():
            lines.append(f'  {dtype}: {count}')
        lines.append('')
        lines.append('Missing values:')
        total_missing = int(data.isna().sum().sum())
        lines.append(f'  Total: {total_missing} ({total_missing / max(data.size, 1) * 100:.1f}%)')
        for col in data.columns[data.isna().any()]:
            n = int(data[col].isna().sum())
            lines.append(f'  {col}: {n} ({n / max(len(data), 1) * 100:.1f}%)')
        return chr(10).join(lines)

    @staticmethod
    def sample_dataset(
        data: pd.DataFrame,
        n: int = 5,
        method: str = 'head',
        seed: int = None,
    ) -> pd.DataFrame:
        if method == 'head':
            return data.head(n)
        if method == 'tail':
            return data.tail(n)
        if method in ('random', 'stratified'):
            rng = None if seed is None else seed
            if 'random' == method:
                return data.sample(n=n, random_state=rng)
            # stratified: use last column as strata
            strata_col = data.columns[-1]
            result = data.groupby(strata_col, group_keys=False).apply(
                lambda g: g.sample(min(len(g), max(1, n // data[strata_col].nunique())), random_state=rng)
            )
            return result
        raise ValueError(f"Unknown sampling method: {method}")

    @staticmethod
    def infer_optimal_dtypes(data: pd.DataFrame) -> dict[str, dict[str, str]]:
        suggestions = {}
        for col in data.columns:
            series = data[col]
            current = str(series.dtype)
            suggested = current
            if pd.api.types.is_float_dtype(series):
                if (series.dropna() % 1 == 0).all():
                    suggested = 'int32'
                else:
                    suggested = 'float32'
            elif pd.api.types.is_integer_dtype(series):
                if series.min() >= 0:
                    if series.max() <= 255:
                        suggested = 'uint8'
                    elif series.max() <= 65535:
                        suggested = 'uint16'
                    elif series.max() <= 4294967295:
                        suggested = 'uint32'
                    else:
                        # Wider than uint32 needs the full 64 bits; narrowing
                        # here would wrap the value around.
                        suggested = 'int64'
                else:
                    if series.min() >= -128 and series.max() <= 127:
                        suggested = 'int8'
                    elif series.min() >= -32768 and series.max() <= 32767:
                        suggested = 'int16'
                    elif series.min() >= -2147483648 and series.max() <= 2147483647:
                        suggested = 'int32'
                    else:
                        suggested = 'int64'
            elif pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
                nunique = series.nunique()
                if nunique > 0 and nunique / max(len(series), 1) < 0.5 and nunique < 100:
                    suggested = 'category'
            if suggested != current:
                suggestions[col] = {
                    'current_dtype': current,
                    'suggested_dtype': suggested,
                }
        return suggestions


    @staticmethod
    def apply_optimal_dtypes(
        data: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[str, str]]:
        """Cast columns to the dtypes ``infer_optimal_dtypes`` suggests.

        Returns the converted frame alongside a mapping of column name to the
        reason its cast was skipped, so callers can tell a genuine no-op from
        a silently dropped conversion.

        Integer targets are widened to their pandas nullable equivalent when
        the column holds nulls -- ``astype('int32')`` raises on NaN, and
        silently leaving those columns unconverted would understate the
        saving that ``memory_optimization_report`` promises. Any cast that
        still fails is recorded and the original column kept, so an
        unconvertible column never costs the caller the rest of the frame.
        """
        suggestions = DatasetAuditor.infer_optimal_dtypes(data)
        converted = data.copy()
        skipped: dict[str, str] = {}
        for column, suggestion in suggestions.items():
            target = suggestion["suggested_dtype"]
            series = data[column]
            if target != "category" and series.isna().any():
                if target.startswith("int") or target.startswith("uint"):
                    target = target.capitalize() if target.startswith("int") else "UInt" + target[4:]
            try:
                cast = series.astype(target)
            except (TypeError, ValueError, OverflowError) as exc:
                skipped[column] = f"{type(exc).__name__}: {exc}"
                continue
            # An integer narrowing must be exact: numpy wraps silently rather
            # than raising, so a value too wide for the target would come back
            # as a different number. Round-tripping catches that. Float
            # narrowing is deliberately exempt -- losing precision is the
            # point of float32, and an exact check would reject every one.
            if target.lower().startswith(("int", "uint")) and not cast.astype(series.dtype).equals(series):
                skipped[column] = f"lossy cast to {target} would not round-trip"
                continue
            converted[column] = cast
        return converted, skipped


    @staticmethod
    def cramers_v(
        left: "pd.Series",
        right: "pd.Series",
        *,
        bias_correction: bool = True,
    ) -> float:
        """Cramér's V association between two categorical series.

        Builds a contingency table over rows where both sides are non-missing,
        computes Pearson's chi-square, and returns V in ``[0, 1]``. With
        ``bias_correction=True`` (default) the Bergsma–Dassios correction is
        applied so small tables are not overstated. Identical columns yield
        1.0; independent columns yield ~0.
        """
        a = left if isinstance(left, pd.Series) else pd.Series(left)
        b = right if isinstance(right, pd.Series) else pd.Series(right)
        if len(a) != len(b):
            raise ValueError("left and right must have the same length")
        mask = a.notna() & b.notna()
        if int(mask.sum()) == 0:
            return float("nan")
        a = a.loc[mask].astype(str)
        b = b.loc[mask].astype(str)
        table = pd.crosstab(a, b)
        n = float(table.to_numpy().sum())
        if n <= 0:
            return float("nan")
        r, k = table.shape
        if r < 2 or k < 2:
            # A single level on either side cannot show association.
            return 0.0
        observed = table.to_numpy(dtype=float)
        row_sums = observed.sum(axis=1, keepdims=True)
        col_sums = observed.sum(axis=0, keepdims=True)
        expected = row_sums @ col_sums / n
        with np.errstate(divide="ignore", invalid="ignore"):
            chi2 = float(np.nansum((observed - expected) ** 2 / expected))
        if not bias_correction:
            denom = n * min(r - 1, k - 1)
            if denom <= 0:
                return float("nan")
            return float(min(1.0, math.sqrt(max(0.0, chi2 / denom))))
        # Bergsma–Dassios bias correction.
        phi2 = chi2 / n
        phi2_corr = max(0.0, phi2 - ((r - 1) * (k - 1)) / max(n - 1, 1.0))
        r_corr = r - ((r - 1) ** 2) / max(n - 1, 1.0)
        k_corr = k - ((k - 1) ** 2) / max(n - 1, 1.0)
        denom = min(max(r_corr - 1.0, 0.0), max(k_corr - 1.0, 0.0))
        if denom <= 0:
            return 0.0
        return float(min(1.0, math.sqrt(phi2_corr / denom)))

    def categorical_association_report(
        self,
        data: pd.DataFrame,
        *,
        columns: Sequence[str] | None = None,
        top: int = 20,
        min_v: float = 0.0,
        threshold: float = DEFAULT_CRAMERS_V_THRESHOLD,
        max_levels: int = DEFAULT_ASSOCIATION_MAX_LEVELS,
        bias_correction: bool = True,
    ) -> list[dict[str, object]]:
        """Pairwise Cramér's V for categorical (and low-cardinality) columns.

        Pearson redundancy only sees numeric columns. This report fills that
        gap for text / categorical features: every pair of eligible columns
        gets a Cramér's V score, then pairs at or above ``min_v`` are returned
        sorted by descending V. Pairs at or above ``threshold`` are marked
        ``associated=True`` so a CI gate can fail on them.

        A column is eligible when it is non-numeric, or numeric with at most
        ``max_levels`` distinct non-missing values (so boolean / coded
        categoricals participate). Columns with fewer than two distinct
        levels, or more than ``max_levels`` levels, are skipped. Identifier-
        like columns (every non-missing value unique) are also skipped.

        Parameters
        ----------
        data:
            Tabular frame to inspect.
        columns:
            Optional subset of column names. Defaults to every eligible
            column in ``data``.
        top:
            Maximum number of pairs to return.
        min_v:
            Minimum Cramér's V for a pair to be included (0.0–1.0).
        threshold:
            V at or above which ``associated`` is set True.
        max_levels:
            Maximum distinct non-missing values a column may have to be
            treated as categorical.
        bias_correction:
            Apply the Bergsma–Dassios correction (recommended for small n).
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")
        for name, value in (("min_v", min_v), ("threshold", threshold)):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not 0.0 <= float(value) <= 1.0
            ):
                raise ValueError(f"{name} must be a number between 0 and 1")
        if (
            not isinstance(max_levels, int)
            or isinstance(max_levels, bool)
            or max_levels < 2
        ):
            raise ValueError("max_levels must be an integer >= 2")

        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        if columns is None:
            candidates = list(frame.columns)
        else:
            candidates = list(columns)
            missing = [c for c in candidates if c not in frame.columns]
            if missing:
                raise ValueError(f"unknown columns: {missing}")

        eligible: list[str] = []
        for column in candidates:
            series = frame[column]
            n_valid = int(series.notna().sum())
            if n_valid < 2:
                continue
            n_unique = int(series.nunique(dropna=True))
            if n_unique < 2 or n_unique > max_levels:
                continue
            if n_unique >= n_valid:
                # Identifier-like: every non-missing value is unique.
                continue
            # Non-numeric columns always qualify once level bounds pass.
            # Numeric columns with few distinct values (bools, codes) also
            # qualify; high-cardinality numerics were already excluded.
            eligible.append(str(column))

        rows: list[dict[str, object]] = []
        for i in range(len(eligible)):
            for j in range(i + 1, len(eligible)):
                col_a, col_b = eligible[i], eligible[j]
                v = DatasetAuditor.cramers_v(
                    frame[col_a],
                    frame[col_b],
                    bias_correction=bias_correction,
                )
                if v != v:  # NaN
                    continue
                if float(v) < float(min_v):
                    continue
                n_levels_a = int(frame[col_a].nunique(dropna=True))
                n_levels_b = int(frame[col_b].nunique(dropna=True))
                pair_n = int((frame[col_a].notna() & frame[col_b].notna()).sum())
                rows.append(
                    {
                        "column_a": col_a,
                        "column_b": col_b,
                        "cramers_v": float(v),
                        "n": pair_n,
                        "levels_a": n_levels_a,
                        "levels_b": n_levels_b,
                        "associated": bool(float(v) >= float(threshold)),
                        "threshold": float(threshold),
                    }
                )

        rows.sort(
            key=lambda r: (
                -float(r["cramers_v"]),
                str(r["column_a"]),
                str(r["column_b"]),
            )
        )
        return rows[:top]

    @staticmethod
    def functional_dependency_g3(
        determinant: "pd.Series",
        dependent: "pd.Series",
    ) -> tuple[float, int, int]:
        """g3 error of the dependency ``determinant -> dependent``.

        g3 (Kivinen & Mannila, 1995) is the minimum share of rows that must be
        removed for the dependency to hold exactly: for each determinant value
        keep only the rows carrying its most frequent dependent value. Rows
        where either side is missing are ignored.

        Returns ``(g3, violating_rows, n)``. ``g3 == 0`` means an exact
        functional dependency; ``n == 0`` yields ``(nan, 0, 0)``.
        """
        a = determinant if isinstance(determinant, pd.Series) else pd.Series(determinant)
        b = dependent if isinstance(dependent, pd.Series) else pd.Series(dependent)
        if len(a) != len(b):
            raise ValueError("determinant and dependent must have the same length")
        mask = a.notna().to_numpy() & b.notna().to_numpy()
        n = int(mask.sum())
        if n == 0:
            return float("nan"), 0, 0
        pair = pd.DataFrame(
            {"a": a.to_numpy()[mask], "b": b.to_numpy()[mask]}
        )
        counts = pair.groupby(["a", "b"], sort=False, dropna=False).size()
        kept = int(counts.groupby(level=0, sort=False).max().sum())
        violations = n - kept
        return float(violations / n), int(violations), n

    def functional_dependency_report(
        self,
        data: pd.DataFrame,
        *,
        columns: Sequence[str] | None = None,
        top: int = 20,
        max_g3: float = DEFAULT_FD_MAX_G3,
        max_determinant_ratio: float = DEFAULT_FD_MAX_DETERMINANT_RATIO,
        include_all: bool = False,
    ) -> list[dict[str, object]]:
        """Find exact and approximate functional dependencies ``A -> B``.

        A functional dependency means every value of ``A`` maps to a single
        value of ``B`` (``zip_code -> city``, ``product_id -> category``).
        Such columns are redundant or derived: they leak through
        preprocessing, double-count in models, and silently break when the
        mapping is violated by a data-entry error. Each ordered pair of
        eligible columns is scored with the g3 error (share of rows that
        would have to change for the dependency to hold); pairs with
        ``g3 <= max_g3`` are returned with ``dependency=True``.

        ``exact`` marks ``g3 == 0``; ``bijective`` marks pairs where the
        reverse dependency ``B -> A`` also holds within ``max_g3`` (a
        relabelled copy). Determinants whose distinct-value count exceeds
        ``max_determinant_ratio`` of the rows (identifier-like columns that
        trivially determine everything) and constant dependents are skipped.

        Parameters
        ----------
        data:
            Tabular frame to inspect.
        columns:
            Optional subset of column names (default: every column).
        top:
            Maximum number of rows to return.
        max_g3:
            g3 error at or below which a dependency is reported (0.0-1.0).
        max_determinant_ratio:
            Maximum ``distinct / non-missing`` ratio for a determinant.
        include_all:
            Also return scored pairs above ``max_g3`` (``dependency=False``),
            useful for eyeballing near misses.
        """
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")
        for name, value in (
            ("max_g3", max_g3),
            ("max_determinant_ratio", max_determinant_ratio),
        ):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not 0.0 <= float(value) <= 1.0
            ):
                raise ValueError(f"{name} must be a number between 0 and 1")

        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        if columns is None:
            candidates = list(frame.columns)
        else:
            candidates = list(columns)
            missing = [c for c in candidates if c not in frame.columns]
            if missing:
                raise ValueError(f"unknown columns: {missing}")

        levels: dict[str, int] = {}
        valid: dict[str, int] = {}
        for column in candidates:
            series = frame[column]
            valid[column] = int(series.notna().sum())
            levels[column] = int(series.nunique(dropna=True))

        def can_determine(column: object) -> bool:
            n_valid = valid[column]
            if n_valid < 2 or levels[column] < 1:
                return False
            return levels[column] / n_valid <= float(max_determinant_ratio)

        def can_depend(column: object) -> bool:
            return valid[column] >= 2 and levels[column] >= 2

        scores: dict[tuple[object, object], tuple[float, int, int]] = {}

        def score(a: object, b: object) -> tuple[float, int, int]:
            key = (a, b)
            if key not in scores:
                scores[key] = DatasetAuditor.functional_dependency_g3(frame[a], frame[b])
            return scores[key]

        rows: list[dict[str, object]] = []
        for a in candidates:
            if not can_determine(a):
                continue
            for b in candidates:
                if a == b or not can_depend(b):
                    continue
                g3, violations, n = score(a, b)
                if g3 != g3 or n < 2:  # NaN / too few rows
                    continue
                is_dependency = g3 <= float(max_g3)
                if not is_dependency and not include_all:
                    continue
                bijective = False
                if is_dependency and can_determine(b) and can_depend(a):
                    reverse_g3, _, _ = score(b, a)
                    bijective = bool(reverse_g3 == reverse_g3 and reverse_g3 <= float(max_g3))
                rows.append(
                    {
                        "determinant": str(a),
                        "dependent": str(b),
                        "g3": float(g3),
                        "violating_rows": int(violations),
                        "n": int(n),
                        "determinant_levels": levels[a],
                        "dependent_levels": levels[b],
                        "exact": bool(violations == 0),
                        "bijective": bijective,
                        "dependency": bool(is_dependency),
                        "max_g3": float(max_g3),
                    }
                )

        rows.sort(
            key=lambda r: (
                not r["dependency"],
                float(r["g3"]),
                -int(r["dependent_levels"]),
                str(r["determinant"]),
                str(r["dependent"]),
            )
        )
        return rows[:top]

    @staticmethod
    @staticmethod
    def chi_square_sf(statistic: float, df: float) -> float:
        """Upper-tail chi-square probability via the regularized gamma ``Q(df/2, x/2)``.

        Pure Python (series / Lentz continued fraction), so the MCAR test does
        not need scipy.
        """
        if df <= 0:
            raise ValueError("df must be positive")
        a = df / 2.0
        x = max(0.0, float(statistic)) / 2.0
        if x == 0.0:
            return 1.0
        if math.isinf(x):
            return 0.0
        log_prefix = -x + a * math.log(x) - math.lgamma(a)
        if x < a + 1.0:
            term = total = 1.0 / a
            ap = a
            for _ in range(10000):
                ap += 1.0
                term *= x / ap
                total += term
                if abs(term) < abs(total) * 1e-16:
                    break
            return float(min(1.0, max(0.0, 1.0 - total * math.exp(log_prefix))))
        tiny = 1e-300
        b = x + 1.0 - a
        c = 1.0 / tiny
        d = 1.0 / b
        h = d
        for i in range(1, 10000):
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            d = tiny if abs(d) < tiny else d
            c = b + an / c
            c = tiny if abs(c) < tiny else c
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-16:
                break
        return float(min(1.0, max(0.0, math.exp(log_prefix) * h)))

    @staticmethod
    def em_mean_covariance(
        values: np.ndarray, *, max_iter: int = DEFAULT_MCAR_MAX_ITER, tol: float = 1e-8
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Maximum-likelihood mean / covariance of a Gaussian with missing values (EM).

        ``values`` is ``(n, p)`` with ``NaN`` for missing entries; rows with no
        observed value must be removed first. Starts from available-case means
        and variances, then alternates the E-step (conditional means and
        covariances of the missing block given the observed block, per
        missingness pattern) with the M-step until the largest parameter
        change is below ``tol``. Returns ``(mean, covariance, iterations)``.
        """
        X = np.asarray(values, dtype=float)
        n, p = X.shape
        observed = ~np.isnan(X)
        mu = np.nanmean(X, axis=0)
        var = np.nanvar(X, axis=0)
        var[~np.isfinite(var) | (var <= 0)] = 1.0
        sigma = np.diag(var)
        patterns: dict[bytes, list[int]] = {}
        for i in range(n):
            patterns.setdefault(observed[i].tobytes(), []).append(i)
        groups = [(observed[rows[0]], np.asarray(rows)) for rows in patterns.values()]
        iterations = 0
        for iterations in range(1, int(max_iter) + 1):
            sum_x = np.zeros(p)
            sum_xx = np.zeros((p, p))
            for obs, rows in groups:
                mis = ~obs
                block = X[np.ix_(rows, np.flatnonzero(obs))]
                filled = np.empty((rows.size, p))
                filled[:, obs] = block
                cond_cov = np.zeros((p, p))
                if mis.any():
                    s_oo = sigma[np.ix_(obs, obs)]
                    s_mo = sigma[np.ix_(mis, obs)]
                    coef = np.linalg.solve(s_oo, s_mo.T).T  # (m, o)
                    filled[:, mis] = mu[mis] + (block - mu[obs]) @ coef.T
                    cond_cov[np.ix_(mis, mis)] = sigma[np.ix_(mis, mis)] - coef @ s_mo.T
                sum_x += filled.sum(axis=0)
                sum_xx += filled.T @ filled + rows.size * cond_cov
            new_mu = sum_x / n
            new_sigma = sum_xx / n - np.outer(new_mu, new_mu)
            new_sigma = (new_sigma + new_sigma.T) / 2.0
            change = max(np.max(np.abs(new_mu - mu)), np.max(np.abs(new_sigma - sigma)))
            mu, sigma = new_mu, new_sigma
            if change < tol:
                break
        return mu, sigma, iterations

    def special_codes_report(self, data: pd.DataFrame, **kwargs: object) -> dict[str, object]:
        """Find survey codes; see :func:`dataset_audit_kit.special_codes.special_codes_report`."""
        from .special_codes import special_codes_report

        return special_codes_report(data, **kwargs)  # type: ignore[arg-type]

    def simpsons_paradox_report(
        self,
        data: pd.DataFrame,
        target: str,
        **kwargs,
    ) -> dict[str, object]:
        """Flag Simpson's paradox reversals; see :func:`dataset_audit_kit.simpson.simpsons_paradox_report`."""
        from .simpson import simpsons_paradox_report

        return simpsons_paradox_report(data, target, **kwargs)

    def mcar_test_report(
        self,
        data: pd.DataFrame,
        *,
        columns: Sequence[str] | None = None,
        alpha: float = DEFAULT_MCAR_ALPHA,
        max_iter: int = DEFAULT_MCAR_MAX_ITER,
        top_patterns: int = 20,
    ) -> dict[str, object]:
        """Little's (1988) chi-square test that numeric data are missing completely at random.

        Under MCAR, missingness is unrelated to any value, so complete-case
        analysis and simple imputation are unbiased; when MCAR is rejected
        the data are at best MAR and naive deletion can bias every
        downstream estimate. The test groups rows by missingness pattern
        ``j`` and compares each pattern's observed-variable means ``ybar_j``
        with the EM maximum-likelihood estimates ``(mu, Sigma)``::

            d2 = sum_j n_j (ybar_j - mu_j)' Sigma_j^{-1} (ybar_j - mu_j)

        which is asymptotically chi-square with ``sum_j p_j - p`` degrees of
        freedom (``p_j`` observed variables in pattern ``j``). A small
        p-value means pattern means differ more than chance allows, i.e. the
        data are *not* MCAR.

        Only numeric columns are used (default: every numeric column with at
        least two observed values and non-zero variance); rows with every
        selected column missing are dropped. Returns a dict with
        ``statistic``, ``df``, ``p_value``, ``mcar_rejected`` (``p < alpha``),
        ``n_rows`` / ``n_dropped_rows``, ``n_patterns``, ``columns``,
        ``missing_share`` per column, the EM ``mean`` and iteration count, and
        the ``patterns`` table (most frequent first) with each pattern's
        missing columns and its contribution to ``d2``. With no missing
        values the test is undefined: ``statistic`` and ``p_value`` are
        ``None`` and ``note`` says why.
        """
        if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must be a number between 0 and 1 (exclusive)")
        if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter <= 0:
            raise ValueError("max_iter must be a positive integer")
        if not isinstance(top_patterns, int) or isinstance(top_patterns, bool) or top_patterns <= 0:
            raise ValueError("top_patterns must be a positive integer")
        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        if columns is None:
            candidates = [
                c for c in frame.columns
                if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])
            ]
        else:
            candidates = list(columns)
            unknown = [c for c in candidates if c not in frame.columns]
            if unknown:
                raise ValueError(f"unknown columns: {unknown}")
            bad = [c for c in candidates if not pd.api.types.is_numeric_dtype(frame[c])]
            if bad:
                raise ValueError(f"MCAR test needs numeric columns; not numeric: {bad}")
        usable = []
        for c in candidates:
            col = pd.to_numeric(frame[c], errors="coerce").astype(float)
            if col.notna().sum() >= 2 and float(col.var(skipna=True)) > 0:
                usable.append(c)
        if not usable:
            raise ValueError("no numeric columns with at least two distinct observed values")
        X_all = frame[usable].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        keep = ~np.isnan(X_all).all(axis=1)
        X = X_all[keep]
        n, p = X.shape
        missing_share = {str(c): float(np.isnan(X_all[:, j]).mean()) for j, c in enumerate(usable)}
        base: dict[str, object] = {
            "columns": [str(c) for c in usable],
            "n_rows": int(n),
            "n_dropped_rows": int((~keep).sum()),
            "missing_share": missing_share,
            "alpha": float(alpha),
        }
        observed = ~np.isnan(X)
        if observed.all():
            return {
                **base,
                "statistic": None, "df": 0, "p_value": None, "mcar_rejected": False,
                "n_patterns": 1, "mean": [float(v) for v in X.mean(axis=0)], "em_iterations": 0,
                "patterns": [], "note": "no missing values in the selected columns",
            }
        mu, sigma, iterations = DatasetAuditor.em_mean_covariance(X, max_iter=max_iter)
        patterns: dict[bytes, list[int]] = {}
        for i in range(n):
            patterns.setdefault(observed[i].tobytes(), []).append(i)
        d2 = 0.0
        df = 0
        rows_out: list[dict[str, object]] = []
        for key, rows in patterns.items():
            obs = observed[rows[0]]
            idx = np.flatnonzero(obs)
            diff = X[np.ix_(rows, idx)].mean(axis=0) - mu[idx]
            s_oo = sigma[np.ix_(idx, idx)]
            contrib = float(len(rows) * diff @ np.linalg.lstsq(s_oo, diff, rcond=None)[0])
            d2 += contrib
            df += int(idx.size)
            rows_out.append({
                "missing_columns": [str(usable[j]) for j in np.flatnonzero(~obs)],
                "n": len(rows),
                "share": len(rows) / n,
                "contribution": contrib,
            })
        df -= p
        rows_out.sort(key=lambda r: (-int(r["n"]), len(r["missing_columns"]), r["missing_columns"]))
        if df <= 0:
            p_value = None
            note = "degrees of freedom <= 0 (too few missingness patterns)"
        else:
            p_value = DatasetAuditor.chi_square_sf(d2, df)
            note = None
        return {
            **base,
            "statistic": float(d2),
            "df": int(df),
            "p_value": p_value,
            "mcar_rejected": bool(p_value is not None and p_value < float(alpha)),
            "n_patterns": len(patterns),
            "mean": [float(v) for v in mu],
            "em_iterations": int(iterations),
            "patterns": rows_out[:top_patterns],
            "note": note,
        }

    @staticmethod
    def chi_square_quantile(prob: float, df: float) -> float:
        """Inverse of the chi-square CDF (``P(X <= q) = prob``) by bisection on :meth:`chi_square_sf`."""
        if not 0.0 < float(prob) < 1.0:
            raise ValueError("prob must be strictly between 0 and 1")
        if df <= 0:
            raise ValueError("df must be positive")
        lo, hi = 0.0, max(1.0, float(df))
        while 1.0 - DatasetAuditor.chi_square_sf(hi, df) < prob:
            hi *= 2.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if 1.0 - DatasetAuditor.chi_square_sf(mid, df) < prob:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1e-12 * max(1.0, hi):
                break
        return 0.5 * (lo + hi)

    @staticmethod
    def minimum_covariance_determinant(
        X: np.ndarray,
        *,
        support_fraction: float | None = None,
        n_starts: int = 50,
        max_c_steps: int = 100,
        random_state: int | None = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """FastMCD (Rousseeuw & Van Driessen, 1999) robust location / scatter.

        Finds the ``h``-subset of rows whose classical covariance has the
        smallest determinant via random ``(p+1)``-point starts refined by
        concentration steps (C-steps), then applies the usual consistency
        factor and one reweighting step (rows with squared robust distance
        ``<= chi2_{p, 0.975}`` get weight 1, followed by the matching
        consistency correction). ``h`` defaults to
        ``(n + p + 1) // 2`` (maximum breakdown). Returns
        ``(location, covariance, raw_support_mask)``.
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2-D array")
        n, p = X.shape
        if p < 1 or n < p + 2:
            raise ValueError("need at least p + 2 complete rows for MCD")
        if not np.isfinite(X).all():
            raise ValueError("X must not contain NaN or infinite values")
        if support_fraction is None:
            h = (n + p + 1) // 2
        else:
            if not 0.5 <= float(support_fraction) <= 1.0:
                raise ValueError("support_fraction must be in [0.5, 1]")
            h = int(math.ceil(float(support_fraction) * n))
        h = min(n, max(h, p + 1))
        if not isinstance(n_starts, int) or isinstance(n_starts, bool) or n_starts <= 0:
            raise ValueError("n_starts must be a positive integer")
        rng = np.random.default_rng(random_state)

        def _fit(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
            mu = X[rows].mean(axis=0)
            cov = np.atleast_2d(np.cov(X[rows], rowvar=False, bias=True))
            sign, logdet = np.linalg.slogdet(cov)
            return mu, cov, (logdet if sign > 0 else -np.inf)

        def _d2(mu: np.ndarray, cov: np.ndarray) -> np.ndarray:
            diff = X - mu
            sol = np.linalg.lstsq(cov, diff.T, rcond=None)[0]
            return np.einsum("ij,ji->i", diff, sol)

        best: tuple[float, np.ndarray] | None = None
        for _ in range(n_starts):
            rows = rng.choice(n, size=p + 1, replace=False)
            mu, cov, _ = _fit(rows)
            # Grow a singular start until its covariance is invertible.
            while np.linalg.matrix_rank(cov) < p and rows.size < n:
                extra = rng.choice(np.setdiff1d(np.arange(n), rows), size=1)
                rows = np.concatenate([rows, extra])
                mu, cov, _ = _fit(rows)
            prev = np.inf
            for _ in range(max_c_steps):
                rows = np.argsort(_d2(mu, cov), kind="stable")[:h]
                mu, cov, logdet = _fit(rows)
                if logdet == -np.inf:  # exact fit: h points on a hyperplane
                    break
                if prev - logdet <= 1e-12:
                    break
                prev = logdet
            if best is None or logdet < best[0]:
                best = (logdet, np.sort(rows))
        assert best is not None
        support = np.zeros(n, dtype=bool)
        support[best[1]] = True
        mu, cov, _ = _fit(best[1])
        if h < n:
            q = DatasetAuditor.chi_square_quantile(h / n, p)
            consistency = (h / n) / (1.0 - DatasetAuditor.chi_square_sf(q, p + 2))
            cov = cov * consistency
        cutoff = DatasetAuditor.chi_square_quantile(0.975, p)
        keep = _d2(mu, cov) <= cutoff
        if keep.sum() >= p + 1:
            mu = X[keep].mean(axis=0)
            cov = np.atleast_2d(np.cov(X[keep], rowvar=False, bias=False))
            # Truncating at the 0.975 quantile shrinks the scatter; rescale for
            # consistency at the normal model (as in robustbase::covMcd).
            cov = cov * 0.975 / (1.0 - DatasetAuditor.chi_square_sf(cutoff, p + 2))
        return mu, cov, support

    def multivariate_outlier_report(
        self,
        data: pd.DataFrame,
        *,
        columns: Sequence[str] | None = None,
        alpha: float = 0.025,
        support_fraction: float | None = None,
        random_state: int | None = 0,
        top: int = 20,
    ) -> dict[str, object]:
        """Flag rows that are outlying *jointly* using robust Mahalanobis distances.

        Per-column z-score / IQR rules miss rows whose values are each
        unremarkable but whose combination is implausible (e.g. height 150 cm
        with weight 120 kg). This fits FastMCD location / scatter on the
        complete numeric rows, so the outliers cannot mask themselves by
        inflating the covariance, and flags rows whose squared robust distance
        exceeds the ``chi2_{p, 1 - alpha}`` quantile. The classical
        (non-robust) distance is reported alongside so masking is visible.

        Returns a dict with ``columns``, ``n_rows`` (complete rows used),
        ``n_dropped_rows`` (rows with missing values), ``threshold``,
        ``n_outliers`` / ``outlier_share``, robust ``location``, the
        ``outliers`` table (largest distance first, at most ``top`` entries,
        each with the row ``index``, ``robust_distance``,
        ``classical_distance``, ``p_value`` and the column ``values``) and
        ``masked`` — outliers the classical distance would have missed.
        """
        if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must be a number between 0 and 1 (exclusive)")
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")
        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        if columns is None:
            candidates = [
                c for c in frame.columns
                if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])
            ]
        else:
            candidates = list(columns)
            unknown = [c for c in candidates if c not in frame.columns]
            if unknown:
                raise ValueError(f"unknown columns: {unknown}")
            bad = [c for c in candidates if not pd.api.types.is_numeric_dtype(frame[c])]
            if bad:
                raise ValueError(f"multivariate outliers need numeric columns; not numeric: {bad}")
        numeric = frame[candidates].apply(pd.to_numeric, errors="coerce").astype(float)
        usable = [c for c in candidates if numeric[c].nunique(dropna=True) > 1]
        if not usable:
            raise ValueError("no numeric columns with at least two distinct values")
        sub = numeric[usable].replace([np.inf, -np.inf], np.nan)
        complete = sub.notna().all(axis=1)
        sub = sub[complete]
        X = sub.to_numpy(dtype=float)
        n, p = X.shape
        mu, cov, support = DatasetAuditor.minimum_covariance_determinant(
            X, support_fraction=support_fraction, random_state=random_state
        )
        diff = X - mu
        robust_d2 = np.einsum("ij,ji->i", diff, np.linalg.lstsq(cov, diff.T, rcond=None)[0])
        cdiff = X - X.mean(axis=0)
        ccov = np.atleast_2d(np.cov(X, rowvar=False))
        classical_d2 = np.einsum("ij,ji->i", cdiff, np.linalg.lstsq(ccov, cdiff.T, rcond=None)[0])
        threshold = DatasetAuditor.chi_square_quantile(1.0 - float(alpha), p)
        flagged = np.flatnonzero(robust_d2 > threshold)
        order = flagged[np.argsort(-robust_d2[flagged], kind="stable")]
        index = list(sub.index)
        outliers = []
        masked = []
        for i in order:
            entry = {
                "index": index[i].item() if hasattr(index[i], "item") else index[i],
                "robust_distance": float(math.sqrt(max(robust_d2[i], 0.0))),
                "classical_distance": float(math.sqrt(max(classical_d2[i], 0.0))),
                "p_value": float(DatasetAuditor.chi_square_sf(robust_d2[i], p)),
                "values": {str(c): float(X[i, j]) for j, c in enumerate(usable)},
            }
            outliers.append(entry)
            if classical_d2[i] <= threshold:
                masked.append(entry["index"])
        return {
            "columns": [str(c) for c in usable],
            "n_rows": int(n),
            "n_dropped_rows": int((~complete).sum()),
            "alpha": float(alpha),
            "threshold": float(math.sqrt(threshold)),
            "support_size": int(support.sum()),
            "n_outliers": int(flagged.size),
            "outlier_share": float(flagged.size / n) if n else 0.0,
            "location": {str(c): float(mu[j]) for j, c in enumerate(usable)},
            "outliers": outliers[:top],
            "masked": masked,
        }

    def memory_optimization_report(
        data: pd.DataFrame,
        *,
        min_saved_bytes: int = 0,
    ) -> dict[str, object]:
        """Measure what ``infer_optimal_dtypes`` would actually save.

        ``infer_optimal_dtypes`` names a better dtype for each column but says
        nothing about the payoff, which is the number that decides whether a
        conversion is worth doing. This runs the casts, measures deep memory
        usage per column before and after, and reports the difference.

        The returned mapping carries ``columns`` (per-column rows sorted by
        bytes saved, descending), ``current_bytes``, ``optimized_bytes``,
        ``saved_bytes`` and ``saved_ratio`` for the whole frame, plus
        ``skipped`` for columns whose cast failed. Frame totals always cover
        every column, so they stay accurate no matter how ``min_saved_bytes``
        filters the per-column rows.

        Parameters
        ----------
        min_saved_bytes:
            Omit per-column rows saving fewer bytes than this. Must be a
            non-negative integer.
        """
        if (
            not isinstance(min_saved_bytes, int)
            or isinstance(min_saved_bytes, bool)
            or min_saved_bytes < 0
        ):
            raise ValueError("min_saved_bytes must be a non-negative integer")

        converted, skipped = DatasetAuditor.apply_optimal_dtypes(data)
        before = data.memory_usage(deep=True, index=False)
        after = converted.memory_usage(deep=True, index=False)

        rows: list[dict[str, object]] = []
        for column in data.columns:
            current = int(before[column])
            optimized = int(after[column])
            saved = current - optimized
            if saved < min_saved_bytes:
                continue
            rows.append(
                {
                    "column": column,
                    "current_dtype": str(data[column].dtype),
                    "optimized_dtype": str(converted[column].dtype),
                    "current_bytes": current,
                    "optimized_bytes": optimized,
                    "saved_bytes": saved,
                    "saved_ratio": round(saved / current, 4) if current else 0.0,
                }
            )
        rows.sort(key=lambda row: (-int(row["saved_bytes"]), str(row["column"])))

        current_total = int(before.sum())
        optimized_total = int(after.sum())
        saved_total = current_total - optimized_total
        return {
            "columns": rows,
            "current_bytes": current_total,
            "optimized_bytes": optimized_total,
            "saved_bytes": saved_total,
            "saved_ratio": round(saved_total / current_total, 4) if current_total else 0.0,
            "skipped": skipped,
        }

    # ------------------------------------------------------------------
    # Confident learning: label issues from out-of-sample predicted probs
    # ------------------------------------------------------------------
    @staticmethod
    def _label_issue_inputs(
        labels: "Sequence[int] | np.ndarray", pred_probs: "np.ndarray"
    ) -> tuple[np.ndarray, np.ndarray]:
        y = np.asarray(labels)
        P = np.asarray(pred_probs, dtype=float)
        if P.ndim != 2 or P.shape[1] < 2:
            raise ValueError("pred_probs must be a 2-D array with at least two class columns")
        if y.ndim != 1 or len(y) != P.shape[0]:
            raise ValueError("labels must be 1-D with one entry per pred_probs row")
        if len(y) == 0:
            raise ValueError("at least one example is required")
        if not np.all(np.isfinite(P)) or np.any(P < 0):
            raise ValueError("pred_probs must be finite and non-negative")
        if not np.issubdtype(y.dtype, np.integer):
            if np.any(np.asarray(y, dtype=float) % 1 != 0):
                raise ValueError("labels must be integer class indices")
            y = y.astype(int)
        if y.min() < 0 or y.max() >= P.shape[1]:
            raise ValueError("labels must be class indices in [0, n_classes)")
        sums = P.sum(axis=1, keepdims=True)
        if np.any(sums <= 0):
            raise ValueError("every pred_probs row must have positive mass")
        return y.astype(int), P / sums

    @staticmethod
    def _round_preserving_sum(values: "np.ndarray") -> np.ndarray:
        """Round floats to integers while keeping their (rounded) sum."""
        floats = np.asarray(values, dtype=float)
        ints = floats.round()
        target = float(np.round(floats.sum()))
        while abs(ints.sum() - target) > 1e-6:
            diff = target - ints.sum()
            step = 1.0 if diff > 0 else -1.0
            changes = min(int(round(abs(diff))), len(floats))
            order = np.argsort(floats - ints)
            order = order[::-1] if step > 0 else order
            ints[order[:changes]] += step
        return ints

    @staticmethod
    def confident_joint(
        labels: "Sequence[int] | np.ndarray",
        pred_probs: "np.ndarray",
        *,
        calibrate: bool = True,
    ) -> dict[str, object]:
        """Estimate the joint of given and latent true labels (Northcutt et al., 2021).

        ``pred_probs`` must be *out-of-sample* (e.g. cross-validated) class
        probabilities. The per-class threshold ``t_j`` is the mean predicted
        probability of class ``j`` over examples labelled ``j``. Example ``i``
        is counted in cell ``C[y_i, j]`` where ``j`` is the class with
        ``p_ij >= t_j`` (the overall argmax when several classes clear their
        threshold); examples with no class above
        threshold are not counted. With ``calibrate=True`` each row is rescaled
        to the observed count of its given label and rounded to integers
        preserving row totals (largest-remainder), so ``C.sum() == n``. This
        reproduces ``cleanlab.count.compute_confident_joint`` /
        ``calibrate_confident_joint``.

        Returns ``joint`` (K x K counts), ``thresholds``, ``latent`` (class
        index per example or -1), ``noise_matrix`` ``P(given=i | true=j)``,
        ``inverse_noise_matrix`` ``P(true=j | given=i)`` and
        ``noise_rate`` = estimated share of mislabelled examples.
        """
        y, P = DatasetAuditor._label_issue_inputs(labels, pred_probs)
        n, k = P.shape
        counts = np.bincount(y, minlength=k).astype(float)
        thresholds = np.full(k, np.nan)
        for j in range(k):
            if counts[j] > 0:
                thresholds[j] = float(P[y == j, j].mean())
        # classes never given as a label cannot be "confidently" assigned
        thr = np.where(np.isnan(thresholds), np.inf, thresholds)
        # small tolerance so p_ij == t_j (e.g. constant predictions) counts
        above = P >= thr[None, :] - 1e-6
        n_above = above.sum(axis=1)
        # one confident class -> that class; several -> the overall argmax
        latent = np.where(n_above > 1, P.argmax(axis=1), above.argmax(axis=1))
        latent[n_above == 0] = -1
        ok = latent >= 0
        # built as (true x given) and transposed, the same memory layout as
        # cleanlab's confusion_matrix(...).T, so float rounding ties in the
        # calibration below break identically
        joint_t = np.zeros((k, k), dtype=np.int64)
        np.add.at(joint_t, (latent[ok], y[ok]), 1)
        joint = joint_t.T
        # every class keeps at least one confidently-correct example
        np.fill_diagonal(joint, np.maximum(np.diag(joint), 1))
        raw = joint.astype(float)
        if calibrate:
            # diagonal >= 1, so every row sum is positive
            joint = (joint.T / joint.sum(axis=1) * counts).T
            joint = joint / joint.sum() * counts.sum()
            joint = np.vstack([DatasetAuditor._round_preserving_sum(r) for r in joint])
        joint = np.asarray(joint, dtype=float)
        col = joint.sum(axis=0)
        row = joint.sum(axis=1)
        noise = np.divide(joint, col[None, :], out=np.zeros_like(joint), where=col[None, :] > 0)
        inverse = np.divide(joint, row[:, None], out=np.zeros_like(joint), where=row[:, None] > 0)
        noise_rate = float(1.0 - np.trace(joint) / joint.sum()) if joint.sum() > 0 else 0.0
        return {
            "joint": joint,
            "raw_joint": raw,
            "thresholds": thresholds,
            "latent": latent,
            "noise_matrix": noise,
            "inverse_noise_matrix": inverse,
            "noise_rate": noise_rate,
        }

    @staticmethod
    def find_label_issues(
        labels: "Sequence[int] | np.ndarray",
        pred_probs: "np.ndarray",
        *,
        method: str = DEFAULT_LABEL_ISSUE_METHOD,
    ) -> np.ndarray:
        """Boolean mask of likely label errors via confident learning.

        ``method``:

        * ``"confident_joint"`` - off-diagonal examples of the confident joint
          (``latent != given``).
        * ``"prune_by_noise_rate"`` - for each off-diagonal cell ``(i, j)``,
          flag the ``C[i, j]`` examples labelled ``i`` with the largest
          margin ``p_ij - p_ii`` (cells may flag the same example).
        * ``"prune_by_class"`` - for each class ``i``, flag the
          ``n_i - round(C[i, i])`` examples labelled ``i`` with the lowest
          self-confidence ``p_ii``.
        * ``"both"`` - intersection of the two pruning rules.

        Examples whose predicted class (argmax) equals the given label are
        never flagged. With the same inputs the mask equals
        ``cleanlab.filter.find_label_issues(labels, pred_probs, filter_by=...)``
        (``"confident_joint"`` corresponds to ``"confident_learning"``).
        """
        if method not in LABEL_ISSUE_METHODS:
            raise ValueError(f"method must be one of {LABEL_ISSUE_METHODS}")
        y, P = DatasetAuditor._label_issue_inputs(labels, pred_probs)
        n, k = P.shape
        cj = DatasetAuditor.confident_joint(y, P, calibrate=True)
        # an example the model itself predicts as its given label is never
        # flagged (cleanlab's _reduce_issues)
        bumped = P.copy()
        bumped[np.arange(n), y] += 1e-6
        agrees = bumped.argmax(axis=1) == y
        if method == "confident_joint":
            latent = cj["latent"]
            return (latent >= 0) & (latent != y) & ~agrees
        joint = np.asarray(cj["joint"])
        self_conf = P[np.arange(n), y]

        # prune counts: transpose of the joint (rows = true, cols = given),
        # with every class keeping at least one example (cleanlab's
        # _keep_at_least_n_per_class with n=1)
        prune = joint.T.copy()
        diag = np.diag(prune).copy()
        new_diag = np.maximum(diag, 1.0)
        per_col = np.maximum(np.count_nonzero(prune, axis=0) - 1.0, 1.0)
        prune = prune - (new_diag - diag)[None, :] / per_col[None, :]
        prune[prune < 0] = 0.0
        np.fill_diagonal(prune, new_diag)
        prune = np.vstack([DatasetAuditor._round_preserving_sum(r) for r in prune])

        def by_noise_rate() -> np.ndarray:
            mask = np.zeros(n, dtype=bool)
            for i in range(k):
                idx = np.where(y == i)[0]
                if len(idx) <= 1:
                    continue
                for j in range(k):
                    m = int(prune[j, i])
                    if j == i or m <= 0:
                        continue
                    margin = P[idx, j] - P[idx, i]
                    mask[idx[np.argsort(-margin, kind="stable")[:m]]] = True
            return mask

        def by_class() -> np.ndarray:
            mask = np.zeros(n, dtype=bool)
            for i in range(k):
                idx = np.where(y == i)[0]
                if len(idx) <= 1:
                    continue
                m = len(idx) - int(prune[i, i])
                if m <= 0:
                    continue
                order = np.argsort(self_conf[idx], kind="stable")
                mask[idx[order[:m]]] = True
            return mask

        if method == "prune_by_noise_rate":
            return by_noise_rate() & ~agrees
        if method == "prune_by_class":
            return by_class() & ~agrees
        return by_noise_rate() & by_class() & ~agrees

    def label_issues_report(
        self,
        data: pd.DataFrame,
        label_column: str,
        pred_probs: "np.ndarray | pd.DataFrame",
        *,
        classes: Sequence[object] | None = None,
        method: str = DEFAULT_LABEL_ISSUE_METHOD,
        top: int = 20,
    ) -> dict[str, object]:
        """Find rows whose label is likely wrong using confident learning.

        ``pred_probs`` holds out-of-sample class probabilities, one row per row
        of ``data``. When it is a DataFrame its column names are the class
        values; otherwise ``classes`` gives the column order (default: sorted
        unique labels). Returns the estimated noise rate, calibrated confident
        joint, per-class thresholds and the ``top`` issues ranked by
        normalized margin ``p_given - max_{j != given} p_j`` (most suspicious
        first), each with a suggested label.
        """
        if label_column not in data.columns:
            raise ValueError(f"label column {label_column!r} not found")
        if not isinstance(top, int) or isinstance(top, bool) or top <= 0:
            raise ValueError("top must be a positive integer")
        if isinstance(pred_probs, pd.DataFrame):
            if classes is not None and list(map(str, classes)) != list(map(str, pred_probs.columns)):
                raise ValueError("classes must match pred_probs columns")
            class_list = list(pred_probs.columns)
            P = pred_probs.to_numpy(dtype=float)
        else:
            P = np.asarray(pred_probs, dtype=float)
            if classes is None:
                class_list = sorted(pd.unique(data[label_column].dropna()), key=lambda v: (str(type(v)), v))
            else:
                class_list = list(classes)
        if P.ndim != 2 or P.shape[0] != len(data):
            raise ValueError("pred_probs must have one row per data row")
        if P.shape[1] != len(class_list):
            raise ValueError("pred_probs must have one column per class")
        if data[label_column].isna().any():
            raise ValueError("label column contains missing values")
        lookup = {str(c): i for i, c in enumerate(class_list)}
        raw_labels = data[label_column].tolist()
        unknown = sorted({str(v) for v in raw_labels if str(v) not in lookup})
        if unknown:
            raise ValueError(f"labels not among classes: {unknown[:5]}")
        y = np.array([lookup[str(v)] for v in raw_labels], dtype=int)
        y, Pn = self._label_issue_inputs(y, P)
        cj = self.confident_joint(y, Pn)
        mask = self.find_label_issues(y, Pn, method=method)
        n = len(y)
        self_conf = Pn[np.arange(n), y]
        others = Pn.copy()
        others[np.arange(n), y] = -np.inf
        best_other = others.argmax(axis=1)
        margin = self_conf - others[np.arange(n), best_other]
        issue_idx = np.where(mask)[0]
        issue_idx = issue_idx[np.argsort(margin[issue_idx], kind="stable")]
        index = list(data.index)

        def plain(v: object) -> object:
            return v.item() if hasattr(v, "item") else v

        issues = [
            {
                "index": plain(index[i]),
                "given_label": plain(class_list[y[i]]),
                "suggested_label": plain(class_list[best_other[i]]),
                "self_confidence": round(float(self_conf[i]), 6),
                "normalized_margin": round(float(margin[i]), 6),
            }
            for i in issue_idx[:top]
        ]
        joint = np.asarray(cj["joint"])
        per_class = [
            {
                "label": plain(c),
                "n": int((y == i).sum()),
                "threshold": None if np.isnan(cj["thresholds"][i]) else round(float(cj["thresholds"][i]), 6),
                "n_issues": int(mask[y == i].sum()),
                "estimated_noise": round(float(1.0 - joint[i, i] / joint[i].sum()), 6) if joint[i].sum() > 0 else 0.0,
            }
            for i, c in enumerate(class_list)
        ]
        return {
            "n_rows": n,
            "classes": [plain(c) for c in class_list],
            "method": method,
            "noise_rate": round(float(cj["noise_rate"]), 6),
            "n_issues": int(mask.sum()),
            "issue_share": round(float(mask.mean()), 6),
            "confident_joint": [[round(float(v), 4) for v in row] for row in joint],
            "per_class": per_class,
            "issues": issues,
        }

    @staticmethod
    def t_closeness_distance(
        class_distribution: "Sequence[float] | np.ndarray",
        overall_distribution: "Sequence[float] | np.ndarray",
        *,
        ordered: bool = False,
    ) -> float:
        """Earth Mover's Distance used by t-closeness (Li, Li & Venkatasubramanian 2007).

        Both inputs are probability vectors over the same support. With
        ``ordered=True`` (numeric sensitive values sorted ascending) the
        ordered-distance EMD is ``sum_i |sum_{j<=i} (p_j - q_j)| / (m - 1)``;
        otherwise every pair of categories is at distance 1 and the EMD is the
        total variation distance ``0.5 * sum_i |p_i - q_i|``. Result is in
        ``[0, 1]``.
        """
        p = np.asarray(class_distribution, dtype=float).ravel()
        q = np.asarray(overall_distribution, dtype=float).ravel()
        if p.shape != q.shape:
            raise ValueError("distributions must have the same length")
        if p.size == 0:
            raise ValueError("distributions must not be empty")
        if (p < 0).any() or (q < 0).any():
            raise ValueError("distributions must be non-negative")
        ps, qs = p.sum(), q.sum()
        if ps <= 0 or qs <= 0:
            raise ValueError("distributions must have positive mass")
        p, q = p / ps, q / qs
        if not ordered:
            return float(0.5 * np.abs(p - q).sum())
        m = p.size
        if m == 1:
            return 0.0
        return float(np.abs(np.cumsum(p - q)).sum() / (m - 1))

    def privacy_risk_report(
        self,
        data: pd.DataFrame,
        quasi_identifiers: Sequence[str],
        *,
        sensitive: "str | Sequence[str] | None" = None,
        k: int = DEFAULT_PRIVACY_K,
        l: float = DEFAULT_PRIVACY_L,
        t: float = DEFAULT_PRIVACY_T,
        top: int = 10,
    ) -> dict[str, object]:
        """Re-identification audit: k-anonymity, l-diversity and t-closeness.

        Rows sharing the same quasi-identifier values (``age``, ``zip``,
        ``sex`` ...) form an equivalence class; a linking attacker who knows a
        person's quasi-identifiers can narrow them down to that class.

        * **k-anonymity** (Sweeney 2002) is the smallest class size. Rows in
          classes smaller than ``k`` are reported as violating, and the
          prosecutor re-identification risk is ``1 / class size`` (max and
          record-average ``n_classes / n_rows``).
        * **distinct l-diversity** (Machanavajjhala et al. 2007) is the
          smallest number of distinct sensitive values in a class;
          **entropy l-diversity** is ``exp(min_class H(sensitive | class))``
          (natural log), so ``entropy_l >= l`` iff every class has entropy at
          least ``log(l)``.
        * **t-closeness** (Li et al. 2007) is the largest Earth Mover's
          Distance between a class's sensitive distribution and the whole
          table's; numeric attributes use the ordered distance, others the
          equal distance (see :meth:`t_closeness_distance`).

        Missing quasi-identifier values form their own group value; missing
        sensitive values are ignored for l-diversity and t-closeness.
        ``classes`` lists the ``top`` riskiest classes (smallest first).
        """
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer")
        if not isinstance(top, int) or isinstance(top, bool) or top < 0:
            raise ValueError("top must be a non-negative integer")
        if isinstance(l, bool) or not isinstance(l, (int, float)) or not l >= 1:
            raise ValueError("l must be a number >= 1")
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not 0.0 <= float(t) <= 1.0:
            raise ValueError("t must be a number between 0 and 1")
        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        if isinstance(quasi_identifiers, str):
            quasi_identifiers = [quasi_identifiers]
        qi = list(quasi_identifiers)
        if not qi:
            raise ValueError("at least one quasi-identifier is required")
        if sensitive is None:
            sens: list[str] = []
        elif isinstance(sensitive, str):
            sens = [sensitive]
        else:
            sens = list(sensitive)
        unknown = [c for c in qi + sens if c not in frame.columns]
        if unknown:
            raise ValueError(f"unknown columns: {unknown}")
        overlap = sorted(set(qi) & set(sens), key=str)
        if overlap:
            raise ValueError(f"columns cannot be both quasi-identifier and sensitive: {overlap}")
        n = len(frame)
        if n == 0:
            raise ValueError("data must contain at least one row")

        codes = frame.groupby(qi, sort=False, dropna=False).ngroup().to_numpy()
        sizes = np.bincount(codes)
        n_classes = int(sizes.size)
        k_anon = int(sizes.min())
        violating = sizes < k

        def plain(v: object) -> object:
            if v is None or (isinstance(v, float) and v != v):
                return None
            try:
                if pd.isna(v):
                    return None
            except (TypeError, ValueError):
                pass
            return v.item() if hasattr(v, "item") else v

        first_row = np.zeros(n_classes, dtype=int)
        seen = np.zeros(n_classes, dtype=bool)
        for i, c in enumerate(codes):
            if not seen[c]:
                seen[c] = True
                first_row[c] = i

        per_class_sens: dict[str, dict[str, np.ndarray]] = {}
        sensitive_rows: list[dict[str, object]] = []
        for column in sens:
            series = frame[column]
            numeric = bool(
                pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
            )
            mask = series.notna().to_numpy()
            values = series.to_numpy()[mask]
            cls = codes[mask]
            distinct = np.zeros(n_classes)
            entropy_l = np.zeros(n_classes)
            tdist = np.full(n_classes, np.nan)
            if values.size:
                if numeric:
                    support, v_codes = np.unique(values.astype(float), return_inverse=True)
                else:
                    v_codes, support = pd.factorize(pd.Series(values), sort=False)
                    v_codes = np.asarray(v_codes)
                m = len(support)
                table = np.zeros((n_classes, m))
                np.add.at(table, (cls, v_codes), 1.0)
                overall = table.sum(axis=0)
                for c in range(n_classes):
                    row = table[c]
                    tot = row.sum()
                    if tot <= 0:
                        continue
                    distinct[c] = float((row > 0).sum())
                    pr = row[row > 0] / tot
                    entropy_l[c] = float(np.exp(-(pr * np.log(pr)).sum()))
                    tdist[c] = DatasetAuditor.t_closeness_distance(row, overall, ordered=numeric)
            per_class_sens[column] = {"distinct": distinct, "entropy": entropy_l, "t": tdist}
            observed = ~np.isnan(tdist)
            t_max = float(np.nanmax(tdist)) if observed.any() else float("nan")
            sensitive_rows.append(
                {
                    "attribute": str(column),
                    "kind": "numeric" if numeric else "categorical",
                    "distinct_l": int(distinct.min()),
                    "entropy_l": round(float(entropy_l.min()), 6),
                    "t_closeness": round(t_max, 6) if t_max == t_max else None,
                    "classes_violating_l": int((distinct < float(l)).sum()),
                    "classes_violating_entropy_l": int((entropy_l < float(l) - 1e-12).sum()),
                    "classes_violating_t": int((tdist[observed] > float(t) + 1e-12).sum()),
                    "satisfies_l": bool(distinct.min() >= float(l)),
                    "satisfies_entropy_l": bool(entropy_l.min() >= float(l) - 1e-12),
                    "satisfies_t": bool(t_max == t_max and t_max <= float(t) + 1e-12),
                }
            )

        order = np.lexsort((np.arange(n_classes), sizes))
        classes: list[dict[str, object]] = []
        for c in order[:top]:
            entry: dict[str, object] = {
                "quasi_identifiers": {
                    str(col): plain(frame[col].iloc[first_row[c]]) for col in qi
                },
                "size": int(sizes[c]),
                "risk": round(1.0 / float(sizes[c]), 6),
                "violates_k": bool(violating[c]),
            }
            for column in sens:
                info = per_class_sens[column]
                tv = info["t"][c]
                entry[str(column)] = {
                    "distinct_l": int(info["distinct"][c]),
                    "entropy_l": round(float(info["entropy"][c]), 6),
                    "t": None if tv != tv else round(float(tv), 6),
                }
            classes.append(entry)

        satisfies_k = bool(k_anon >= k)
        satisfies_all = satisfies_k and all(
            r["satisfies_l"] and r["satisfies_entropy_l"] and r["satisfies_t"] for r in sensitive_rows
        )
        n_violating_rows = int(sizes[violating].sum())
        return {
            "n_rows": int(n),
            "quasi_identifiers": [str(c) for c in qi],
            "k": int(k),
            "l": float(l),
            "t": float(t),
            "n_classes": n_classes,
            "k_anonymity": k_anon,
            "satisfies_k": satisfies_k,
            "n_violating_classes": int(violating.sum()),
            "n_violating_rows": n_violating_rows,
            "violating_share": round(n_violating_rows / n, 6),
            "n_unique_rows": int((sizes == 1).sum()),
            "unique_share": round(float((sizes == 1).sum()) / n, 6),
            "prosecutor_risk_max": round(1.0 / k_anon, 6),
            "prosecutor_risk_mean": round(n_classes / n, 6),
            "sensitive": sensitive_rows,
            "satisfies_all": satisfies_all,
            "classes": classes,
        }

    # ------------------------------------------------------------------
    # Adversarial validation (domain classifier between two datasets)
    # ------------------------------------------------------------------
    @staticmethod
    def rank_auc(labels: "Sequence[int] | np.ndarray", scores: "Sequence[float] | np.ndarray") -> float:
        """ROC AUC via the Mann-Whitney U statistic (ties count one half)."""
        y = np.asarray(labels).astype(bool).ravel()
        s = np.asarray(scores, dtype=float).ravel()
        if y.shape != s.shape:
            raise ValueError("labels and scores must have the same length")
        n_pos = int(y.sum())
        n_neg = int(y.size - n_pos)
        if n_pos == 0 or n_neg == 0:
            raise ValueError("AUC needs both positive and negative labels")
        ranks = pd.Series(s).rank(method="average").to_numpy()
        u = ranks[y].sum() - n_pos * (n_pos + 1) / 2.0
        return float(u / (n_pos * n_neg))

    @staticmethod
    def _adversarial_design(
        pooled: pd.DataFrame, columns: Sequence[str], max_levels: int
    ) -> tuple[np.ndarray, list[str], list[int]]:
        """Standardised numeric + one-hot categorical design; the list names each feature's source column."""
        blocks: list[np.ndarray] = []
        owners: list[str] = []
        numeric_idx: list[int] = []
        for col in columns:
            series = pooled[col]
            if pd.api.types.is_bool_dtype(series):
                series = series.astype("object")
            if pd.api.types.is_datetime64_any_dtype(series):
                stamps = series
                if getattr(stamps.dt, "tz", None) is not None:
                    stamps = stamps.dt.tz_convert("UTC").dt.tz_localize(None)
                seconds = (stamps - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
                series = seconds.astype(float)
            if pd.api.types.is_numeric_dtype(series):
                values = series.to_numpy(dtype=float)
                missing = ~np.isfinite(values)
                if missing.all():
                    continue
                fill = float(np.nanmedian(np.where(missing, np.nan, values)))
                values = np.where(missing, fill, values)
                std = values.std()
                if std > 0:
                    numeric_idx.append(len(blocks))
                    blocks.append(((values - values.mean()) / std)[:, None])
                    owners.append(str(col))
                if missing.any() and not missing.all():
                    ind = missing.astype(float)
                    blocks.append(((ind - ind.mean()) / ind.std())[:, None])
                    owners.append(str(col))
                continue
            text = series.astype("object").where(series.notna(), "<missing>").astype(str)
            counts = text.value_counts()
            if counts.size < 2:
                continue
            levels = list(counts.index[:max_levels])
            cols = [(text == lvl).to_numpy(dtype=float) for lvl in levels]
            if counts.size > max_levels:
                cols.append((~text.isin(levels)).to_numpy(dtype=float))
            for c in cols:
                sd = c.std()
                if sd > 0:
                    blocks.append(((c - c.mean()) / sd)[:, None])
                    owners.append(str(col))
        if not blocks:
            return np.zeros((len(pooled), 0)), [], []
        return np.hstack(blocks), owners, numeric_idx

    @staticmethod
    def _fit_logistic(X: np.ndarray, y: np.ndarray, l2: float, max_iter: int = 50) -> np.ndarray:
        """L2-penalised logistic regression by Newton-Raphson; returns [intercept, coef...]."""
        n, d = X.shape
        Xb = np.hstack([np.ones((n, 1)), X])
        w = np.zeros(d + 1)
        penalty = np.full(d + 1, float(l2))
        penalty[0] = 0.0
        for _ in range(max_iter):
            z = np.clip(Xb @ w, -35.0, 35.0)
            p = 1.0 / (1.0 + np.exp(-z))
            grad = Xb.T @ (p - y) + penalty * w
            hess = (Xb * (p * (1.0 - p))[:, None]).T @ Xb + np.diag(penalty + 1e-9)
            step = np.linalg.solve(hess, grad)
            w -= step
            if np.max(np.abs(step)) < 1e-8:
                break
        return w

    @staticmethod
    def _oof_scores(X: np.ndarray, y: np.ndarray, folds: int, l2: float, rng: np.random.Generator) -> np.ndarray:
        """Stratified out-of-fold P(current) for every pooled row."""
        fold_of = np.empty(y.size, dtype=int)
        for cls in (0, 1):
            idx = np.flatnonzero(y == cls)
            idx = idx[rng.permutation(idx.size)]
            fold_of[idx] = np.arange(idx.size) % folds
        scores = np.empty(y.size)
        for f in range(folds):
            test = fold_of == f
            w = DatasetAuditor._fit_logistic(X[~test], y[~test], l2)
            z = np.clip(w[0] + X[test] @ w[1:], -35.0, 35.0)
            scores[test] = 1.0 / (1.0 + np.exp(-z))
        return scores

    def adversarial_validation(
        self,
        data: pd.DataFrame,
        reference: pd.DataFrame,
        *,
        columns: Sequence[str] | None = None,
        exclude: Sequence[str] | None = None,
        folds: int = 5,
        l2: float = 1.0,
        max_levels: int = DEFAULT_ADVERSARIAL_MAX_LEVELS,
        interactions: bool = False,
        auc_threshold: float = DEFAULT_ADVERSARIAL_AUC_THRESHOLD,
        n_permutations: int = 0,
        top: int = 10,
        seed: int = 0,
    ) -> dict[str, object]:
        """Can a classifier tell ``data`` (current) rows from ``reference`` rows?

        Adversarial validation trains a *domain classifier* on the pooled
        rows, labelled 1 for ``data`` and 0 for ``reference``. Per-column
        drift tests look at one marginal at a time; the classifier looks at
        all columns jointly. It is an L2-penalised logistic regression on
        standardised numeric columns (median-imputed plus a missing
        indicator), one-hot categorical levels (top ``max_levels`` plus
        "other") and datetimes as numbers. A linear model only sees shifts in
        location; ``interactions=True`` adds squares and pairwise products of
        the numeric columns so changes in spread and correlation are caught
        too (a product's coefficient counts half towards each column's
        ``importance``).

        Returns a dict with:

        * ``auc`` - stratified ``folds``-fold out-of-fold ROC AUC. About 0.5
          means the datasets are exchangeable; 1.0 means perfectly separable.
          ``drifted`` is ``auc >= auc_threshold``.
        * ``p_value`` - with ``n_permutations > 0``, the permutation p-value
          ``(1 + #{AUC_perm >= AUC}) / (1 + B)`` from shuffling domain labels.
        * ``columns`` - for every used column, its ``solo_auc`` (the same
          classifier on that column alone, with its square under
          ``interactions``) and ``importance`` (sum of
          absolute standardised coefficients in the full model), sorted by
          ``solo_auc``. A column with ``solo_auc`` near 1 (an id, a
          timestamp) leaks the split by itself.
        * ``reference_most_like_current`` - indices of the ``top`` reference
          rows with the highest out-of-fold P(current); a common way to build
          a validation set that resembles the test set.
        """
        if not isinstance(folds, (int, np.integer)) or folds < 2:
            raise ValueError("folds must be an integer >= 2")
        if l2 < 0:
            raise ValueError("l2 must be non-negative")
        if max_levels < 1:
            raise ValueError("max_levels must be >= 1")
        if n_permutations < 0:
            raise ValueError("n_permutations must be >= 0")
        if len(data) < folds or len(reference) < folds:
            raise ValueError(f"each dataset needs at least {folds} rows (one per fold)")
        shared = [c for c in data.columns if c in set(reference.columns)]
        if columns is not None:
            missing = [c for c in columns if c not in shared]
            if missing:
                raise ValueError(f"columns not present in both datasets: {missing}")
            shared = [c for c in shared if c in set(columns)]
        if exclude:
            shared = [c for c in shared if c not in set(exclude)]
        if not shared:
            raise ValueError("no shared columns to compare")
        def _naive(frame: pd.DataFrame) -> pd.DataFrame:
            # Mixed tz-aware / naive datetimes would concatenate to object.
            frame = frame[shared].reset_index(drop=True)
            for col in shared:
                if isinstance(frame[col].dtype, pd.DatetimeTZDtype):
                    frame[col] = frame[col].dt.tz_convert("UTC").dt.tz_localize(None)
            return frame

        pooled = pd.concat([_naive(data), _naive(reference)], ignore_index=True)
        y = np.r_[np.ones(len(data)), np.zeros(len(reference))]
        X, owners, numeric_idx = self._adversarial_design(pooled, shared, max_levels)
        if X.shape[1] == 0:
            raise ValueError("no informative (non-constant) columns to compare")
        used = list(dict.fromkeys(owners))
        groups: list[tuple[str, ...]] = [(o,) for o in owners]
        if interactions and numeric_idx:
            extra = []
            for a_pos, a in enumerate(numeric_idx):
                for b in numeric_idx[a_pos:]:
                    prod = X[:, a] * X[:, b]
                    sd = prod.std()
                    if sd > 0:
                        extra.append(((prod - prod.mean()) / sd)[:, None])
                        groups.append((owners[a],) if a == b else (owners[a], owners[b]))
            if extra:
                X = np.hstack([X] + extra)
        rng = np.random.default_rng(seed)
        oof = self._oof_scores(X, y, folds, l2, rng)
        auc = self.rank_auc(y, oof)

        p_value = None
        if n_permutations:
            exceed = 0
            for _ in range(int(n_permutations)):
                yp = rng.permutation(y)
                if self.rank_auc(yp, self._oof_scores(X, yp, folds, l2, rng)) >= auc:
                    exceed += 1
            p_value = (1 + exceed) / (1 + int(n_permutations))

        w = self._fit_logistic(X, y, l2)
        per_column = []
        coef = np.abs(w[1:])
        for col in used:
            solo_mask = np.array([g == (col,) for g in groups])
            share = np.array([g.count(col) / len(g) for g in groups])
            solo = self._oof_scores(X[:, solo_mask], y, folds, l2, np.random.default_rng(seed))
            per_column.append(
                {
                    "column": col,
                    "n_features": int(solo_mask.sum()),
                    "solo_auc": round(self.rank_auc(y, solo), 6),
                    "importance": round(float((coef * share).sum()), 6),
                }
            )
        per_column.sort(key=lambda r: (-r["solo_auc"], -r["importance"], r["column"]))
        ignored = [str(c) for c in shared if str(c) not in set(used)]

        ref_scores = oof[len(data):]
        order = np.argsort(-ref_scores, kind="stable")[: max(int(top), 0)]
        ref_index = reference.index.to_numpy()
        most_like = [
            {"index": ref_index[i].item() if hasattr(ref_index[i], "item") else ref_index[i],
             "p_current": round(float(ref_scores[i]), 6)}
            for i in order
        ]
        return {
            "n_current": int(len(data)),
            "n_reference": int(len(reference)),
            "n_features": int(X.shape[1]),
            "interactions": bool(interactions),
            "folds": int(folds),
            "auc": round(auc, 6),
            "auc_threshold": float(auc_threshold),
            "drifted": bool(auc >= auc_threshold),
            "p_value": None if p_value is None else round(float(p_value), 6),
            "n_permutations": int(n_permutations),
            "columns": per_column,
            "ignored_columns": ignored,
            "reference_most_like_current": most_like,
        }

    # ------------------------------------------------------------------
    # Near-duplicate rows (MinHash + LSH)
    # ------------------------------------------------------------------
    @staticmethod
    def lsh_parameters(
        threshold: float, num_perm: int, false_negative_weight: float = 0.5
    ) -> tuple[int, int]:
        """Choose ``(bands, rows_per_band)`` for a MinHash LSH index.

        A pair with Jaccard ``s`` becomes a candidate with probability
        ``1 - (1 - s**r)**b``. Following the usual recipe (as in
        ``datasketch``), the pair ``b * r <= num_perm`` that minimises the
        integrated false-positive area below ``threshold`` plus the
        false-negative area above it is returned.  ``false_negative_weight``
        (in ``[0, 1]``) weights the false-negative area and ``1 - weight`` the
        false-positive area; candidates are later verified with exact Jaccard,
        so :meth:`near_duplicates_report` favours recall (weight 0.9).
        """
        if not 0.0 <= float(false_negative_weight) <= 1.0:
            raise ValueError("false_negative_weight must lie in [0, 1]")
        w = float(false_negative_weight)
        if not 0.0 < float(threshold) < 1.0:
            raise ValueError("threshold must lie strictly between 0 and 1")
        if not isinstance(num_perm, int) or isinstance(num_perm, bool) or num_perm < 2:
            raise ValueError("num_perm must be an integer >= 2")

        def area(f, lo, hi, n=200):
            xs = np.linspace(lo, hi, n + 1)
            ys = f(xs)
            return float(np.sum((ys[1:] + ys[:-1]) * 0.5 * np.diff(xs)))

        best: tuple[float, int, int] | None = None
        for b in range(1, num_perm + 1):
            for r in range(1, num_perm // b + 1):
                fp = area(lambda x: 1.0 - (1.0 - x ** r) ** b, 0.0, threshold)
                fn = area(lambda x: (1.0 - x ** r) ** b, threshold, 1.0)
                err = (1.0 - w) * fp + w * fn
                if best is None or err < best[0] - 1e-15:
                    best = (err, b, r)
        assert best is not None
        return best[1], best[2]

    @staticmethod
    def _row_token_sets(
        frame: pd.DataFrame,
        columns: list,
        text_columns: list,
        shingle_size: int,
    ) -> list[frozenset]:
        """Token set per row: ``col=value`` fields plus character shingles of text columns."""
        text = set(text_columns)
        per_col: list[list[set]] = []
        for col in columns:
            series = frame[col]
            missing = series.isna().to_numpy()
            values = series.astype(str).str.strip().str.lower().to_numpy()
            name = str(col)
            out: list[set] = []
            for v, miss in zip(values, missing):
                if miss:
                    out.append(set())
                elif col in text:
                    norm = " ".join(v.split())
                    if len(norm) <= shingle_size:
                        out.append({f"{name}~{norm}"})
                    else:
                        out.append({f"{name}~{norm[i:i + shingle_size]}" for i in range(len(norm) - shingle_size + 1)})
                else:
                    out.append({f"{name}={v}"})
            per_col.append(out)
        return [frozenset().union(*(c[i] for c in per_col)) for i in range(len(frame))]

    @staticmethod
    def minhash_signatures(token_sets: "Sequence[Iterable[str]]", num_perm: int = DEFAULT_NEAR_DUPLICATE_NUM_PERM,
                           seed: int = 0) -> np.ndarray:
        """MinHash signatures, shape ``(n_sets, num_perm)`` (``uint64``).

        Tokens are hashed with ``blake2b`` (stable across processes), reduced
        modulo the Mersenne prime ``p = 2**31 - 1``, and permuted by
        ``h_k(x) = (a_k x + b_k) mod p`` with ``1 <= a_k < p`` and ``0 <= b_k < p``. For two
        sets, the share of equal signature entries is an unbiased estimate of
        their Jaccard similarity. Empty sets get the all-max signature.
        """
        import hashlib

        if not isinstance(num_perm, int) or isinstance(num_perm, bool) or num_perm < 1:
            raise ValueError("num_perm must be a positive integer")
        rng = np.random.default_rng(seed)
        a = rng.integers(1, _MINHASH_PRIME, size=num_perm, dtype=np.uint64)
        b = rng.integers(0, _MINHASH_PRIME, size=num_perm, dtype=np.uint64)
        prime = np.uint64(_MINHASH_PRIME)
        sets = list(token_sets)
        sig = np.full((len(sets), num_perm), np.iinfo(np.uint64).max, dtype=np.uint64)
        cache: dict[str, int] = {}
        for i, tokens in enumerate(sets):
            hv = []
            for t in tokens:
                h = cache.get(t)
                if h is None:
                    h = int.from_bytes(hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest(), "little") % _MINHASH_PRIME
                    cache[t] = h
                hv.append(h)
            if not hv:
                continue
            x = np.asarray(hv, dtype=np.uint64)
            sig[i] = ((x[:, None] * a[None, :] + b[None, :]) % prime).min(axis=0)
        return sig

    def near_duplicates_report(
        self,
        data: pd.DataFrame,
        *,
        columns: "Sequence[str] | None" = None,
        text_columns: "Sequence[str] | None" = None,
        threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
        num_perm: int = DEFAULT_NEAR_DUPLICATE_NUM_PERM,
        shingle_size: int = 4,
        method: str = "lsh",
        seed: int = 0,
        top: int = 20,
    ) -> dict[str, object]:
        """Find near-duplicate rows by Jaccard similarity of their tokens.

        ``row_duplicates_report`` only catches rows that are identical in every
        column. Records that differ by a typo, a reformatted field or one
        changed value slip through, inflate the data and leak between
        train/test splits. Here every row becomes a token set:
        ``column=value`` for ordinary columns, and character
        ``shingle_size``-grams for free-text columns (``text_columns``,
        default: object columns whose median length is at least 20 and that
        contain spaces). Two rows are near-duplicates when the Jaccard
        similarity of their sets is at least ``threshold``.

        ``method="lsh"`` (default) builds MinHash signatures and a banded LSH
        index (:meth:`lsh_parameters` picks the band layout) to propose
        candidate pairs in roughly linear time. Every candidate is then
        verified with the **exact** Jaccard similarity, so reported pairs
        have no false positives. ``method="exact"`` compares all pairs
        instead (quadratic, for small tables or validation). Rows with
        identical token sets are collapsed before indexing, so large
        exact-duplicate groups do not blow up the candidate count. Verified
        pairs are merged into clusters with union-find.

        Returns counts, the LSH layout, the ``top`` most similar ``pairs``
        (with the columns that differ) and the ``top`` largest ``clusters``.
        """
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0.0 < float(threshold) < 1.0:
            raise ValueError("threshold must lie strictly between 0 and 1")
        if method not in ("lsh", "exact"):
            raise ValueError("method must be 'lsh' or 'exact'")
        if not isinstance(shingle_size, int) or isinstance(shingle_size, bool) or shingle_size < 1:
            raise ValueError("shingle_size must be a positive integer")
        if not isinstance(top, int) or isinstance(top, bool) or top < 0:
            raise ValueError("top must be a non-negative integer")
        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        cols = list(frame.columns) if columns is None else list(columns)
        if not cols:
            raise ValueError("at least one column is required")
        unknown = [c for c in cols if c not in frame.columns]
        if unknown:
            raise ValueError(f"unknown columns: {unknown}")
        if text_columns is None:
            texts = []
            for c in cols:
                ser = frame[c]
                if ser.dtype == object or pd.api.types.is_string_dtype(ser.dtype):
                    strs = ser.dropna().astype(str)
                    if len(strs) and strs.str.len().median() >= 20 and strs.str.contains(" ").mean() >= 0.5:
                        texts.append(c)
        else:
            texts = list(text_columns)
            bad = [c for c in texts if c not in cols]
            if bad:
                raise ValueError(f"text_columns must be among the audited columns: {bad}")
        n = len(frame)
        sets = self._row_token_sets(frame, cols, texts, shingle_size)

        # collapse identical token sets
        rep_of: dict[frozenset, int] = {}
        groups: list[list[int]] = []
        for i, s_ in enumerate(sets):
            g = rep_of.get(s_)
            if g is None:
                rep_of[s_] = len(groups)
                groups.append([i])
            else:
                groups[g].append(i)
        uniq = [sets[g[0]] for g in groups]
        m = len(uniq)

        candidates: set[tuple[int, int]] = set()
        bands = rows = None
        if method == "exact":
            candidates = {(i, j) for i in range(m) for j in range(i + 1, m)}
        else:
            bands, rows = self.lsh_parameters(float(threshold), int(num_perm), false_negative_weight=0.9)
            sig = self.minhash_signatures(uniq, num_perm, seed)
            for band in range(bands):
                buckets: dict[bytes, list[int]] = {}
                block = np.ascontiguousarray(sig[:, band * rows:(band + 1) * rows])
                for i in range(m):
                    if not uniq[i]:
                        continue
                    buckets.setdefault(block[i].tobytes(), []).append(i)
                for members in buckets.values():
                    if len(members) > 1:
                        for x in range(len(members)):
                            for y in range(x + 1, len(members)):
                                candidates.add((members[x], members[y]))

        parent = list(range(m))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        verified: list[tuple[int, int, float]] = []
        for i, j in candidates:
            a_, b_ = uniq[i], uniq[j]
            if not a_ or not b_:
                continue
            inter = len(a_ & b_)
            jac = inter / (len(a_) + len(b_) - inter)
            if jac >= threshold:
                verified.append((i, j, jac))
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj

        index = frame.index.to_numpy()

        def label(pos: int) -> object:
            v = index[pos]
            return v.item() if hasattr(v, "item") else v

        def differing(p: int, q: int) -> list[str]:
            out = []
            for c in cols:
                x, y = frame[c].iloc[p], frame[c].iloc[q]
                if pd.isna(x) and pd.isna(y):
                    continue
                if pd.isna(x) or pd.isna(y) or str(x).strip().lower() != str(y).strip().lower():
                    out.append(str(c))
            return out

        verified.sort(key=lambda t: (-t[2], groups[t[0]][0], groups[t[1]][0]))
        pairs = [
            {
                "left": label(groups[i][0]),
                "right": label(groups[j][0]),
                "jaccard": round(float(jac), 6),
                "differing_columns": differing(groups[i][0], groups[j][0]),
            }
            for i, j, jac in verified[:top]
        ]
        clusters_map: dict[int, list[int]] = {}
        for i, j, _ in verified:
            for u in (i, j):
                clusters_map.setdefault(find(u), [])
        for u in range(m):
            r = find(u)
            if r in clusters_map:
                clusters_map[r].append(u)
        clusters = []
        for members in clusters_map.values():
            rows_ = sorted(p for u in members for p in groups[u])
            clusters.append({"indices": [label(p) for p in rows_], "size": len(rows_), "n_distinct": len(members)})
        clusters.sort(key=lambda c: (-int(c["size"]), str(c["indices"][0])))
        n_in = int(sum(c["size"] for c in clusters))
        return {
            "n_rows": int(n),
            "n_distinct_rows": int(m),
            "columns": [str(c) for c in cols],
            "text_columns": [str(c) for c in texts],
            "threshold": float(threshold),
            "method": method,
            "num_perm": int(num_perm) if method == "lsh" else None,
            "bands": bands,
            "rows_per_band": rows,
            "n_candidate_pairs": int(len(candidates)),
            "n_near_duplicate_pairs": int(len(verified)),
            "n_clusters": int(len(clusters)),
            "n_rows_in_clusters": n_in,
            "near_duplicate_share": round(n_in / n, 6) if n else 0.0,
            "pairs": pairs,
            "clusters": clusters[:top],
        }
