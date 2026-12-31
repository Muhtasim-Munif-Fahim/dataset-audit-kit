"""Command-line entry point for dataset-audit-kit."""

from __future__ import annotations

import argparse
import math
import sys

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Sequence

from .core import (
    DEFAULT_ADVERSARIAL_AUC_THRESHOLD,
    DEFAULT_ADVERSARIAL_MAX_LEVELS,
    DEFAULT_ASSOCIATION_MAX_LEVELS,
    DEFAULT_CRAMERS_V_THRESHOLD,
    DEFAULT_FD_MAX_DETERMINANT_RATIO,
    DEFAULT_FD_MAX_G3,
    DEFAULT_LABEL_LEAKAGE_THRESHOLD,
    DEFAULT_MCAR_ALPHA,
    DEFAULT_NEAR_DUPLICATE_NUM_PERM,
    DEFAULT_NEAR_DUPLICATE_THRESHOLD,
    DEFAULT_PRIVACY_K,
    DEFAULT_PRIVACY_L,
    DEFAULT_PRIVACY_T,
    DEFAULT_LABEL_ISSUE_METHOD,
    LABEL_ISSUE_METHODS,
    DEFAULT_TARGET_ENCODING_LEAKAGE_THRESHOLD,
    DEFAULT_VIF_THRESHOLD,
    AuditReport,
    DatasetAuditor,
    ValidationRules,
    _format_stat,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dataset-audit-kit")
    parser.add_argument(
        "--version", action="store_true",
        help="Show version and exit",
    )
    parser.add_argument("--no-color", action="store_true", help="Disable colored output")
    # Not required: `dataset-audit-kit --version` is a complete command line,
    # and argparse would otherwise reject it for naming no subcommand.
    subparsers = parser.add_subparsers(dest="command", required=False)

    audit = subparsers.add_parser("audit", help="Audit a dataset file")
    audit.add_argument("data", help="Path to the dataset (.csv, .jsonl, .ndjson, .parquet)")
    audit.add_argument(
        "--reference",
        help="Path to the reference dataset (.csv, .jsonl, .ndjson, .parquet)",
        default=None,
    )
    audit.add_argument("--label-column", help="Name of the label column", default=None)
    audit.add_argument(
        "--expected-columns",
        help="Comma-separated list of expected columns",
        default=None,
    )
    audit.add_argument(
        "--missing-threshold",
        type=float,
        default=0.05,
        help="Fraction of missing values allowed before warning",
    )
    audit.add_argument(
        "--drift-threshold",
        type=float,
        default=0.20,
        help="Drift score threshold before warning",
    )
    audit.add_argument(
        "--ks-alpha",
        type=_unit_interval,
        default=0.05,
        help=(
            "Significance level for the two-sample KS drift test on numeric "
            "columns when a reference dataset is supplied (default: 0.05). "
            "A finding is emitted when p < this alpha and D is at least "
            "--ks-threshold."
        ),
    )
    audit.add_argument(
        "--ks-threshold",
        type=_unit_interval,
        default=0.0,
        help=(
            "Minimum KS statistic D required before a significant p-value "
            "is reported (default: 0). Raise this for a practical-size gate; "
            "p-values shrink with sample size even for tiny shifts."
        ),
    )
    audit.add_argument(
        "--psi-threshold",
        type=_non_negative_float,
        default=None,
        help=(
            "PSI warning threshold when a reference dataset is supplied "
            "(default: same as --drift-threshold). Conventional cutoffs: "
            "0.10 moderate, 0.25 large."
        ),
    )
    audit.add_argument(
        "--psi-bins",
        type=_psi_bins,
        default=10,
        help="Equal-frequency bins for numeric PSI (default: 10)",
    )
    audit.add_argument(
        "--fail-on",
        choices=["warning", "error"],
        default="warning",
        help="Severity at or above which the command exits with code 1",
    )
    audit.add_argument(
        "--rules",
        help="Path to a JSON file with per-column validation rules",
        default=None,
    )
    audit.add_argument(
        "--profile",
        help="Named rule set to load when the --rules file defines profiles",
        default=None,
    )
    audit.add_argument(
        "--json",
        action="store_true",
        help="Print JSON instead of Markdown",
    )
    audit.add_argument(
        "--html-out",
        help="Write an HTML report to the given path",
        default=None,
    )
    audit.add_argument(
        "--unique-columns",
        help="Comma-separated list of columns that should contain unique values",
        default=None,
    )
    audit.add_argument(
        "--unique-together",
        action="append",
        metavar="COL1,COL2",
        help="Columns forming a composite unique key; repeatable",
        default=None,
    )
    audit.add_argument(
        "--select-columns",
        help="Comma-separated columns to audit",
        default=None,
    )
    audit.add_argument(
        "--exclude-columns",
        help="Comma-separated columns to leave out of the audit",
        default=None,
    )
    audit.add_argument(
        "--fix-suggestions",
        action="store_true",
        help="Print fix suggestions for each issue",
    )
    audit.add_argument(
        "--date-column",
        help="Column to apply --from-date/--to-date to",
        default=None,
    )
    audit.add_argument(
        "--from-date",
        help="Keep rows on or after this date (YYYY-MM-DD)",
        default=None,
    )
    audit.add_argument(
        "--to-date",
        help="Keep rows on or before this date (YYYY-MM-DD)",
        default=None,
    )
    audit.add_argument(
        "--progress",
        dest="progress",
        action="store_true",
        default=None,
        help="Always show audit progress (default: only above 100k rows)",
    )
    audit.add_argument(
        "--no-progress",
        dest="progress",
        action="store_false",
        help="Never show audit progress",
    )
    audit.add_argument(
        "--minimal",
        action="store_true",
        help="Print only the status line and issue count",
    )
    audit.add_argument(
        "--save-json",
        help="Write JSON report to the specified path",
        default=None,
    )
    audit.add_argument(
        "--save-markdown",
        help="Write Markdown report to the specified path",
        default=None,
    )
    audit.add_argument(
        "--sarif-out",
        help="Write SARIF 2.1.0 findings for code-scanning integrations",
        default=None,
    )
    audit.add_argument(
        "--csv-out",
        help="Write flat CSV findings for CI or spreadsheet consumers",
        default=None,
    )
    audit.add_argument(
        "--jsonl-out",
        help="Write findings as newline-delimited JSON (one finding per line)",
        default=None,
    )
    audit.add_argument(
        "--yaml-out",
        help="Write the full report as YAML for pipeline consumption",
        default=None,
    )
    audit.add_argument(
        "--sample-rows",
        type=int,
        default=None,
        help="Audit a random sample of this many rows instead of the whole file",
    )
    audit.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed that makes --sample-rows reproducible",
    )
    audit.add_argument(
        "--check-whitespace",
        action="store_true",
        help="Flag values padded with whitespace or carrying invisible characters",
    )
    audit.add_argument(
        "--check-null-patterns",
        action="store_true",
        help="Flag literal null-pattern strings (NA, NULL, N/A, empty, etc.) in text columns",
    )
    audit.add_argument(
        "--null-pattern-threshold",
        type=float,
        default=0.05,
        help="Fraction of null-pattern values allowed before warning (default: 0.05)",
    )
    audit.add_argument(
        "--check-sensitive",
        action="store_true",
        help="Flag text values shaped like emails, phone numbers, or SSNs",
    )
    audit.add_argument(
        "--check-missing-cooccurrence",
        action="store_true",
        help="Flag column pairs that are missing in the same rows",
    )
    audit.add_argument(
        "--missing-cooccurrence-min-count",
        type=int,
        default=1,
        help="Report only pairs both missing in at least this many rows (default: 1)",
    )
    audit.add_argument(
        "--missing-cooccurrence-top",
        type=int,
        default=10,
        help="Report at most this many co-missing pairs (default: 10)",
    )
    audit.add_argument(
        "--max-risk",
        type=_non_negative_float,
        default=None,
        help="Exit with code 1 when the weighted risk score exceeds this ceiling",
    )
    audit.add_argument(
        "--max-category-share",
        type=_unit_interval,
        default=None,
        help="Warn when a categorical column's most frequent value exceeds this share",
    )
    audit.add_argument(
        "--rare-category-share",
        type=_unit_interval,
        default=None,
        help="Warn when a categorical column contains values below this share",
    )
    audit.add_argument(
        "--check-outliers",
        action="store_true",
        help="Flag numeric columns with IQR or z-score extreme values",
    )
    audit.add_argument(
        "--outlier-method",
        choices=["iqr", "zscore"],
        default="iqr",
        help="Outlier rule used with --check-outliers (default: iqr)",
    )
    audit.add_argument(
        "--outlier-threshold",
        type=_positive_float,
        default=None,
        help="IQR multiplier (default: 1.5) or z-score cutoff (default: 3.0)",
    )
    audit.add_argument(
        "--max-outlier-ratio",
        type=_unit_interval,
        default=0.0,
        help="Fraction of outliers allowed per column before warning (default: 0)",
    )
    audit.add_argument(
        "--check-vif",
        action="store_true",
        help="Flag numeric columns with a high variance inflation factor",
    )
    audit.add_argument(
        "--vif-threshold",
        type=_positive_float,
        default=DEFAULT_VIF_THRESHOLD,
        help=(
            "VIF at or above which a numeric column is flagged "
            f"(default: {DEFAULT_VIF_THRESHOLD:g}). "
            "Common cutoffs: 5 moderate, 10 severe."
        ),
    )
    audit.add_argument(
        "--check-label-leakage",
        action="store_true",
        help=(
            "Flag features whose correlation or mutual information with "
            "--label-column is high"
        ),
    )
    audit.add_argument(
        "--label-leakage-threshold",
        type=_positive_unit_interval,
        default=DEFAULT_LABEL_LEAKAGE_THRESHOLD,
        help=(
            "Association with the label at or above which a feature is flagged "
            f"(default: {DEFAULT_LABEL_LEAKAGE_THRESHOLD:g}). Applies to both "
            "|Pearson r| and normalized mutual information, each on a 0–1 scale."
        ),
    )

    audit.add_argument(
        "--check-target-encoding-leakage",
        action="store_true",
        help=(
            "Flag numeric features that match in-sample categorical target "
            "means (possible target-encoding leakage)"
        ),
    )
    audit.add_argument(
        "--target-encoding-leakage-threshold",
        type=_positive_unit_interval,
        default=DEFAULT_TARGET_ENCODING_LEAKAGE_THRESHOLD,
        help=(
            "Absolute correlation with in-sample category target means at or "
            "above which a feature is flagged "
            f"(default: {DEFAULT_TARGET_ENCODING_LEAKAGE_THRESHOLD:g})."
        ),
    )

    audit_glob = subparsers.add_parser(
        "audit-glob",
        help="Audit every dataset matching a glob pattern and print a rollup",
    )
    audit_glob.add_argument(
        "pattern",
        help="Glob such as 'data/*.csv'; quote it so the shell leaves it intact",
    )
    audit_glob.add_argument(
        "--reference",
        help="Path to the reference dataset used for every file",
        default=None,
    )
    audit_glob.add_argument("--label-column", help="Name of the label column", default=None)
    audit_glob.add_argument(
        "--expected-columns",
        help="Comma-separated list of expected columns",
        default=None,
    )
    audit_glob.add_argument(
        "--missing-threshold",
        type=float,
        default=0.05,
        help="Fraction of missing values allowed before warning",
    )
    audit_glob.add_argument(
        "--drift-threshold",
        type=float,
        default=0.20,
        help="Drift score threshold before warning",
    )
    audit_glob.add_argument(
        "--rules",
        help="Path to a JSON file with per-column validation rules",
        default=None,
    )
    audit_glob.add_argument(
        "--profile",
        help="Named rule set to load when the --rules file defines profiles",
        default=None,
    )
    audit_glob.add_argument(
        "--fail-on",
        choices=["warning", "error"],
        default="warning",
        help="Severity at or above which the command exits with code 1",
    )
    audit_glob.add_argument(
        "--max-risk",
        type=_non_negative_float,
        default=None,
        help="Exit with code 1 when any file's weighted risk score exceeds this ceiling",
    )
    audit_glob.add_argument(
        "--check-null-patterns",
        action="store_true",
        help="Flag literal null-pattern strings (NA, NULL, N/A, empty, etc.) in text columns",
    )
    audit_glob.add_argument(
        "--null-pattern-threshold",
        type=float,
        default=0.05,
        help="Fraction of null-pattern values allowed before warning (default: 0.05)",
    )
    audit_glob.add_argument(
        "--json",
        action="store_true",
        help="Print the batch report as JSON instead of the rollup table",
    )
    audit_glob.add_argument(
        "--check-consistency",
        action="store_true",
        help="Require every file to share the same columns in the same order; "
             "report and fail on deviations from the first file",
    )

    check = subparsers.add_parser("check", help="Audit a dataset and exit with code 1 on issues (for CI)")
    check.add_argument("data", help="Path to the dataset (.csv, .jsonl, .ndjson, .parquet)")
    check.add_argument("--label-column", help="Name of the label column", default=None)
    check.add_argument("--rules", help="Path to a JSON file with per-column validation rules", default=None)
    check.add_argument(
        "--profile",
        help="Named rule set to load when the --rules file defines profiles",
        default=None,
    )
    check.add_argument(
        "--missing-threshold",
        type=float,
        default=0.05,
        help="Fraction of missing values allowed before warning",
    )
    check.add_argument(
        "--drift-threshold",
        type=float,
        default=0.20,
        help="Drift score threshold before warning",
    )
    check.add_argument(
        "--ks-alpha",
        type=_unit_interval,
        default=0.05,
        help=(
            "Significance level for the two-sample KS drift test on numeric "
            "columns when a reference dataset is supplied (default: 0.05). "
            "A finding is emitted when p < this alpha and D is at least "
            "--ks-threshold."
        ),
    )
    check.add_argument(
        "--ks-threshold",
        type=_unit_interval,
        default=0.0,
        help=(
            "Minimum KS statistic D required before a significant p-value "
            "is reported (default: 0). Raise this for a practical-size gate; "
            "p-values shrink with sample size even for tiny shifts."
        ),
    )
    check.add_argument(
        "--psi-threshold",
        type=_non_negative_float,
        default=None,
        help=(
            "PSI warning threshold when a reference dataset is supplied "
            "(default: same as --drift-threshold). Conventional cutoffs: "
            "0.10 moderate, 0.25 large."
        ),
    )
    check.add_argument(
        "--psi-bins",
        type=_psi_bins,
        default=10,
        help="Equal-frequency bins for numeric PSI (default: 10)",
    )
    check.add_argument(
        "--fail-on",
        choices=["warning", "error"],
        default="warning",
        help="Severity at or above which the command exits with code 1",
    )
    check.add_argument(
        "--check-whitespace",
        action="store_true",
        help="Flag values padded with whitespace or carrying invisible characters",
    )
    check.add_argument(
        "--check-null-patterns",
        action="store_true",
        help="Flag literal null-pattern strings (NA, NULL, N/A, empty, etc.) in text columns",
    )
    check.add_argument(
        "--null-pattern-threshold",
        type=float,
        default=0.05,
        help="Fraction of null-pattern values allowed before warning (default: 0.05)",
    )
    check.add_argument(
        "--check-sensitive",
        action="store_true",
        help="Flag text values shaped like emails, phone numbers, or SSNs",
    )
    check.add_argument(
        "--check-missing-cooccurrence",
        action="store_true",
        help="Flag column pairs that are missing in the same rows",
    )
    check.add_argument(
        "--missing-cooccurrence-min-count",
        type=int,
        default=1,
        help="Report only pairs both missing in at least this many rows (default: 1)",
    )
    check.add_argument(
        "--missing-cooccurrence-top",
        type=int,
        default=10,
        help="Report at most this many co-missing pairs (default: 10)",
    )
    check.add_argument(
        "--progress",
        dest="progress",
        action="store_true",
        default=None,
        help="Always show audit progress (default: only above 100k rows)",
    )
    check.add_argument(
        "--no-progress",
        dest="progress",
        action="store_false",
        help="Never show audit progress",
    )
    check.add_argument(
        "--minimal",
        action="store_true",
        help="Print only the status line and issue count",
    )
    check.add_argument(
        "--save-json",
        help="Write JSON report to the specified path",
        default=None,
    )
    check.add_argument(
        "--save-markdown",
        help="Write Markdown report to the specified path",
        default=None,
    )
    check.add_argument(
        "--csv-out",
        help="Write flat CSV findings for CI or spreadsheet consumers",
        default=None,
    )
    check.add_argument(
        "--jsonl-out",
        help="Write findings as newline-delimited JSON (one finding per line)",
        default=None,
    )
    check.add_argument(
        "--yaml-out",
        help="Write the full report as YAML for pipeline consumption",
        default=None,
    )
    check.add_argument(
        "--max-risk",
        type=_non_negative_float,
        default=None,
        help="Exit with code 1 when the weighted risk score exceeds this ceiling",
    )
    check.add_argument(
        "--max-category-share",
        type=_unit_interval,
        default=None,
        help="Warn when a categorical column's most frequent value exceeds this share",
    )
    check.add_argument(
        "--rare-category-share",
        type=_unit_interval,
        default=None,
        help="Warn when a categorical column contains values below this share",
    )
    check.add_argument(
        "--check-outliers",
        action="store_true",
        help="Flag numeric columns with IQR or z-score extreme values",
    )
    check.add_argument(
        "--outlier-method",
        choices=["iqr", "zscore"],
        default="iqr",
        help="Outlier rule used with --check-outliers (default: iqr)",
    )
    check.add_argument(
        "--outlier-threshold",
        type=_positive_float,
        default=None,
        help="IQR multiplier (default: 1.5) or z-score cutoff (default: 3.0)",
    )
    check.add_argument(
        "--max-outlier-ratio",
        type=_unit_interval,
        default=0.0,
        help="Fraction of outliers allowed per column before warning (default: 0)",
    )
    check.add_argument(
        "--check-vif",
        action="store_true",
        help="Flag numeric columns with a high variance inflation factor",
    )
    check.add_argument(
        "--vif-threshold",
        type=_positive_float,
        default=DEFAULT_VIF_THRESHOLD,
        help=(
            "VIF at or above which a numeric column is flagged "
            f"(default: {DEFAULT_VIF_THRESHOLD:g}). "
            "Common cutoffs: 5 moderate, 10 severe."
        ),
    )
    check.add_argument(
        "--check-label-leakage",
        action="store_true",
        help=(
            "Flag features whose correlation or mutual information with "
            "--label-column is high"
        ),
    )
    check.add_argument(
        "--label-leakage-threshold",
        type=_positive_unit_interval,
        default=DEFAULT_LABEL_LEAKAGE_THRESHOLD,
        help=(
            "Association with the label at or above which a feature is flagged "
            f"(default: {DEFAULT_LABEL_LEAKAGE_THRESHOLD:g}). Applies to both "
            "|Pearson r| and normalized mutual information, each on a 0–1 scale."
        ),
    )

    check.add_argument(
        "--check-target-encoding-leakage",
        action="store_true",
        help=(
            "Flag numeric features that match in-sample categorical target "
            "means (possible target-encoding leakage)"
        ),
    )
    check.add_argument(
        "--target-encoding-leakage-threshold",
        type=_positive_unit_interval,
        default=DEFAULT_TARGET_ENCODING_LEAKAGE_THRESHOLD,
        help=(
            "Absolute correlation with in-sample category target means at or "
            "above which a feature is flagged "
            f"(default: {DEFAULT_TARGET_ENCODING_LEAKAGE_THRESHOLD:g})."
        ),
    )

    columns_parser = subparsers.add_parser("columns", help="List columns with their data types")
    columns_parser.add_argument("data", help="Path to the dataset (.csv, .jsonl, .ndjson, .parquet)")
    columns_parser.add_argument("--format", choices=["table", "csv", "markdown"], default="table", help="Output format (default: table)")
    columns_parser.add_argument("--sort", choices=["name", "dtype", "missing"], default=None, help="Sort columns by the given criterion")

    head_parser = subparsers.add_parser("head", help="Preview the first N rows of a dataset")
    head_parser.add_argument("data", help="Path to the dataset")
    head_parser.add_argument("--rows", type=int, default=10, help="Number of rows (default: 10)")

    info_parser = subparsers.add_parser("info", help="Show dataset shape, memory usage, and dtypes")
    info_parser.add_argument("data", help="Path to the dataset")

    tail_parser = subparsers.add_parser("tail", help="Show the last N rows of a dataset")
    tail_parser.add_argument("data", help="Path to the dataset")
    tail_parser.add_argument("--rows", type=int, default=10, help="Number of rows (default: 10)")

    unique_parser = subparsers.add_parser("unique", help="Show unique values in a column")
    unique_parser.add_argument("data", help="Path to the dataset")
    unique_parser.add_argument("--column", required=True, help="Column name")
    unique_parser.add_argument("--format", choices=["table", "csv", "markdown"], default="table", help="Output format (default: table)")
    unique_parser.add_argument("--top", type=int, default=20, help="Show top N values (default: 20)")

    dtype_parser = subparsers.add_parser("dtype", help="Show column dtypes with inferred optimal types")
    dtype_parser.add_argument("data", help="Path to the dataset")

    correlate_parser = subparsers.add_parser("correlate", help="Show pairwise correlation matrix")
    correlate_parser.add_argument("data", help="Path to the dataset")
    correlate_parser.add_argument("--format", choices=["table", "csv", "markdown"], default="table", help="Output format (default: table)")
    correlate_parser.add_argument("--method", default="pearson", choices=["pearson", "spearman", "kendall"], help="Correlation method")

    shape_parser = subparsers.add_parser("shape", help="Show dataset shape (rows x columns)")
    shape_parser.add_argument("data", help="Path to the dataset")
    shape_parser.add_argument("--csv", action="store_true", help="CSV output (rows,columns)")

    refs_parser = subparsers.add_parser("refs", help="Check referential integrity against a parent table")
    refs_parser.add_argument("data", help="Path to the child dataset (the one holding the foreign key)")
    refs_parser.add_argument("--key", required=True, help="Foreign key column in the child dataset")
    refs_parser.add_argument("--parent", required=True, help="Path to the parent dataset")
    refs_parser.add_argument("--parent-key", default=None, help="Key column in the parent (defaults to --key)")
    refs_parser.add_argument("--show", type=int, default=10, help="Number of orphan values to list (default: 10)")
    refs_parser.add_argument("--fail-on-orphans", action="store_true", help="Exit 1 if any orphaned keys are found")

    distance_parser = subparsers.add_parser(
        "distance",
        help="Jensen-Shannon, Hellinger, total-variation and Wasserstein distances against a reference dataset",
    )
    distance_parser.add_argument("data", help="Path to the current dataset")
    distance_parser.add_argument("--reference", required=True, help="Path to the reference dataset")
    distance_parser.add_argument("--columns", default=None, help="Comma-separated column names (default: every shared column)")
    distance_parser.add_argument("--bins", type=int, default=10, help="Reference-quantile bins for numeric columns (default: 10)")
    distance_parser.add_argument("--threshold", type=float, default=0.1, help="Jensen-Shannon distance at or above which a column is flagged (default: 0.1)")
    distance_parser.add_argument("--top", type=int, default=20, help="Maximum number of columns to show (default: 20)")
    distance_parser.add_argument("--json", action="store_true", help="Emit JSON rows instead of a table")
    distance_parser.add_argument("--fail-on-drift", action="store_true", help="Exit 1 if any column is flagged")

    mmd_parser = subparsers.add_parser(
        "mmd-drift",
        help="Multivariate drift: kernel MMD two-sample permutation test against a reference dataset",
    )
    mmd_parser.add_argument("data", help="Path to the current dataset")
    mmd_parser.add_argument("--reference", required=True, help="Path to the reference dataset")
    mmd_parser.add_argument("--columns", default=None, help="Comma-separated numeric columns (default: every shared numeric column)")
    mmd_parser.add_argument("--permutations", type=int, default=200, help="Label permutations for the p-value (default: 200)")
    mmd_parser.add_argument("--alpha", type=float, default=0.05, help="Significance level (default: 0.05)")
    mmd_parser.add_argument("--max-rows", type=int, default=1000, help="Rows sampled per dataset (default: 1000)")
    mmd_parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    mmd_parser.add_argument("--no-per-column", action="store_true", help="Skip the per-column marginal tests")
    mmd_parser.add_argument("--json", action="store_true", help="Emit the full result as JSON")
    mmd_parser.add_argument("--fail-on-drift", action="store_true", help="Exit 1 if multivariate drift is detected")

    adv_parser = subparsers.add_parser(
        "adversarial",
        help="Adversarial validation: can a domain classifier tell current rows from reference rows?",
    )
    adv_parser.add_argument("data", help="Path to the current dataset")
    adv_parser.add_argument("--reference", required=True, help="Path to the reference dataset")
    adv_parser.add_argument("--columns", default=None, help="Comma-separated column names (default: every shared column)")
    adv_parser.add_argument("--exclude", default=None, help="Comma-separated columns to leave out (ids, timestamps, targets)")
    adv_parser.add_argument("--folds", type=int, default=5, help="Stratified cross-validation folds (default: 5)")
    adv_parser.add_argument("--l2", type=float, default=1.0, help="L2 penalty of the logistic domain classifier (default: 1.0)")
    adv_parser.add_argument(
        "--max-levels", type=int, default=DEFAULT_ADVERSARIAL_MAX_LEVELS,
        help=f"One-hot levels per categorical column (default: {DEFAULT_ADVERSARIAL_MAX_LEVELS})",
    )
    adv_parser.add_argument("--interactions", action="store_true", help="Add squares and pairwise products of numeric columns")
    adv_parser.add_argument(
        "--threshold", type=float, default=DEFAULT_ADVERSARIAL_AUC_THRESHOLD,
        help=f"Out-of-fold AUC at or above which the datasets are flagged (default: {DEFAULT_ADVERSARIAL_AUC_THRESHOLD})",
    )
    adv_parser.add_argument("--permutations", type=int, default=0, help="Label permutations for a p-value (default: 0 = off)")
    adv_parser.add_argument("--top", type=int, default=10, help="Reference rows most like the current data to list (default: 10)")
    adv_parser.add_argument("--seed", type=int, default=0, help="Random seed for folds and permutations (default: 0)")
    adv_parser.add_argument("--json", action="store_true", help="Emit the full result as JSON")
    adv_parser.add_argument("--fail-on-shift", action="store_true", help="Exit 1 if the AUC reaches --threshold")

    associate_parser = subparsers.add_parser(
        "associate",
        help="Pairwise Cramér's V association for categorical / low-cardinality columns",
    )
    associate_parser.add_argument("data", help="Path to the dataset")
    associate_parser.add_argument("--columns", default=None, help="Comma-separated column names (default: every eligible column)")
    associate_parser.add_argument("--top", type=int, default=20, help="Maximum number of pairs to show (default: 20)")
    associate_parser.add_argument("--min-v", type=float, default=0.0, help="Minimum Cramér's V to include (default: 0.0)")
    associate_parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_CRAMERS_V_THRESHOLD,
        help=f"V at or above which a pair is flagged associated (default: {DEFAULT_CRAMERS_V_THRESHOLD})",
    )
    associate_parser.add_argument(
        "--max-levels",
        type=int,
        default=DEFAULT_ASSOCIATION_MAX_LEVELS,
        help=f"Max distinct values for a column to be treated as categorical (default: {DEFAULT_ASSOCIATION_MAX_LEVELS})",
    )
    associate_parser.add_argument(
        "--no-bias-correction",
        action="store_true",
        help="Disable Bergsma–Dassios bias correction",
    )
    associate_parser.add_argument("--json", action="store_true", help="Emit JSON rows instead of a table")
    associate_parser.add_argument("--fail-on-associated", action="store_true", help="Exit 1 if any pair is flagged")

    fd_parser = subparsers.add_parser(
        "fd",
        help="Exact and approximate functional dependencies (A -> B) via g3 error",
    )
    fd_parser.add_argument("data", help="Path to the dataset")
    fd_parser.add_argument("--columns", default=None, help="Comma-separated column names (default: every column)")
    fd_parser.add_argument("--top", type=int, default=20, help="Maximum number of dependencies to show (default: 20)")
    fd_parser.add_argument(
        "--max-g3",
        type=float,
        default=DEFAULT_FD_MAX_G3,
        help=f"Max share of violating rows for an approximate dependency (default: {DEFAULT_FD_MAX_G3})",
    )
    fd_parser.add_argument(
        "--max-determinant-ratio",
        type=float,
        default=DEFAULT_FD_MAX_DETERMINANT_RATIO,
        help=(
            "Skip determinants whose distinct/rows ratio exceeds this "
            f"(identifier-like columns; default: {DEFAULT_FD_MAX_DETERMINANT_RATIO})"
        ),
    )
    fd_parser.add_argument("--include-all", action="store_true", help="Also list scored pairs above --max-g3")
    fd_parser.add_argument("--json", action="store_true", help="Emit JSON rows instead of a table")
    fd_parser.add_argument("--fail-on-dependency", action="store_true", help="Exit 1 if any dependency is found")

    imbalance_parser = subparsers.add_parser(
        "imbalance",
        help="Class imbalance report: imbalance ratio, evenness, effective numbers and class weights",
    )
    imbalance_parser.add_argument("data", help="Path to the dataset")
    imbalance_parser.add_argument("--target", required=True, help="Classification target column")
    imbalance_parser.add_argument("--by", default=None, help="Optional segment column for per-level class shares and a label-shift test")
    imbalance_parser.add_argument("--beta", type=float, default=0.999, help="Effective-number beta in [0, 1) (default: 0.999)")
    imbalance_parser.add_argument("--ir-threshold", type=float, default=3.0, help="Imbalance ratio above which the target is imbalanced (default: 3)")
    imbalance_parser.add_argument("--min-count", type=int, default=10, help="Flag classes with fewer rows (default: 10)")
    imbalance_parser.add_argument("--json", action="store_true", help="Emit the full result as JSON")
    imbalance_parser.add_argument("--fail-on-imbalance", action="store_true", help="Exit 1 if the target is imbalanced")

    complexity_parser = subparsers.add_parser(
        "complexity",
        help="Data-complexity measures (Ho & Basu): feature overlap F1-F3, neighbourhood N1-N3, T2",
    )
    complexity_parser.add_argument("data", help="Path to the dataset")
    complexity_parser.add_argument("--target", required=True, help="Classification target column")
    complexity_parser.add_argument("--features", default=None, help="Comma-separated numeric feature columns (default: every numeric column)")
    complexity_parser.add_argument("--max-rows", type=int, default=2000, help="Rows sampled for the distance-based measures (default: 2000)")
    complexity_parser.add_argument("--n3-threshold", type=float, default=0.2, help="1-NN error above which the data is hard to separate (default: 0.2)")
    complexity_parser.add_argument("--seed", type=int, default=0, help="Random seed for row sampling (default: 0)")
    complexity_parser.add_argument("--json", action="store_true", help="Emit the full result as JSON")
    complexity_parser.add_argument("--fail-on-hard", action="store_true", help="Exit 1 if N3 exceeds --n3-threshold")

    simpson_parser = subparsers.add_parser(
        "simpson",
        help="Detect Simpson's paradox: two-level factors whose effect on a target reverses within strata",
    )
    simpson_parser.add_argument("data", help="Path to the dataset")
    simpson_parser.add_argument("--target", required=True, help="Numeric or binary target column")
    simpson_parser.add_argument("--factors", default=None, help="Comma-separated two-level factor columns (default: auto)")
    simpson_parser.add_argument("--strata", default=None, help="Comma-separated stratifier columns (default: auto)")
    simpson_parser.add_argument("--min-cell", type=int, default=5, help="Minimum rows per factor level within a stratum (default: 5)")
    simpson_parser.add_argument("--max-levels", type=int, default=20, help="Maximum levels for auto-selected strata (default: 20)")
    simpson_parser.add_argument("--min-effect", type=float, default=0.0, help="Ignore reversals whose effects are this small (default: 0)")
    simpson_parser.add_argument("--all", action="store_true", help="List every scanned pair, not just reversals")
    simpson_parser.add_argument("--json", action="store_true", help="Emit the full result as JSON")
    simpson_parser.add_argument("--fail-on-reversal", action="store_true", help="Exit 1 if any reversal is found")

    mcar_parser = subparsers.add_parser(
        "mcar",
        help="Little's chi-square test that numeric values are missing completely at random",
    )
    mcar_parser.add_argument("data", help="Path to the dataset")
    mcar_parser.add_argument("--columns", default=None, help="Comma-separated numeric columns (default: every numeric column)")
    mcar_parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_MCAR_ALPHA,
        help=f"Significance level for rejecting MCAR (default: {DEFAULT_MCAR_ALPHA})",
    )
    mcar_parser.add_argument("--top", type=int, default=10, help="Missingness patterns to list (default: 10)")
    mcar_parser.add_argument("--json", action="store_true", help="Emit the full result as JSON")
    mcar_parser.add_argument("--fail-on-reject", action="store_true", help="Exit 1 if MCAR is rejected")

    special_codes_parser = subparsers.add_parser(
        "special-codes",
        help="Survey codes such as 98 (don't know) or 99 (missing) left in as measurements",
    )
    special_codes_parser.add_argument("data", help="Path to the dataset")
    special_codes_parser.add_argument("--columns", default=None, help="Comma-separated columns (default: every numeric column)")
    special_codes_parser.add_argument(
        "--codes",
        default=None,
        help="Comma-separated codes from your codebook; every occurrence then counts, e.g. --codes=-9,8,98",
    )
    special_codes_parser.add_argument("--min-samples", type=int, default=20, help="Skip columns with fewer values (default: 20)")
    special_codes_parser.add_argument("--json", action="store_true", help="Emit the full result as JSON")
    special_codes_parser.add_argument("--fail-on-codes", action="store_true", help="Exit 1 if any code is found")

    mvo_parser = subparsers.add_parser(
        "mv-outliers",
        help="Flag jointly outlying rows via robust (MCD) Mahalanobis distance",
    )
    mvo_parser.add_argument("data", help="Path to the dataset")
    mvo_parser.add_argument("--columns", default=None, help="Comma-separated numeric columns (default: every numeric column)")
    mvo_parser.add_argument("--alpha", type=float, default=0.025, help="Tail probability for the chi-square cutoff (default: 0.025)")
    mvo_parser.add_argument("--support-fraction", type=float, default=None, help="MCD subset fraction in [0.5, 1] (default: max breakdown)")
    mvo_parser.add_argument("--seed", type=int, default=0, help="Random seed for FastMCD starts (default: 0)")
    mvo_parser.add_argument("--top", type=int, default=10, help="Outlying rows to list (default: 10)")
    mvo_parser.add_argument("--json", action="store_true", help="Emit the full result as JSON")
    mvo_parser.add_argument("--fail-on-outliers", action="store_true", help="Exit 1 if any row is flagged")

    li_parser = subparsers.add_parser(
        "label-issues",
        help="Confident-learning audit: rows whose label is likely wrong given out-of-sample predicted probabilities",
    )
    li_parser.add_argument("data", help="Path to the dataset")
    li_parser.add_argument("--label", required=True, help="Label column")
    li_parser.add_argument(
        "--probs",
        required=True,
        help="CSV of out-of-sample predicted probabilities, one row per data row, one column per class (header = class values)",
    )
    li_parser.add_argument(
        "--method",
        choices=LABEL_ISSUE_METHODS,
        default=DEFAULT_LABEL_ISSUE_METHOD,
        help=f"Pruning rule (default: {DEFAULT_LABEL_ISSUE_METHOD})",
    )
    li_parser.add_argument("--top", type=int, default=20, help="Issues to list (default: 20)")
    li_parser.add_argument("--json", action="store_true", help="Emit the full result as JSON")
    li_parser.add_argument("--fail-on-issues", action="store_true", help="Exit 1 if any label issue is found")

    privacy_parser = subparsers.add_parser(
        "privacy",
        help="Re-identification audit: k-anonymity, l-diversity and t-closeness over quasi-identifiers",
    )
    privacy_parser.add_argument("data", help="Path to the dataset")
    privacy_parser.add_argument("--qi", required=True, help="Comma-separated quasi-identifier columns")
    privacy_parser.add_argument("--sensitive", default=None, help="Comma-separated sensitive columns")
    privacy_parser.add_argument("--k", type=int, default=DEFAULT_PRIVACY_K, help=f"Required k (default: {DEFAULT_PRIVACY_K})")
    privacy_parser.add_argument("--l", type=float, default=DEFAULT_PRIVACY_L, help=f"Required l (default: {DEFAULT_PRIVACY_L})")
    privacy_parser.add_argument("--t", type=float, default=DEFAULT_PRIVACY_T, help=f"Required t (default: {DEFAULT_PRIVACY_T})")
    privacy_parser.add_argument("--top", type=int, default=10, help="Riskiest equivalence classes to list (default: 10)")
    privacy_parser.add_argument("--json", action="store_true", help="Emit the full result as JSON")
    privacy_parser.add_argument("--fail-on-violation", action="store_true", help="Exit 1 if k, l or t is not satisfied")

    nd_parser = subparsers.add_parser(
        "near-dups",
        help="Near-duplicate rows by Jaccard similarity (MinHash LSH with exact verification)",
    )
    nd_parser.add_argument("data", help="Path to the dataset")
    nd_parser.add_argument("--columns", default=None, help="Comma-separated columns to compare (default: all)")
    nd_parser.add_argument("--text-columns", default=None, help="Comma-separated free-text columns to shingle (default: auto)")
    nd_parser.add_argument("--threshold", type=float, default=DEFAULT_NEAR_DUPLICATE_THRESHOLD,
                           help=f"Jaccard similarity threshold (default: {DEFAULT_NEAR_DUPLICATE_THRESHOLD})")
    nd_parser.add_argument("--num-perm", type=int, default=DEFAULT_NEAR_DUPLICATE_NUM_PERM,
                           help=f"MinHash permutations (default: {DEFAULT_NEAR_DUPLICATE_NUM_PERM})")
    nd_parser.add_argument("--shingle-size", type=int, default=4, help="Character shingle size for text columns (default: 4)")
    nd_parser.add_argument("--exact", action="store_true", help="Compare all pairs instead of using LSH")
    nd_parser.add_argument("--seed", type=int, default=0, help="MinHash seed (default: 0)")
    nd_parser.add_argument("--top", type=int, default=20, help="Pairs / clusters to list (default: 20)")
    nd_parser.add_argument("--json", action="store_true", help="Emit the full result as JSON")
    nd_parser.add_argument("--fail-on-duplicates", action="store_true", help="Exit 1 if any near-duplicate pair is found")

    diff_parser = subparsers.add_parser("diff", help="Compare two audit reports saved as JSON")
    diff_parser.add_argument("baseline", help="Path to the earlier report (--save-json output)")
    diff_parser.add_argument("current", help="Path to the later report")
    diff_parser.add_argument("--fail-on-regression", action="store_true", help="Exit 1 if quality dropped or issues were added")
    diff_parser.add_argument("--json", action="store_true", help="Emit a machine-readable JSON report instead of a table")

    profile_diff_parser = subparsers.add_parser(
        "profile-diff",
        help="Side-by-side per-column profile comparison from two saved JSON reports",
    )
    profile_diff_parser.add_argument("baseline", help="Path to the earlier report (--save-json output)")
    profile_diff_parser.add_argument("current", help="Path to the later report")
    profile_diff_parser.add_argument("--columns", default=None, help="Comma-separated column names to restrict the comparison")
    profile_diff_parser.add_argument("--numeric-only", action="store_true", help="Skip categorical columns")
    profile_diff_parser.add_argument("--json", action="store_true", help="Emit one JSON row per column instead of a table")
    profile_diff_parser.add_argument("--csv", action="store_true", help="Emit CSV instead of a table")

    schema_parser = subparsers.add_parser("schema", help="Export the dataset schema as JSON Schema")
    schema_parser.add_argument("data", help="Path to the dataset")
    schema_parser.add_argument("--title", default=None, help="Schema title (defaults to the file stem)")
    schema_parser.add_argument("--indent", type=int, default=2, help="JSON indent (default: 2)")

    validate_config_parser = subparsers.add_parser(
        "validate-config",
        help="Lint a rules JSON file without running an audit",
    )
    validate_config_parser.add_argument(
        "rules_file", help="Path to the rules JSON file to check"
    )
    validate_config_parser.add_argument(
        "--profile",
        help="Named rule set to validate when the file defines profiles",
        default=None,
    )

    infer_rules_parser = subparsers.add_parser(
        "infer-rules",
        help="Infer a JSON validation contract from a baseline dataset",
    )
    infer_rules_parser.add_argument("data", help="Path to the baseline dataset")
    infer_rules_parser.add_argument(
        "--max-categories",
        type=int,
        default=20,
        help="Maximum distinct values to encode as allowed values (default: 20)",
    )
    infer_rules_parser.add_argument(
        "--missing-tolerance",
        type=float,
        default=0.0,
        help="Extra missing fraction allowed above the baseline (default: 0)",
    )
    emit_config_parser = subparsers.add_parser(
        "emit-config",
        help="Emit a starter rules JSON template with examples and comments",
    )
    emit_config_parser.add_argument(
        "--output", "-o",
        help="Write the template to a file instead of stdout",
        default=None,
    )
    emit_config_parser.add_argument(
        "--with-profiles",
        action="store_true",
        help="Include a profiles section with example named rule sets",
        default=False,
    )
    emit_config_parser.add_argument(
        "--minimal",
        action="store_true",
        help="Emit a minimal template without comments",
        default=False,
    )


    rename_parser = subparsers.add_parser("rename", help="Rename columns and write the result to a new file")
    rename_parser.add_argument("data", help="Path to the dataset")
    rename_parser.add_argument("--map", required=True, action="append", metavar="OLD=NEW", help="Rename OLD to NEW; repeatable")
    rename_parser.add_argument("--output", required=True, help="Path to write the renamed dataset to")
    rename_parser.add_argument("--force", action="store_true", help="Overwrite the output file if it exists")

    profile_parser = subparsers.add_parser("profile", help="Deep-dive a single column")
    profile_parser.add_argument("data", help="Path to the dataset")
    profile_parser.add_argument("--column", required=True, help="Column name")
    profile_parser.add_argument("--top", type=int, default=10, help="Number of frequent values to show (default: 10)")

    stats_parser = subparsers.add_parser("stats", help="Show dataset-level statistics")
    stats_parser.add_argument("data", help="Path to the dataset")

    missing_parser = subparsers.add_parser("missing", help="Report missing values per column")
    missing_parser.add_argument("data", help="Path to the dataset")
    missing_parser.add_argument("--threshold", type=float, default=0.0, help="Only show columns missing more than this fraction (default: 0.0)")
    missing_parser.add_argument("--all", action="store_true", help="Include columns with no missing values")

    describe_parser = subparsers.add_parser("describe", help="Show summary statistics for every column")
    describe_parser.add_argument("data", help="Path to the dataset")
    describe_parser.add_argument("--include", choices=["numeric", "categorical", "all"], default="all", help="Which columns to describe (default: all)")

    cardinality_parser = subparsers.add_parser(
        "cardinality",
        help="Classify columns by distinct-value count to guide encoding choices",
    )
    cardinality_parser.add_argument("data", help="Path to the dataset")
    cardinality_parser.add_argument("--top", type=int, default=20, help="Maximum columns to show (default: 20)")
    cardinality_parser.add_argument(
        "--min-unique-ratio",
        type=float,
        default=0.0,
        help="Only show columns whose unique ratio is at least this value (default: 0.0)",
    )
    cardinality_parser.add_argument(
        "--include",
        action="append",
        choices=["constant", "binary", "identifier", "low", "medium", "high"],
        help="Only show these cardinality labels (repeatable)",
    )
    cardinality_parser.add_argument("--json", action="store_true", help="Emit JSON instead of a table")

    dtype_summary_parser = subparsers.add_parser(
        "dtype-summary",
        help="Group columns by their inferred dtype",
    )
    dtype_summary_parser.add_argument("data", help="Path to the dataset")
    dtype_summary_parser.add_argument("--top", type=int, default=20, help="Maximum dtype groups to show (default: 20)")
    dtype_summary_parser.add_argument("--json", action="store_true", help="Emit JSON instead of a table")

    optimize_parser = subparsers.add_parser(
        "optimize",
        help="Report memory saved by narrowing column dtypes, and optionally write the result",
    )
    optimize_parser.add_argument("data", help="Path to the dataset")
    optimize_parser.add_argument(
        "--min-saved-bytes",
        type=int,
        default=0,
        help="Only list columns saving at least this many bytes (default: 0)",
    )
    optimize_parser.add_argument("--out", default=None, help="Write the converted dataset to this CSV path")
    optimize_parser.add_argument("--json", action="store_true", help="Emit JSON instead of a table")

    hist_parser = subparsers.add_parser("hist", help="Show ASCII histogram for a numeric column")
    hist_parser.add_argument("data", help="Path to the dataset")
    hist_parser.add_argument("--column", required=True, help="Numeric column name")
    hist_parser.add_argument("--bins", type=int, default=10, help="Number of bins")

    # Every subcommand reads a dataset, so the flag belongs on all of them.
    for subparser in subparsers.choices.values():
        subparser.add_argument(
            "--encoding",
            default=None,
            help="Text encoding of the input file (e.g. latin-1, cp1252). "
                 "Ignored for .parquet and Excel inputs.",
        )
        # `rename` already defines --output as its destination file.
        if "output" not in {action.dest for action in subparser._actions}:
            subparser.add_argument(
                "--output", "-o",
                default=None,
                help="Write this command's output to a file instead of stdout.",
            )
        subparser.add_argument(
            "--delimiter",
            default=None,
            help="Field separator for delimited text. Defaults to the "
                 "convention for .csv/.tsv and is sniffed for .txt.",
        )

    return parser


def _load(args: argparse.Namespace) -> "pd.DataFrame":
    """Load the dataset named by args, honouring --encoding when given."""
    return DatasetAuditor.load_dataframe(
        args.data,
        encoding=getattr(args, "encoding", None),
        delimiter=getattr(args, "delimiter", None),
    )


def _cmd_head(args: argparse.Namespace) -> int:
    data = _load(args)
    print(data.head(args.rows).to_csv(index=False))
    return 0


def _render_table(frame: "pd.DataFrame", fmt: str) -> None:
    """Print a frame as a fixed-width table, CSV, or Markdown."""

    if fmt == "csv":
        print(frame.to_csv(index=False).rstrip("\r\n"))
        return

    columns = [str(c) for c in frame.columns]
    cells = [[("" if value is None else str(value)) for value in row] for row in frame.itertuples(index=False)]
    widths = [
        max(len(columns[i]), *(len(row[i]) for row in cells)) if cells else len(columns[i])
        for i in range(len(columns))
    ]

    if fmt == "markdown":
        print("| " + " | ".join(c.ljust(w) for c, w in zip(columns, widths)) + " |")
        print("| " + " | ".join("-" * w for w in widths) + " |")
        for row in cells:
            print("| " + " | ".join(v.ljust(w) for v, w in zip(row, widths)) + " |")
        return

    print("  ".join(c.ljust(w) for c, w in zip(columns, widths)).rstrip())
    print("-" * (sum(widths) + 2 * (len(widths) - 1)))
    for row in cells:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)).rstrip())


def _cmd_columns(args: argparse.Namespace) -> int:
    """Handle the columns subcommand."""
    data = _load(args)
    cols = list(data.columns)
    if args.sort == "name":
        cols.sort()
    elif args.sort == "dtype":
        cols.sort(key=lambda c: str(data[c].dtype))
    elif args.sort == "missing":
        cols.sort(key=lambda c: int(data[c].isna().sum()), reverse=True)
    table = pd.DataFrame(
        {
            "Column": [str(col) for col in cols],
            "Dtype": [str(data[col].dtype) for col in cols],
            "Non-null": [int(data[col].count()) for col in cols],
            "Missing": [int(data[col].isna().sum()) for col in cols],
        }
    )
    _render_table(table, args.format)
    return 0


def _parse_columns(raw: str | None) -> Sequence[str] | None:
    if raw is None:
        return None
    columns = [part.strip() for part in raw.split(",") if part.strip()]
    return columns or None


def _load_rules(args: argparse.Namespace) -> ValidationRules | None:
    """Load the --rules file named by args, honouring --profile.

    Returns ``None`` when no file was given; raises ``ValueError`` with an
    actionable message when the file or the requested profile is unusable.
    """

    if not args.rules:
        return None
    return ValidationRules.from_json(args.rules, profile=args.profile)


def _non_negative_float(text: str) -> float:
    """Parse an argparse value that must be zero or positive."""

    value = float(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return value


def _psi_bins(text: str) -> int:
    """Parse the equal-frequency bin count used by numeric PSI."""

    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer of at least 2") from exc
    if value < 2:
        raise argparse.ArgumentTypeError("must be an integer of at least 2")
    return value


def _positive_float(text: str) -> float:
    """Parse an argparse value that must be strictly positive and finite."""

    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a positive number")
    return value


def _unit_interval(text: str) -> float:
    """Parse an argparse value that must be a fraction between 0 and 1."""

    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def _positive_unit_interval(text: str) -> float:
    """Parse an argparse value in the open-closed interval (0, 1]."""

    value = float(text)
    if not math.isfinite(value) or not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError("must be greater than 0 and at most 1")
    return value


def _parse_unique_groups(raw: Sequence[str] | None) -> list[list[str]] | None:
    if raw is None:
        return None
    return [
        [column.strip() for column in group.split(",") if column.strip()]
        for group in raw
    ]


def _apply_date_filter(
    data: "pd.DataFrame", args: argparse.Namespace
) -> "tuple[pd.DataFrame | None, str | None]":
    """Filter rows by a date range. Returns (frame, error message)."""

    if not args.from_date and not args.to_date:
        return data, None

    column = args.date_column
    if column is None:
        candidates = [
            name for name in data.columns
            if pd.api.types.is_datetime64_any_dtype(data[name])
        ]
        if len(candidates) != 1:
            return None, (
                "Cannot infer which column to filter on "
                f"({len(candidates)} datetime column(s) found). "
                "Pass --date-column."
            )
        column = candidates[0]
    elif column not in data.columns:
        return None, f"Column '{column}' not found in dataset."

    parsed = pd.to_datetime(data[column], errors="coerce")
    if parsed.isna().all():
        return None, f"Column '{column}' holds no parseable dates."

    mask = pd.Series(True, index=data.index)
    for bound, comparison in ((args.from_date, "ge"), (args.to_date, "le")):
        if not bound:
            continue
        try:
            edge = pd.Timestamp(bound)
        except ValueError:
            return None, f"Cannot parse date '{bound}'; expected YYYY-MM-DD."
        mask &= getattr(parsed, comparison)(edge)

    # Rows whose date failed to parse cannot be placed in the range.
    mask &= parsed.notna()
    return data[mask], None


def _cmd_audit(args: argparse.Namespace) -> int:
    """Handle the audit subcommand."""
    try:
        rules = _load_rules(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    auditor = DatasetAuditor(
        missing_threshold=args.missing_threshold,
        drift_threshold=args.drift_threshold,
        rules=rules,
        progress=getattr(args, "progress", None),
        whitespace_check=args.check_whitespace,
        null_pattern_check=args.check_null_patterns,
        null_pattern_threshold=args.null_pattern_threshold,
        sensitive_check=getattr(args, "check_sensitive", False),
        max_category_share=getattr(args, "max_category_share", None),
        rare_category_share=getattr(args, "rare_category_share", None),
        missing_cooccurrence_check=args.check_missing_cooccurrence,
        missing_cooccurrence_min_count=args.missing_cooccurrence_min_count,
        missing_cooccurrence_top=args.missing_cooccurrence_top,
        ks_alpha=args.ks_alpha,
        ks_threshold=getattr(args, "ks_threshold", 0.0),
        psi_threshold=getattr(args, "psi_threshold", None),
        psi_bins=getattr(args, "psi_bins", 10),
        outlier_check=getattr(args, "check_outliers", False),
        outlier_method=getattr(args, "outlier_method", "iqr"),
        outlier_threshold=getattr(args, "outlier_threshold", None),
        outlier_max_ratio=getattr(args, "max_outlier_ratio", 0.0),
        vif_check=getattr(args, "check_vif", False),
        vif_threshold=getattr(args, "vif_threshold", DEFAULT_VIF_THRESHOLD),
        label_leakage_check=getattr(args, "check_label_leakage", False),
        label_leakage_threshold=getattr(
            args, "label_leakage_threshold", DEFAULT_LABEL_LEAKAGE_THRESHOLD
        ),
        target_encoding_leakage_check=getattr(
            args, "check_target_encoding_leakage", False
        ),
        target_encoding_leakage_threshold=getattr(
            args,
            "target_encoding_leakage_threshold",
            DEFAULT_TARGET_ENCODING_LEAKAGE_THRESHOLD,
        ),
    )

    select_columns = _parse_columns(args.select_columns)
    exclude_columns = _parse_columns(getattr(args, "exclude_columns", None))
    if select_columns and exclude_columns:
        print(
            "Error: --select-columns and --exclude-columns are mutually exclusive.",
            file=sys.stderr,
        )
        return 2
    date_filtered = bool(args.from_date or args.to_date)
    if select_columns or exclude_columns or date_filtered:
        data = _load(args)
        if date_filtered:
            before = len(data)
            data, error = _apply_date_filter(data, args)
            if error:
                print(f"Error: {error}", file=sys.stderr)
                return 2
            if data.empty:
                print("Error: no rows fall within the requested date range.", file=sys.stderr)
                return 2
            print(
                f"Date filter kept {len(data)} of {before} row(s).",
                file=sys.stderr,
            )
        present: list[str] = []
        missing: list[str] = []
        if select_columns:
            present = [c for c in select_columns if c in data.columns]
            missing = [c for c in select_columns if c not in data.columns]
        elif exclude_columns:
            missing = [c for c in exclude_columns if c not in data.columns]
            present = [c for c in data.columns if c not in set(exclude_columns)]
        if missing:
            print(f"Warning: requested columns not found in dataset: {missing}", file=sys.stderr)
        if select_columns or exclude_columns:
            if not present:
                print("Error: no columns left to audit after filtering.", file=sys.stderr)
                return 2
            data = data[present]
        reference = (
            DatasetAuditor.load_dataframe(
                args.reference,
                encoding=getattr(args, "encoding", None),
                delimiter=getattr(args, "delimiter", None),
            )
            if args.reference
            else None
        )
        report = auditor.audit_dataframe(
            data,
            reference=reference,
            label_column=args.label_column,
            expected_columns=_parse_columns(args.expected_columns),
            unique_columns=_parse_columns(args.unique_columns),
            unique_together=_parse_unique_groups(args.unique_together),
            sample_rows=args.sample_rows,
            sample_seed=args.seed,
        )
    else:
        report = auditor.audit_file(
            args.data,
            reference_path=args.reference,
            label_column=args.label_column,
            expected_columns=_parse_columns(args.expected_columns),
            unique_columns=_parse_columns(args.unique_columns),
            unique_together=_parse_unique_groups(args.unique_together),
            encoding=getattr(args, "encoding", None),
            delimiter=getattr(args, "delimiter", None),
            sample_rows=args.sample_rows,
            sample_seed=args.seed,
        )

    _stamp_report(report, args)

    # With --json or --minimal the output is meant to be consumed by another
    # program, so progress notes go to stderr and leave stdout parseable.
    machine_readable = bool(args.json or args.minimal)

    def notice(message: str) -> None:
        print(message, file=sys.stderr if machine_readable else sys.stdout)

    if args.html_out:
        try:
            html_path = Path(args.html_out)
            if html_path.parent != Path(""):
                html_path.parent.mkdir(parents=True, exist_ok=True)
            html_path.write_text(report.to_html(), encoding="utf-8")
        except OSError as exc:
            print(f"Cannot write HTML report to '{args.html_out}': {exc}", file=sys.stderr)
            return 2

    if args.minimal:
        gated = report.gated_issues(args.fail_on)
        errors = sum(1 for issue in gated if issue.severity == "error")
        status = "PASS" if report.exit_code(args.fail_on) == 0 else "FAIL"
        ignored = len(report.blocking_issues) - len(gated)
        suffix = f" {ignored} warning(s) below threshold." if ignored else ""
        print(f"[{status}] {len(gated)} issue(s), {errors} error(s).{suffix}")
    elif args.json:
        import json

        payload = report.to_dict()
        if args.fix_suggestions:
            payload["fix_suggestions"] = report.fix_suggestions
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(report.to_markdown())

    if args.html_out:
        notice(f"HTML report written to {args.html_out}")

    if args.fix_suggestions and not args.json:
        suggestions = report.fix_suggestions
        if suggestions:
            print()
            print("## Fix suggestions")
            for s in suggestions:
                print("- **" + s["action"] + "**: " + s["description"])
                print("  ```python")
                print("  " + s["code"])
                print("  ```")
        else:
            print()
            print("_No fix suggestions -- dataset is clean._")

    for path, content, label in (
        (args.save_json, report.to_json(), "JSON"),
        (args.save_markdown, report.to_markdown(), "Markdown"),
        (
            args.sarif_out,
            report.to_sarif(artifact_uri=str(Path(args.data).as_posix())),
            "SARIF",
        ),
        (args.csv_out, report.to_csv(), "CSV"),
        (args.jsonl_out, report.to_jsonl(), "JSONL"),
        (args.yaml_out, report.to_yaml(), "YAML"),
    ):
        if not path:
            continue
        error = _write_text(path, content)
        if error:
            print(error, file=sys.stderr)
            return 2
        notice(f"{label} report saved to {path}")

    return report.exit_code(args.fail_on, max_risk=args.max_risk)


def _stamp_report(report: AuditReport, args: argparse.Namespace) -> None:
    """Attach run provenance so a saved report traces back to its invocation.

    The config hash covers every setting that changes findings — thresholds,
    sampling, schema expectations, and the rules file contents — so two saved
    reports with equal hashes were produced under the same contract.
    """

    import hashlib
    import json
    import uuid
    from datetime import datetime, timezone

    fingerprint: dict[str, object] = {
        "missing_threshold": args.missing_threshold,
        "drift_threshold": args.drift_threshold,
        "whitespace_check": args.check_whitespace,
        "sensitive_check": getattr(args, "check_sensitive", False),
        "missing_cooccurrence_check": args.check_missing_cooccurrence,
        "missing_cooccurrence_min_count": args.missing_cooccurrence_min_count,
        "sample_rows": args.sample_rows,
        "sample_seed": args.seed,
        "label_column": args.label_column,
        "expected_columns": _parse_columns(args.expected_columns),
        "unique_columns": _parse_columns(args.unique_columns),
        "unique_together": _parse_unique_groups(args.unique_together),
        "reference": args.reference,
        "rules_file": args.rules,
        "rules_profile": args.profile,
        "ks_alpha": args.ks_alpha,
        "ks_threshold": getattr(args, "ks_threshold", 0.0),
        "psi_threshold": getattr(args, "psi_threshold", None),
        "psi_bins": getattr(args, "psi_bins", 10),
        "max_category_share": getattr(args, "max_category_share", None),
        "rare_category_share": getattr(args, "rare_category_share", None),
        "outlier_check": getattr(args, "check_outliers", False),
        "outlier_method": getattr(args, "outlier_method", "iqr"),
        "outlier_threshold": getattr(args, "outlier_threshold", None),
        "outlier_max_ratio": getattr(args, "max_outlier_ratio", 0.0),
        "vif_check": getattr(args, "check_vif", False),
        "vif_threshold": getattr(args, "vif_threshold", DEFAULT_VIF_THRESHOLD),
        "label_leakage_check": getattr(args, "check_label_leakage", False),
        "label_leakage_threshold": getattr(
            args, "label_leakage_threshold", DEFAULT_LABEL_LEAKAGE_THRESHOLD
        ),
        "target_encoding_leakage_check": getattr(
            args, "check_target_encoding_leakage", False
        ),
        "target_encoding_leakage_threshold": getattr(
            args,
            "target_encoding_leakage_threshold",
            DEFAULT_TARGET_ENCODING_LEAKAGE_THRESHOLD,
        ),
    }
    if args.rules:
        fingerprint["rules_sha256"] = hashlib.sha256(
            Path(args.rules).read_bytes()
        ).hexdigest()

    report.audit_id = uuid.uuid4().hex
    report.created_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report.config_hash = hashlib.sha256(
        json.dumps(fingerprint, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def _write_text(path: str, content: str) -> str | None:
    """Write text to a path, creating parent directories.

    Returns an error message instead of raising, so a bad destination ends in a
    one-line diagnostic rather than a traceback.
    """

    destination = Path(path)
    try:
        if destination.parent != Path(""):
            destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")
    except OSError as exc:
        return f"Cannot write report to '{path}': {exc}"
    return None


def _cmd_audit_glob(args: argparse.Namespace) -> int:
    """Audit every dataset matched by a glob pattern and roll the results up."""

    import glob

    matches = sorted(glob.glob(args.pattern))
    if not matches:
        print(f"No files match pattern '{args.pattern}'.", file=sys.stderr)
        return 2

    try:
        rules = _load_rules(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    auditor = DatasetAuditor(
        missing_threshold=args.missing_threshold,
        drift_threshold=args.drift_threshold,
        rules=rules,
    )
    batch = auditor.audit_many(
        matches,
        reference_path=args.reference,
        label_column=args.label_column,
        expected_columns=_parse_columns(args.expected_columns),
        encoding=getattr(args, "encoding", None),
        delimiter=getattr(args, "delimiter", None),
    )
    consistency = batch.consistency() if args.check_consistency else None

    if args.json:
        import json

        payload = json.loads(batch.to_json())
        if consistency is not None:
            payload["consistency"] = consistency
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        width = max(len(path) for path in batch.reports)
        for path, report in batch.reports.items():
            gated = report.gated_issues(args.fail_on)
            over_risk = (
                args.max_risk is not None
                and report.risk_score > args.max_risk
            )
            status = "FAIL" if gated or over_risk else "PASS"
            detail = f"{len(gated)} issue(s)"
            if over_risk:
                detail += f", risk {report.risk_score} > {args.max_risk}"
            print(f"{path:<{width}}  [{status}] {detail}")
        failed = len(batch.gated_paths(args.fail_on))
        summary = f"rollup: {len(batch.reports)} file(s), {failed} failed"
        counts = batch.issue_counts()
        if counts:
            worst = ", ".join(
                f"{check}={count}" for check, count in list(counts.items())[:5]
            )
            summary += f"; worst checks: {worst}"
        print(summary)
        if consistency is not None:
            _print_consistency(consistency)

    if consistency is not None and not consistency["consistent"]:
        return 1
    return batch.exit_code(args.fail_on, max_risk=args.max_risk)


def _print_consistency(consistency: dict[str, object]) -> None:
    """Render the batch column-consistency summary under the rollup table."""

    files = consistency["files"]
    print()
    if len(files) <= 1:
        print("column consistency: no other files to compare against.")
        return
    reference = consistency["reference"]
    print(f"column consistency: {len(files) - 1} file(s) compared against '{reference}'")
    for path, entry in files.items():
        if path == reference:
            continue
        status = "ok" if entry["status"] == "ok" else "DEVIATES"
        detail = "; ".join(entry["details"]) if entry["details"] else "same columns, same order"
        print(f"  {path}: [{status}] {detail}")
    if consistency["consistent"]:
        print("  all files share the same columns in the same order")
    else:
        print("  columns differ between files")


def _cmd_check(args: argparse.Namespace) -> int:
    """Handle the check subcommand (CI-friendly)."""
    try:
        rules = _load_rules(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    auditor = DatasetAuditor(
        missing_threshold=args.missing_threshold,
        drift_threshold=args.drift_threshold,
        rules=rules,
        progress=getattr(args, "progress", None),
        whitespace_check=args.check_whitespace,
        null_pattern_check=args.check_null_patterns,
        null_pattern_threshold=args.null_pattern_threshold,
        sensitive_check=args.check_sensitive,
        max_category_share=getattr(args, "max_category_share", None),
        rare_category_share=getattr(args, "rare_category_share", None),
        missing_cooccurrence_check=args.check_missing_cooccurrence,
        missing_cooccurrence_min_count=args.missing_cooccurrence_min_count,
        missing_cooccurrence_top=args.missing_cooccurrence_top,
        ks_alpha=args.ks_alpha,
        ks_threshold=getattr(args, "ks_threshold", 0.0),
        psi_threshold=getattr(args, "psi_threshold", None),
        psi_bins=getattr(args, "psi_bins", 10),
        outlier_check=getattr(args, "check_outliers", False),
        outlier_method=getattr(args, "outlier_method", "iqr"),
        outlier_threshold=getattr(args, "outlier_threshold", None),
        outlier_max_ratio=getattr(args, "max_outlier_ratio", 0.0),
        vif_check=getattr(args, "check_vif", False),
        vif_threshold=getattr(args, "vif_threshold", DEFAULT_VIF_THRESHOLD),
        label_leakage_check=getattr(args, "check_label_leakage", False),
        label_leakage_threshold=getattr(
            args, "label_leakage_threshold", DEFAULT_LABEL_LEAKAGE_THRESHOLD
        ),
        target_encoding_leakage_check=getattr(
            args, "check_target_encoding_leakage", False
        ),
        target_encoding_leakage_threshold=getattr(
            args,
            "target_encoding_leakage_threshold",
            DEFAULT_TARGET_ENCODING_LEAKAGE_THRESHOLD,
        ),
    )
    report = auditor.audit_file(
        args.data,
        reference_path=None,
        label_column=getattr(args, "label_column", None),
        expected_columns=None,
        unique_columns=None,
        encoding=getattr(args, "encoding", None),
        delimiter=getattr(args, "delimiter", None),
    )

    for path, content in (
        (args.save_json, report.to_json()),
        (args.save_markdown, report.to_markdown()),
        (args.csv_out, report.to_csv()),
        (args.jsonl_out, report.to_jsonl()),
        (args.yaml_out, report.to_yaml()),
    ):
        if not path:
            continue
        error = _write_text(path, content)
        if error:
            print(error, file=sys.stderr)
            return 2

    gated = report.gated_issues(args.fail_on)
    over_risk = args.max_risk is not None and report.risk_score > args.max_risk
    if gated or over_risk:
        if not args.minimal:
            print(report.to_markdown())
        if over_risk and not gated:
            summary = (
                f"[FAIL] risk score {report.risk_score} exceeds the "
                f"--max-risk gate of {args.max_risk}."
            )
        else:
            errors = sum(1 for issue in gated if issue.severity == "error")
            summary = f"[FAIL] {len(gated)} issue(s), {errors} error(s) - check failed."
        print(summary if args.minimal else "\n" + summary, flush=True)
        return 1

    ignored = len(report.blocking_issues) - len(gated)
    warning_note = f" ({ignored} warning(s) below threshold)" if ignored else ""
    if args.minimal:
        print(f"[PASS] 0 issue(s).{warning_note}")
    else:
        print(
            f"[PASS] Dataset '{args.data}' passed the {args.fail_on} gate "
            f"({report.rows} rows, {report.columns} columns).{warning_note}"
        )
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    data = _load(args)
    mem = data.memory_usage(deep=True).sum() / 1024 / 1024
    print(f"Shape:  {data.shape[0]} rows x {data.shape[1]} columns")
    print(f"Memory: {mem:.2f} MB")
    print("Dtypes:")
    for dt, cnt in data.dtypes.value_counts().items():
        print(f"  {dt}: {cnt}")
    return 0


def _cmd_tail(args: argparse.Namespace) -> int:
    data = _load(args)
    print(data.tail(args.rows).to_csv(index=False))
    return 0


def _cmd_unique(args: argparse.Namespace) -> int:
    data = _load(args)
    if args.column not in data.columns:
        print(f"Column '{args.column}' not found.", file=sys.stderr)
        return 1
    counts = data[args.column].astype(str).value_counts().head(args.top)
    table = pd.DataFrame(
        {"Value": [str(v) for v in counts.index], "Count": [int(c) for c in counts.values]}
    )
    _render_table(table, args.format)
    return 0


def _cmd_dtype(args: argparse.Namespace) -> int:
    data = _load(args)
    suggested = DatasetAuditor.infer_optimal_dtypes(data)
    print(f"{'Column':<30} {'Current':<15} {'Suggested':<15}")
    print("-" * 60)
    for col in data.columns:
        cur = str(data[col].dtype)
        sug = suggested.get(col, {}).get("suggested_dtype", cur)
        print(f"{col:<30} {cur:<15} {sug:<15}")
    return 0


def _cmd_shape(args: argparse.Namespace) -> int:
    data = _load(args)
    if getattr(args, "csv", False):
        print(f"{data.shape[0]},{data.shape[1]}")
    else:
        print(f"{data.shape[0]} rows x {data.shape[1]} columns")
    return 0


def _cmd_hist(args: argparse.Namespace) -> int:
    import pandas as pd
    data = _load(args)
    if args.column not in data.columns:
        print(f"Column '{args.column}' not found.", file=sys.stderr)
        return 1
    col = data[args.column].dropna()
    if not pd.api.types.is_numeric_dtype(col):
        print(f"Column '{args.column}' is not numeric.", file=sys.stderr)
        return 1
    if args.bins < 1:
        print(f"--bins must be at least 1 (got {args.bins}).", file=sys.stderr)
        return 2
    if col.empty:
        print(f"Column '{args.column}' has no non-missing values to plot.", file=sys.stderr)
        return 1
    counts, edges = np.histogram(col, bins=args.bins)
    max_count = int(counts.max()) if len(counts) else 0
    max_count = max_count or 1
    bar_width = 40
    block, divider = _bar_glyphs()
    print(f"Histogram for '{args.column}' ({len(col)} values, {args.bins} bins):")
    for i in range(len(counts)):
        pct = counts[i] / max_count
        bar = block * int(pct * bar_width)
        print(f"{edges[i]:>8.2f}-{edges[i+1]:<8.2f} {divider}{bar} {counts[i]}")
    return 0


def _bar_glyphs() -> tuple[str, str]:
    """Return (bar, divider) glyphs the current stdout can actually encode.

    The Windows console defaults to cp1252, which cannot encode the block and
    box-drawing characters, so printing them raised UnicodeEncodeError and the
    histogram died halfway through its header.
    """

    encoding = getattr(sys.stdout, "encoding", None) or "ascii"
    for candidate in (("█", "│"), ("#", "|")):
        try:
            "".join(candidate).encode(encoding)
        except (UnicodeEncodeError, LookupError):
            continue
        return candidate
    return ("#", "|")


def _cmd_correlate(args: argparse.Namespace) -> int:
    data = _load(args)
    numeric = data.select_dtypes(include="number")
    if numeric.empty:
        print("No numeric columns found.", file=sys.stderr)
        return 1
    corr = numeric.corr(method=args.method).round(4)
    # The index carries the row labels, so promote it to a real column.
    table = corr.reset_index().rename(columns={"index": ""})
    _render_table(table, args.format)
    return 0


#: pandas dtype kind -> (JSON Schema type, optional format)
_JSON_SCHEMA_TYPES: dict[str, tuple[str, str | None]] = {
    "b": ("boolean", None),
    "i": ("integer", None),
    "u": ("integer", None),
    "f": ("number", None),
    "M": ("string", "date-time"),
    "m": ("string", "duration"),
    "O": ("string", None),
    "S": ("string", None),
    "U": ("string", None),
}


def _key_strings(series: "pd.Series") -> "pd.Series":
    """Render a key column as strings that compare across dtypes.

    A key column containing a null is read as float64, so a plain astype(str)
    turns 1 into "1.0" and it stops matching a parent key of "1". Integral
    floats are therefore narrowed back to integers before stringifying.
    """

    values = series.dropna()
    if pd.api.types.is_float_dtype(values) and (values == values.round()).all():
        return values.astype("int64").astype(str)
    return values.astype(str)


def _cmd_mmd_drift(args: argparse.Namespace) -> int:
    """Handle the mmd-drift subcommand (kernel two-sample test)."""
    import json

    data = _load(args)
    try:
        reference = DatasetAuditor.load_dataframe(
            args.reference,
            encoding=getattr(args, "encoding", None),
            delimiter=getattr(args, "delimiter", None),
        )
    except (OSError, ValueError) as exc:
        print(f"Cannot read reference dataset '{args.reference}': {exc}", file=sys.stderr)
        return 2
    columns = [c.strip() for c in args.columns.split(",") if c.strip()] if args.columns else None
    try:
        result = DatasetAuditor().mmd_drift_report(
            data,
            reference,
            columns=columns,
            n_permutations=args.permutations,
            alpha=args.alpha,
            max_rows=args.max_rows,
            random_state=args.seed,
            per_column=not args.no_per_column,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(
            f"Kernel MMD two-sample test on {len(result['columns'])} numeric column(s): "
            f"{result['n_reference']} reference vs {result['n_current']} current row(s)"
        )
        print(
            f"MMD^2_u = {result['mmd2']:.4g}, p = {result['p_value']:.4g} "
            f"({result['n_permutations']} permutations, bandwidth {result['bandwidth']:.3g}) -> "
            f"{'DRIFT' if result['drift_detected'] else 'no drift'} at alpha = {result['alpha']:g}"
        )
        if result["per_column"]:
            table = pd.DataFrame(
                [
                    {
                        "column": r["column"],
                        "mmd2": f"{r['mmd2']:.4g}",
                        "p_value": f"{r['p_value']:.4g}",
                        "drift": "yes" if r["drift"] else "no",
                    }
                    for r in result["per_column"]
                ]
            )
            _render_table(table, "table")
        print(result["note"])
    if args.fail_on_drift and result["drift_detected"]:
        return 1
    return 0


def _cmd_distance(args: argparse.Namespace) -> int:
    """Handle the distance subcommand."""
    import json

    data = _load(args)
    try:
        reference = DatasetAuditor.load_dataframe(
            args.reference,
            encoding=getattr(args, "encoding", None),
            delimiter=getattr(args, "delimiter", None),
        )
    except (OSError, ValueError) as exc:
        print(f"Cannot read reference dataset '{args.reference}': {exc}", file=sys.stderr)
        return 2
    columns = [c.strip() for c in args.columns.split(",") if c.strip()] if args.columns else None
    try:
        rows = DatasetAuditor().distribution_distance_report(
            data,
            reference,
            columns=columns,
            bins=args.bins,
            top=args.top,
            js_threshold=args.threshold,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(rows, indent=2, default=str))
    elif not rows:
        print("No shared columns to compare.")
    else:
        table = pd.DataFrame(
            [
                {
                    "column": r["column"],
                    "kind": r["kind"],
                    "js": _format_stat(r["js_distance"]),
                    "hellinger": _format_stat(r["hellinger"]),
                    "tv": _format_stat(r["total_variation"]),
                    "w1_scaled": "-" if r["wasserstein_scaled"] is None else _format_stat(r["wasserstein_scaled"]),
                    "drifted": "yes" if r["drifted"] else "no",
                }
                for r in rows
            ]
        )
        _render_table(table, "table")
    if args.fail_on_drift and any(r["drifted"] for r in rows):
        return 1
    return 0


def _cmd_adversarial(args: argparse.Namespace) -> int:
    """Handle the adversarial subcommand (domain-classifier AUC)."""
    import json

    data = _load(args)
    try:
        reference = DatasetAuditor.load_dataframe(
            args.reference,
            encoding=getattr(args, "encoding", None),
            delimiter=getattr(args, "delimiter", None),
        )
    except (OSError, ValueError) as exc:
        print(f"Cannot read reference dataset '{args.reference}': {exc}", file=sys.stderr)
        return 2

    def _split(text: str | None) -> list[str] | None:
        return [c.strip() for c in text.split(",") if c.strip()] if text else None

    try:
        result = DatasetAuditor().adversarial_validation(
            data,
            reference,
            columns=_split(args.columns),
            exclude=_split(args.exclude),
            folds=args.folds,
            l2=args.l2,
            max_levels=args.max_levels,
            interactions=args.interactions,
            auc_threshold=args.threshold,
            n_permutations=args.permutations,
            top=args.top,
            seed=args.seed,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        verdict = "SHIFT" if result["drifted"] else "no shift"
        line = (
            f"Domain-classifier AUC {_format_stat(result['auc'])} over {result['folds']} folds "
            f"(threshold {result['auc_threshold']}): {verdict}"
        )
        if result["p_value"] is not None:
            line += f", permutation p = {_format_stat(result['p_value'])} ({result['n_permutations']} permutations)"
        print(line)
        table = pd.DataFrame(
            [
                {
                    "column": r["column"],
                    "solo_auc": _format_stat(r["solo_auc"]),
                    "importance": _format_stat(r["importance"]),
                }
                for r in result["columns"]
            ]
        )
        _render_table(table, "table")
        if result["ignored_columns"]:
            print("Ignored (constant or empty): " + ", ".join(result["ignored_columns"]))
    if args.fail_on_shift and result["drifted"]:
        return 1
    return 0


def _cmd_associate(args: argparse.Namespace) -> int:
    """Handle the associate subcommand (Cramér's V pairs)."""
    import json

    data = _load(args)
    columns = [c.strip() for c in args.columns.split(",") if c.strip()] if args.columns else None
    try:
        rows = DatasetAuditor().categorical_association_report(
            data,
            columns=columns,
            top=args.top,
            min_v=args.min_v,
            threshold=args.threshold,
            max_levels=args.max_levels,
            bias_correction=not args.no_bias_correction,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(rows, indent=2, default=str))
    elif not rows:
        print("No eligible categorical pairs found.")
    else:
        table = pd.DataFrame(
            [
                {
                    "column_a": r["column_a"],
                    "column_b": r["column_b"],
                    "cramers_v": _format_stat(r["cramers_v"]),
                    "n": r["n"],
                    "levels_a": r["levels_a"],
                    "levels_b": r["levels_b"],
                    "associated": "yes" if r["associated"] else "no",
                }
                for r in rows
            ]
        )
        _render_table(table, "table")
    if args.fail_on_associated and any(r["associated"] for r in rows):
        return 1
    return 0


def _cmd_fd(args: argparse.Namespace) -> int:
    """Handle the fd subcommand (functional dependencies)."""
    import json

    data = _load(args)
    columns = [c.strip() for c in args.columns.split(",") if c.strip()] if args.columns else None
    try:
        rows = DatasetAuditor().functional_dependency_report(
            data,
            columns=columns,
            top=args.top,
            max_g3=args.max_g3,
            max_determinant_ratio=args.max_determinant_ratio,
            include_all=args.include_all,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(rows, indent=2, default=str))
    elif not rows:
        print("No functional dependencies found.")
    else:
        table = pd.DataFrame(
            [
                {
                    "dependency": f"{r['determinant']} -> {r['dependent']}",
                    "g3": _format_stat(r["g3"]),
                    "violating_rows": r["violating_rows"],
                    "n": r["n"],
                    "levels": f"{r['determinant_levels']} -> {r['dependent_levels']}",
                    "exact": "yes" if r["exact"] else "no",
                    "bijective": "yes" if r["bijective"] else "no",
                    "flagged": "yes" if r["dependency"] else "no",
                }
                for r in rows
            ]
        )
        _render_table(table, "table")
    if args.fail_on_dependency and any(r["dependency"] for r in rows):
        return 1
    return 0


def _cmd_imbalance(args: argparse.Namespace) -> int:
    """Handle the imbalance subcommand (class imbalance report)."""
    import json

    data = _load(args)
    try:
        result = DatasetAuditor().class_imbalance_report(
            data,
            args.target,
            by=args.by,
            beta=args.beta,
            ir_threshold=args.ir_threshold,
            min_count=args.min_count,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(
            f"Class imbalance for '{result['target']}': {result['n_classes']} class(es), "
            f"{result['n_rows']} labelled row(s), {result['n_missing']} missing"
        )
        print(
            f"Imbalance ratio {result['imbalance_ratio']:.2f} ({result['severity']}), "
            f"evenness {result['evenness']:.3f}, Gini-Simpson {result['gini_simpson']:.3f}"
        )
        table = pd.DataFrame(
            [
                {
                    "class": r["class"],
                    "count": r["count"],
                    "share": f"{r['share']:.2%}",
                    "eff_n": f"{r['effective_number']:.1f}",
                    "cb_weight": f"{r['class_balanced_weight']:.3f}",
                    "inv_weight": f"{r['inverse_frequency_weight']:.3f}",
                    "flags": ",".join(f for f, on in (("minority", r["minority"]), ("too_few", r["too_few"])) if on),
                }
                for r in result["classes"]
            ]
        )
        _render_table(table, "table")
        if "by" in result:
            seg = result["by"]
            print(
                f"Label shift across '{seg['column']}': chi2={_format_stat(seg['chi_square'])} "
                f"dof={seg['dof']} p={_format_stat(seg['p_value'])} Cramer's V={_format_stat(seg['cramers_v'])}"
            )
    if args.fail_on_imbalance and result["imbalanced"]:
        return 1
    return 0


def _cmd_complexity(args: argparse.Namespace) -> int:
    """Handle the complexity subcommand (data-complexity measures)."""
    import json

    data = _load(args)
    features = [c.strip() for c in args.features.split(",") if c.strip()] if args.features else None
    try:
        result = DatasetAuditor().data_complexity_report(
            data,
            args.target,
            features=features,
            max_rows=args.max_rows,
            n3_threshold=args.n3_threshold,
            seed=args.seed,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(
            f"Data complexity for '{result['target']}': {result['n_classes']} class(es), "
            f"{len(result['features'])} feature(s), {result['n_rows_used']} row(s) used"
            + (" (sampled)" if result["sampled"] else "")
        )
        descriptions = {
            "F1": "max Fisher discriminant ratio, 1/(1+r)",
            "F2": "volume of overlapping region",
            "F3": "max individual feature efficiency",
            "N1": "MST borderline fraction",
            "N2": "intra/extra NN distance ratio",
            "N3": "leave-one-out 1-NN error",
            "T2": "features per row",
        }
        table = pd.DataFrame(
            [{"measure": m, "value": f"{v:.4f}", "meaning": descriptions[m]} for m, v in result["measures"].items()]
        )
        _render_table(table, "table")
        print(f"Best single feature by Fisher ratio: {result['best_fisher_feature']} (r={_format_stat(result['max_fisher_ratio'])})")
        print("Verdict: " + ("hard to separate" if result["hard_to_separate"] else "classes are reasonably separable")
              + f" (N3 {'>' if result['hard_to_separate'] else '<='} {result['n3_threshold']})")
    if args.fail_on_hard and result["hard_to_separate"]:
        return 1
    return 0


def _cmd_simpson(args: argparse.Namespace) -> int:
    """Handle the simpson subcommand (Simpson's paradox scan)."""
    import json

    data = _load(args)
    try:
        result = DatasetAuditor().simpsons_paradox_report(
            data,
            args.target,
            factors=_parse_columns(args.factors),
            strata=_parse_columns(args.strata),
            min_cell=args.min_cell,
            max_levels=args.max_levels,
            min_effect=args.min_effect,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(
            f"Simpson's paradox scan on target '{result['target']}': "
            f"{result['n_pairs']} factor/stratum pair(s), {result['n_reversals']} reversal(s)"
        )
        rows = result["pairs"] if args.all else [r for r in result["pairs"] if r["reversal"]]
        if rows:
            table = pd.DataFrame(
                [
                    {
                        "factor": f"{r['factor']} ({r['level_b']} vs {r['level_a']})",
                        "stratum": r["stratum"],
                        "aggregate": _format_stat(r["aggregate_effect"]),
                        "adjusted": _format_stat(r["adjusted_effect"]),
                        "reversed_strata": f"{r['reversed_strata']}/{r['n_strata']}",
                        "reversal": "YES" if r["reversal"] else "no",
                    }
                    for r in rows
                ]
            )
            _render_table(table, "table")
    if args.fail_on_reversal and result["n_reversals"] > 0:
        return 1
    return 0


def _cmd_mv_outliers(args: argparse.Namespace) -> int:
    """Handle the mv-outliers subcommand (robust Mahalanobis / FastMCD)."""
    import json

    data = _load(args)
    columns = [c.strip() for c in args.columns.split(",") if c.strip()] if args.columns else None
    try:
        result = DatasetAuditor().multivariate_outlier_report(
            data,
            columns=columns,
            alpha=args.alpha,
            support_fraction=args.support_fraction,
            random_state=args.seed,
            top=args.top,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(
            f"Robust Mahalanobis (FastMCD) on {len(result['columns'])} numeric column(s), "
            f"{result['n_rows']} complete row(s) ({result['n_dropped_rows']} with missing values skipped)"
        )
        print(
            f"cutoff distance = {result['threshold']:.4g} (chi2 {1 - result['alpha']:g} quantile); "
            f"{result['n_outliers']} outlier(s) ({result['outlier_share']:.1%}), "
            f"{len(result['masked'])} masked under the classical distance"
        )
        if result["outliers"]:
            table = pd.DataFrame(
                [
                    {
                        "row": r["index"],
                        "robust_dist": f"{r['robust_distance']:.3f}",
                        "classical_dist": f"{r['classical_distance']:.3f}",
                        "p_value": f"{r['p_value']:.3g}",
                    }
                    for r in result["outliers"]
                ]
            )
            _render_table(table, "table")
    if args.fail_on_outliers and result["n_outliers"]:
        return 1
    return 0


def _cmd_mcar(args: argparse.Namespace) -> int:
    """Handle the mcar subcommand (Little's MCAR test)."""
    import json

    data = _load(args)
    columns = [c.strip() for c in args.columns.split(",") if c.strip()] if args.columns else None
    try:
        result = DatasetAuditor().mcar_test_report(
            data, columns=columns, alpha=args.alpha, top_patterns=args.top
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(f"Little's MCAR test on {len(result['columns'])} numeric column(s), {result['n_rows']} row(s)")
        if result["p_value"] is None:
            print(f"Not applicable: {result['note']}")
        else:
            verdict = "REJECTED (not MCAR)" if result["mcar_rejected"] else "not rejected"
            print(
                f"chi2 = {_format_stat(result['statistic'])}, df = {result['df']}, "
                f"p = {result['p_value']:.4g} -> MCAR {verdict} at alpha = {result['alpha']:g}"
            )
            print(f"{result['n_patterns']} missingness pattern(s); EM iterations: {result['em_iterations']}")
            table = pd.DataFrame(
                [
                    {
                        "missing": ", ".join(r["missing_columns"]) or "(complete)",
                        "rows": r["n"],
                        "share": f"{r['share']:.3f}",
                        "chi2_contribution": _format_stat(r["contribution"]),
                    }
                    for r in result["patterns"]
                ]
            )
            _render_table(table, "table")
    if args.fail_on_reject and result["mcar_rejected"]:
        return 1
    return 0


def _cmd_special_codes(args: argparse.Namespace) -> int:
    """Handle the special-codes subcommand (survey codes left in as measurements)."""
    import json

    data = _load(args)
    try:
        codes = [float(c) for c in _parse_columns(args.codes) or []] if args.codes is not None else None
        result = DatasetAuditor().special_codes_report(
            data, columns=_parse_columns(args.columns), codes=codes, min_samples=args.min_samples
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(f"Survey codes found in {result['n_flagged']} of {result['n_columns']} column(s) checked")
        if result["columns"]:
            table = pd.DataFrame(
                [
                    {
                        "column": r["column"],
                        "codes": ", ".join(f"{c['value']} ({c['count']}x)" for c in r["codes"]),
                        "share": f"{r['coded_share']:.1%}",
                        "real_values": "none" if r["real_min"] is None else f"{r['real_min']:g} to {r['real_max']:g}",
                        "mean": _format_stat(r["mean"]),
                        "mean_without_codes": _format_stat(r["mean_without_codes"]),
                    }
                    for r in result["columns"]
                ]
            )
            _render_table(table, "table")
            print("Look each code up in the codebook first: most mean a missing answer, but some mean zero (88 is 'none' in BRFSS).")
    if args.fail_on_codes and result["n_flagged"]:
        return 1
    return 0


def _cmd_label_issues(args: argparse.Namespace) -> int:
    """Handle the label-issues subcommand (confident learning)."""
    import json

    data = _load(args)
    try:
        probs = pd.read_csv(args.probs)
        result = DatasetAuditor().label_issues_report(
            data, args.label, probs, method=args.method, top=args.top
        )
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(
            f"Confident learning ({result['method']}) on {result['n_rows']} row(s), "
            f"{len(result['classes'])} class(es)"
        )
        print(
            f"Estimated label noise: {result['noise_rate']:.2%}; "
            f"{result['n_issues']} likely label issue(s) ({result['issue_share']:.2%} of rows)"
        )
        _render_table(pd.DataFrame(result["per_class"]), "table")
        if result["issues"]:
            print("Most suspicious rows (lowest normalized margin first):")
            _render_table(pd.DataFrame(result["issues"]), "table")
    if args.fail_on_issues and result["n_issues"] > 0:
        return 1
    return 0


def _cmd_privacy(args: argparse.Namespace) -> int:
    """Handle the privacy subcommand (k-anonymity / l-diversity / t-closeness)."""
    import json

    data = _load(args)
    qi = [c.strip() for c in args.qi.split(",") if c.strip()]
    sensitive = [c.strip() for c in args.sensitive.split(",") if c.strip()] if args.sensitive else None
    try:
        result = DatasetAuditor().privacy_risk_report(
            data, qi, sensitive=sensitive, k=args.k, l=args.l, t=args.t, top=args.top
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(
            f"{result['n_rows']} row(s) in {result['n_classes']} equivalence class(es) over "
            f"{', '.join(result['quasi_identifiers'])}"
        )
        print(
            f"k-anonymity: {result['k_anonymity']} (required {result['k']}: "
            f"{'ok' if result['satisfies_k'] else 'VIOLATED'}); "
            f"{result['n_violating_rows']} row(s) in classes smaller than k "
            f"({result['violating_share']:.2%}); {result['n_unique_rows']} unique row(s)"
        )
        print(
            f"Prosecutor re-identification risk: max {result['prosecutor_risk_max']:.4f}, "
            f"mean {result['prosecutor_risk_mean']:.4f}"
        )
        if result["sensitive"]:
            _render_table(pd.DataFrame(result["sensitive"]), "table")
        if result["classes"]:
            print("Riskiest equivalence classes (smallest first):")
            table = pd.DataFrame(
                [
                    {
                        **{f"qi:{k}": v for k, v in c["quasi_identifiers"].items()},
                        "size": c["size"],
                        "risk": c["risk"],
                        "violates_k": "yes" if c["violates_k"] else "no",
                    }
                    for c in result["classes"]
                ]
            )
            _render_table(table, "table")
    if args.fail_on_violation and not result["satisfies_all"]:
        return 1
    return 0


def _cmd_near_dups(args: argparse.Namespace) -> int:
    """Handle the near-dups subcommand (MinHash LSH near-duplicate rows)."""
    import json

    data = _load(args)
    split = lambda v: [c.strip() for c in v.split(",") if c.strip()] if v else None  # noqa: E731
    try:
        result = DatasetAuditor().near_duplicates_report(
            data,
            columns=split(args.columns),
            text_columns=split(args.text_columns),
            threshold=args.threshold,
            num_perm=args.num_perm,
            shingle_size=args.shingle_size,
            method="exact" if args.exact else "lsh",
            seed=args.seed,
            top=args.top,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        layout = (
            f"LSH {result['bands']} bands x {result['rows_per_band']} rows"
            if result["method"] == "lsh" else "exact all-pairs"
        )
        print(
            f"{result['n_rows']} row(s), {result['n_distinct_rows']} distinct; Jaccard >= {result['threshold']} "
            f"({layout}); text columns: {', '.join(result['text_columns']) or 'none'}"
        )
        print(
            f"{result['n_near_duplicate_pairs']} near-duplicate pair(s) from {result['n_candidate_pairs']} candidate(s); "
            f"{result['n_clusters']} cluster(s) covering {result['n_rows_in_clusters']} row(s) "
            f"({result['near_duplicate_share']:.2%})"
        )
        if result["pairs"]:
            table = pd.DataFrame(
                [
                    {
                        "left": p["left"],
                        "right": p["right"],
                        "jaccard": p["jaccard"],
                        "differs_in": ", ".join(p["differing_columns"]) or "-",
                    }
                    for p in result["pairs"]
                ]
            )
            _render_table(table, "table")
    if args.fail_on_duplicates and result["n_near_duplicate_pairs"] > 0:
        return 1
    return 0


def _cmd_refs(args: argparse.Namespace) -> int:
    """Handle the refs subcommand."""
    child = _load(args)
    parent_key = args.parent_key or args.key

    if args.key not in child.columns:
        print(f"Column '{args.key}' not found in child dataset.", file=sys.stderr)
        return 2
    try:
        parent = DatasetAuditor.load_dataframe(
            args.parent,
            encoding=getattr(args, "encoding", None),
            delimiter=getattr(args, "delimiter", None),
        )
    except (OSError, ValueError) as exc:
        print(f"Cannot read parent dataset '{args.parent}': {exc}", file=sys.stderr)
        return 2
    if parent_key not in parent.columns:
        print(f"Column '{parent_key}' not found in parent dataset.", file=sys.stderr)
        return 2

    child_values = _key_strings(child[args.key])
    parent_values = set(_key_strings(parent[parent_key]))

    orphan_mask = ~child_values.isin(parent_values)
    orphan_rows = int(orphan_mask.sum())
    orphan_values = sorted(set(child_values[orphan_mask]))

    null_keys = int(child[args.key].isna().sum())
    duplicate_parent = int(parent[parent_key].dropna().duplicated().sum())

    print(f"Child   : {args.data} ({len(child)} rows, key '{args.key}')")
    print(f"Parent  : {args.parent} ({len(parent)} rows, key '{parent_key}')")
    print("-" * 60)
    print(f"{'Rows with a key':<28}{len(child_values):>10}")
    print(f"{'Null keys':<28}{null_keys:>10}")
    print(f"{'Orphaned rows':<28}{orphan_rows:>10}")
    print(f"{'Distinct orphaned values':<28}{len(orphan_values):>10}")
    if duplicate_parent:
        print(f"{'Duplicate parent keys':<28}{duplicate_parent:>10}  <-- parent key is not unique")

    if orphan_values:
        print()
        print(f"Orphaned values (first {min(args.show, len(orphan_values))}):")
        for value in orphan_values[: args.show]:
            print(f"  {value}")
        if len(orphan_values) > args.show:
            print(f"  ... and {len(orphan_values) - args.show} more")
    else:
        print()
        print("No orphaned keys: every child key is present in the parent.")

    if args.fail_on_orphans and (orphan_rows or duplicate_parent):
        return 1
    return 0


def _item_key(issue: dict) -> str:
    """Stable identity for an audit finding across two saved reports."""
    return f"{issue.get('check', '')}:{issue.get('column') or ''}"


def _cmd_diff(args: argparse.Namespace) -> int:
    """Handle the diff subcommand."""
    import json

    reports = {}
    for label, path in (("baseline", args.baseline), ("current", args.current)):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                reports[label] = json.load(handle)
        except OSError as exc:
            print(f"Cannot read {label} report '{path}': {exc}", file=sys.stderr)
            return 2
        except json.JSONDecodeError as exc:
            print(
                f"{label.capitalize()} report '{path}' is not valid JSON: {exc}. "
                "Reports come from `audit --save-json`.",
                file=sys.stderr,
            )
            return 2

    before, after = reports["baseline"], reports["current"]

    def _num(report: dict, key: str) -> float:
        value = report.get(key, 0)
        return float(value) if isinstance(value, (int, float)) else 0.0

    metric_keys = ("quality_score", "rows", "columns", "duplicate_rows", "missing_cells")
    metrics: dict[str, dict[str, object]] = {}
    regressed = False
    for key in metric_keys:
        old, new = _num(before, key), _num(after, key)
        delta = new - old
        # Higher is better for quality_score; for the rest, higher is worse.
        if key == "quality_score":
            worse = delta < 0
        else:
            worse = delta > 0 and key in {"duplicate_rows", "missing_cells"}
        metrics[str(key)] = {
            "baseline": old,
            "current": new,
            "change": delta,
            "worsened": worse,
        }
        regressed = regressed or worse

    old_issues = {_item_key(i) for i in before.get("issues", [])}
    new_issues = {_item_key(i) for i in after.get("issues", [])}
    added = sorted(new_issues - old_issues)
    resolved = sorted(old_issues - new_issues)
    regressed = regressed or bool(added)

    before_columns = set(before.get("column_profiles", {}))
    after_columns = set(after.get("column_profiles", {}))
    dropped = sorted(before_columns - after_columns)
    gained = sorted(after_columns - before_columns)
    regressed = regressed or bool(dropped)

    if args.json:
        payload = {
            "metrics": metrics,
            "issues": {
                "baseline_count": len(old_issues),
                "current_count": len(new_issues),
                "added": added,
                "resolved": resolved,
            },
            "schema_changes": {"dropped": dropped, "gained": gained},
            "regression_detected": regressed,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        if args.fail_on_regression and regressed:
            return 1
        return 0

    print(f"{'Metric':<20}{'baseline':>12}{'current':>12}{'change':>12}")
    print("-" * 56)
    for key in metric_keys:
        m = metrics[str(key)]
        marker = "  <-- worse" if m["worsened"] else ""
        print(f"{key:<20}{m['baseline']:>12.0f}{m['current']:>12.0f}{m['change']:>+12.0f}{marker}")

    print()
    print(f"Issues: {len(old_issues)} -> {len(new_issues)} "
          f"({len(added)} added, {len(resolved)} resolved)")
    for key in added:
        print(f"  + {key}")
    for key in resolved:
        print(f"  - {key}")

    if dropped or gained:
        print()
        print("Schema changes:")
        for column in dropped:
            print(f"  - {column} (dropped)")
        for column in gained:
            print(f"  + {column} (new)")

    if args.fail_on_regression and regressed:
        return 1
    return 0


def _load_report_json(path: str) -> dict | None:
    """Load a saved audit-report JSON. Returns None on error (printing a message)."""
    import json

    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as exc:
        print(f"Cannot read report '{path}': {exc}", file=sys.stderr)
        return None
    except json.JSONDecodeError as exc:
        print(
            f"Report '{path}' is not valid JSON: {exc}. "
            "Reports come from `audit --save-json`.",
            file=sys.stderr,
        )
        return None


def _cmd_profile_diff(args: argparse.Namespace) -> int:
    """Compare two saved reports' column profiles side by side."""
    from dataset_audit_kit.core import AuditReport

    before_dict = _load_report_json(args.baseline)
    after_dict = _load_report_json(args.current)
    if before_dict is None or after_dict is None:
        return 2

    before = AuditReport(
        rows=before_dict.get("rows", 0),
        columns=before_dict.get("columns", 0),
        duplicate_rows=before_dict.get("duplicate_rows", 0),
        missing_cells=before_dict.get("missing_cells", 0),
        missingness=before_dict.get("missingness", {}),
        label_distribution=before_dict.get("label_distribution", {}),
        drift_scores=before_dict.get("drift_scores", {}),
        column_profiles=before_dict.get("column_profiles", {}),
        issues=[],
        risk_score=before_dict.get("risk_score", 0.0),
        audit_id=before_dict.get("audit_id"),
        created_utc=before_dict.get("created_utc"),
        config_hash=before_dict.get("config_hash"),
    )
    after = AuditReport(
        rows=after_dict.get("rows", 0),
        columns=after_dict.get("columns", 0),
        duplicate_rows=after_dict.get("duplicate_rows", 0),
        missing_cells=after_dict.get("missing_cells", 0),
        missingness=after_dict.get("missingness", {}),
        label_distribution=after_dict.get("label_distribution", {}),
        drift_scores=after_dict.get("drift_scores", {}),
        column_profiles=after_dict.get("column_profiles", {}),
        issues=[],
        risk_score=after_dict.get("risk_score", 0.0),
        audit_id=after_dict.get("audit_id"),
        created_utc=after_dict.get("created_utc"),
        config_hash=after_dict.get("config_hash"),
    )

    columns = args.columns.split(",") if args.columns else None
    rows = before.profile_diff(
        after,
        columns=columns,
        include_categorical=not args.numeric_only,
    )
    if not rows:
        print("No shared columns to compare.")
        return 0

    if args.json:
        import json
        print(json.dumps(rows, indent=2, default=str))
        return 0

    import csv
    import io
    if args.csv:
        if rows:
            fieldnames = list(rows[0])
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: ("" if v is None else str(v)) for k, v in row.items()})
            print(buf.getvalue().rstrip("\r\n"))
        return 0

    headers = list(rows[0])
    widths = {h: len(h) for h in headers}
    formatted = []
    for row in rows:
        line = []
        display = {}
        for key in headers:
            value = row.get(key)
            text = "" if value is None else str(value)
            display[key] = text
            widths[key] = max(widths[key], len(text))
        formatted.append(display)

    header_line = " | ".join(h.ljust(widths[h]) for h in headers)
    sep_line = "-+-".join("-" * widths[h] for h in headers)
    print(header_line)
    print(sep_line)
    for display in formatted:
        print(" | ".join(display[h].ljust(widths[h]) for h in headers))
    return 0
    """Identify an issue by what it is about, not by its wording."""
    check = issue.get("check", "?")
    column = issue.get("column")
    severity = issue.get("severity", "?")
    return f"[{severity}] {check}" + (f" on '{column}'" if column else "")


def _cmd_schema(args: argparse.Namespace) -> int:
    """Handle the schema subcommand."""
    import json

    data = _load(args)

    properties: dict[str, dict[str, object]] = {}
    required: list[str] = []

    for column in data.columns:
        series = data[column]
        json_type, json_format = _JSON_SCHEMA_TYPES.get(series.dtype.kind, ("string", None))

        has_missing = bool(series.isna().any())
        # A column with gaps must admit null; one without becomes required.
        entry: dict[str, object] = {
            "type": [json_type, "null"] if has_missing else json_type
        }
        if json_format:
            entry["format"] = json_format
        if not has_missing:
            required.append(str(column))

        # Enumerate genuinely low-cardinality string columns; anything wider is
        # data rather than a closed set.
        if json_type == "string" and json_format is None:
            values = series.dropna().unique()
            if 0 < len(values) <= 20 and len(values) < len(series):
                entry["enum"] = sorted(str(value) for value in values)

        properties[str(column)] = entry

    schema: dict[str, object] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": args.title or Path(args.data).stem,
        "description": f"Schema inferred from {Path(args.data).name} ({len(data)} rows).",
        "type": "object",
        "properties": properties,
    }
    if required:
        schema["required"] = required

    print(json.dumps(schema, indent=args.indent, sort_keys=False))
    return 0


def _cmd_validate_config(args: argparse.Namespace) -> int:
    """Check a rules file end to end without auditing a dataset.

    Exit 0 means the file parses, the requested profile exists, and every
    pattern, date format, and dtype will behave as written. Problems print
    one actionable line each and exit 1; an unreadable file exits 2.
    """

    import json
    import re

    try:
        rules = ValidationRules.from_json(args.rules_file, profile=args.profile)
    except OSError as exc:
        print(f"Cannot read rules file '{args.rules_file}': {exc}", file=sys.stderr)
        return 2
    except json.JSONDecodeError as exc:
        print(f"'{args.rules_file}' is not valid JSON: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Invalid rules in '{args.rules_file}': {exc}", file=sys.stderr)
        return 1

    findings = []
    for column, rule in sorted(rules.columns.items()):
        if rule.dtype is not None and rule.dtype not in {"numeric", "categorical", "string"}:
            findings.append(
                f"{column}: dtype '{rule.dtype}' is not one of "
                "numeric, categorical, string"
            )
        if rule.pattern is not None:
            try:
                re.compile(rule.pattern)
            except re.error as exc:
                findings.append(f"{column}: pattern does not compile: {exc}")
        if rule.date_formats is not None or rule.date_format is not None:
            for fmt in DatasetAuditor._effective_date_formats(rule):
                try:
                    DatasetAuditor._validate_date_format(fmt)
                except ValueError as exc:
                    findings.append(f"{column}: invalid date_format ({exc})")

    if findings:
        print(f"Invalid rules in '{args.rules_file}':", file=sys.stderr)
        for finding in findings:
            print(f"  - {finding}", file=sys.stderr)
        return 1

    selected = f" (profile '{args.profile}')" if args.profile else ""
    print(
        f"OK{selected}: {len(rules.columns)} column rule(s), "
        f"{len(rules.cross)} cross-column rule(s)."
    )
    return 0


def _cmd_infer_rules(args: argparse.Namespace) -> int:
    """Infer per-column validation rules and print them as JSON."""

    import json

    try:
        rules = ValidationRules.infer(
            _load(args),
            max_categories=args.max_categories,
            missing_tolerance=args.missing_tolerance,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(rules.to_dict(), indent=2, sort_keys=True))
    return 0




def _cmd_emit_config(args: argparse.Namespace) -> int:
    """Emit a starter rules JSON template with examples and comments."""

    import json

    template = _build_config_template(with_profiles=args.with_profiles, minimal=args.minimal)

    if args.output:
        from pathlib import Path
        path = Path(args.output)
        if path.parent != Path(""):
            path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(template, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        print(f"Template written to {path}", file=sys.stderr)
    else:
        print(json.dumps(template, indent=2, sort_keys=False))
    return 0


def _build_config_template(*, with_profiles: bool, minimal: bool) -> dict:
    """Build a starter rules JSON template."""

    if minimal:
        return _minimal_template()

    template = {
        # Per-column validation rules. Each key is a column name.
        # See https://github.com/Muhtasim-Munif-Fahim/dataset-audit-kit for full docs.
        "age": {
            # Expected data type: "numeric", "categorical", or "string"
            "dtype": "numeric",
            # Minimum allowed value (numeric columns only)
            "min_value": 0,
            # Maximum allowed value (numeric columns only)
            "max_value": 120,
            # False makes the bounds exclusive (boundary values are flagged)
            "min_inclusive": True,
            "max_inclusive": True,
            # Accept values within this distance of a bound (floating-point slack)
            "value_tolerance": 0.0,
            # Maximum allowed fraction of missing values (0.0 to 1.0)
            "max_missing_ratio": 0.05,
            # Maximum allowed fraction of IQR outliers (0.0 to 1.0)
            "max_outlier_ratio": 0.10,
            # Maximum allowed drift score when a reference dataset is supplied
            "max_drift": 0.20,
        },
        "category": {
            "dtype": "categorical",
            # List of allowed values. Values outside this set are flagged.
            "allowed_values": ["A", "B", "C"],
            # When true, allowed-value matching ignores letter case
            "ignore_case": False,
            "max_missing_ratio": 0.02,
            # Minimum/maximum number of unique values allowed
            "min_unique": 2,
            "max_unique": 10,
        },
        "code": {
            "dtype": "string",
            # Regular expression that every non-missing value must fully match
            "pattern": "^[A-Z]{3}-\\d{4}$",
            # Minimum/maximum string length
            "min_length": 3,
            "max_length": 20,
            "max_missing_ratio": 0.0,
        },
        "event_date": {
            "dtype": "string",
            # strptime format that every non-missing value must parse as a datetime
            "date_format": "%Y-%m-%d",
            # Several formats tried in order when a column mixes representations;
            # supersedes date_format when both are present.
            # "date_formats": ["%Y-%m-%d", "%d/%m/%Y"],
            # Earliest and latest allowed dates (parseable date strings)
            "min_date": "2020-01-01",
            "max_date": "2030-12-31",
            # Flag values dated after the current date
            "no_future_dates": False,
            "max_missing_ratio": 0.01,
        },
        "score": {
            "dtype": "numeric",
            "min_value": 0.0,
            "max_value": 100.0,
            "max_missing_ratio": 0.05,
            "max_outlier_ratio": 0.05,
            # Alternative to the IQR rule: count outliers beyond quantile fences.
            # "percentile_fences": [0.01, 0.99],
            # Z-score outlier flagging: numeric values more than N population
            # standard deviations from the mean are flagged.
            # "max_zscore": 3.0,
        },
        # Relational constraints between pairs of columns (optional)
        "cross": [
            {
                "left": "start_date",
                "op": "le",  # one of: le, lt, ge, gt, eq, ne
                "right": "end_date",
                "missing_ok": True
            },
            {
                "left": "quantity",
                "op": "le",
                "right": "max_quantity",
                "missing_ok": False
            }
        ],
    }

    if with_profiles:
        template = {
            "profiles": {
                "strict": {
                    "age": {"dtype": "numeric", "min_value": 18, "max_value": 99, "max_missing_ratio": 0.0},
                    "email": {"dtype": "string", "pattern": "^[^@]+@[^@]+\\.[^@]+$", "max_missing_ratio": 0.0},
                    "status": {"dtype": "categorical", "allowed_values": ["active", "inactive"], "ignore_case": True},
                },
                "lenient": {
                    "age": {"dtype": "numeric", "min_value": 0, "max_value": 120, "max_missing_ratio": 0.10},
                    "email": {"dtype": "string", "max_missing_ratio": 0.20},
                    "status": {"dtype": "categorical", "allowed_values": ["active", "inactive", "pending"], "ignore_case": True},
                },
            }
        }

    return template


def _minimal_template() -> dict:
    """Return a minimal template without comments."""
    return {
        "column_name": {
            "dtype": "numeric|categorical|string",
            "min_value": 0,
            "max_value": 100,
            "min_inclusive": True,
            "max_inclusive": True,
            "value_tolerance": 0.0,
            "allowed_values": ["A", "B"],
            "ignore_case": False,
            "max_missing_ratio": 0.05,
            "pattern": "^[A-Z]+$",
            "min_length": 1,
            "max_length": 50,
            "date_format": "%Y-%m-%d",
            "min_unique": 1,
            "max_unique": 20,
            "max_outlier_ratio": 0.10,
            "max_drift": 0.20,
            "max_zscore": 3.0,
        },
        "cross": [
            {"left": "col_a", "op": "le", "right": "col_b", "missing_ok": True}
        ]
    }

def _cmd_rename(args: argparse.Namespace) -> int:
    """Handle the rename subcommand."""
    mapping: dict[str, str] = {}
    for pair in args.map:
        if "=" not in pair:
            print(f"Invalid --map value '{pair}'; expected OLD=NEW.", file=sys.stderr)
            return 2
        old, new = pair.split("=", 1)
        old, new = old.strip(), new.strip()
        if not old or not new:
            print(f"Invalid --map value '{pair}'; both sides must be non-empty.", file=sys.stderr)
            return 2
        mapping[old] = new

    output = Path(args.output)
    if output.exists() and not args.force:
        print(f"Refusing to overwrite existing file '{output}'; pass --force.", file=sys.stderr)
        return 2

    data = _load(args)

    unknown = [old for old in mapping if old not in data.columns]
    if unknown:
        print(f"Column(s) not found in dataset: {unknown}", file=sys.stderr)
        return 2

    renamed = data.rename(columns=mapping)
    duplicates = renamed.columns[renamed.columns.duplicated()].tolist()
    if duplicates:
        print(f"Refusing to write: rename would create duplicate column(s) {duplicates}.", file=sys.stderr)
        return 2

    suffix = DatasetAuditor._data_suffix(output)
    if suffix == ".csv":
        renamed.to_csv(output, index=False)
    elif suffix == ".tsv":
        renamed.to_csv(output, sep="\t", index=False)
    elif suffix in {".jsonl", ".ndjson"}:
        renamed.to_json(output, orient="records", lines=True)
    elif suffix == ".parquet":
        renamed.to_parquet(output, index=False)
    else:
        print(f"Unsupported output format '{suffix}'. Use .csv, .tsv, .jsonl or .parquet.", file=sys.stderr)
        return 2

    for old, new in mapping.items():
        print(f"{old} -> {new}")
    print(f"Wrote {len(renamed)} rows to {output}")
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    """Handle the profile subcommand."""
    data = _load(args)
    if args.column not in data.columns:
        available = ", ".join(map(str, list(data.columns)[:10]))
        print(f"Column '{args.column}' not found. Available: {available}", file=sys.stderr)
        return 2

    series = data[args.column]
    total = len(series)
    non_null = series.dropna()

    def _row(label: str, value: object) -> None:
        print(f"{label:<24}{value}")

    print(f"Column: {args.column}")
    print("=" * 56)
    _row("Dtype", series.dtype)
    _row("Rows", f"{total:,}")
    _row("Non-null", f"{len(non_null):,}")
    missing = total - len(non_null)
    _row("Missing", f"{missing:,} ({missing / total:.1%})" if total else "0")
    _row("Unique", f"{int(series.nunique(dropna=True)):,}")
    if total:
        _row("Cardinality ratio", f"{series.nunique(dropna=True) / total:.3f}")
    _row("Memory", _human_bytes(int(series.memory_usage(deep=True))))

    if non_null.empty:
        print()
        print("Column is entirely missing.")
        return 0

    if pd.api.types.is_numeric_dtype(series):
        print()
        print("Distribution")
        print("-" * 56)
        described = non_null.describe()
        for key in ("mean", "std", "min", "25%", "50%", "75%", "max"):
            if key in described:
                _row(key, f"{described[key]:.6g}")
        _row("zeros", f"{int((non_null == 0).sum()):,}")
        _row("negatives", f"{int((non_null < 0).sum()):,}")
    else:
        print()
        print(f"Top {args.top} values")
        print("-" * 56)
        counts = non_null.value_counts().head(args.top)
        for value, count in counts.items():
            share = count / len(non_null)
            print(f"{str(value)[:29]:<30}{int(count):>8}{share:>9.1%}")

    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    """Handle the stats subcommand."""
    data = _load(args)
    rows, cols = data.shape
    cells = rows * cols

    numeric = data.select_dtypes(include="number").shape[1]
    datetime_cols = data.select_dtypes(include="datetime").shape[1]
    boolean = data.select_dtypes(include="bool").shape[1]
    other = cols - numeric - datetime_cols - boolean

    missing = int(data.isna().sum().sum())
    duplicates = int(data.duplicated().sum())
    constant = [c for c in data.columns if data[c].nunique(dropna=False) <= 1]
    memory = int(data.memory_usage(deep=True).sum())

    def _row(label: str, value: object) -> None:
        print(f"{label:<26}{value}")

    _row("Rows", f"{rows:,}")
    _row("Columns", f"{cols:,}")
    _row("Cells", f"{cells:,}")
    _row("Memory", _human_bytes(memory))
    print()
    _row("Numeric columns", numeric)
    _row("Datetime columns", datetime_cols)
    _row("Boolean columns", boolean)
    _row("Other columns", other)
    print()
    _row("Missing cells", f"{missing:,} ({missing / cells:.1%})" if cells else "0")
    _row("Rows with any missing", f"{int(data.isna().any(axis=1).sum()):,}")
    _row("Duplicate rows", f"{duplicates:,}")
    _row("Constant columns", f"{len(constant)}" + (f" ({', '.join(map(str, constant[:5]))})" if constant else ""))
    return 0


def _human_bytes(size: int) -> str:
    """Render a byte count in the largest unit that keeps it above 1."""
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} GB"


def _cmd_missing(args: argparse.Namespace) -> int:
    """Handle the missing subcommand."""
    data = _load(args)
    rows = len(data)
    if rows == 0:
        print("Dataset has no rows.")
        return 0

    counts = data.isna().sum().sort_values(ascending=False)
    total_missing = int(counts.sum())

    print(f"{'Column':<30}{'Missing':>10}{'Percent':>10}")
    print("-" * 50)
    shown = 0
    for column, count in counts.items():
        count = int(count)
        ratio = count / rows
        if not args.all and (count == 0 or ratio <= args.threshold):
            continue
        print(f"{str(column)[:29]:<30}{count:>10}{ratio:>9.1%}")
        shown += 1

    if shown == 0:
        print("(no columns above the threshold)")

    print("-" * 50)
    cells = rows * len(data.columns)
    overall = total_missing / cells if cells else 0.0
    print(f"{'TOTAL':<30}{total_missing:>10}{overall:>9.1%}")
    print()
    print(
        f"{rows} rows x {len(data.columns)} columns; "
        f"{int((data.isna().any(axis=1)).sum())} row(s) have at least one missing value."
    )
    return 0


def _cmd_cardinality(args: argparse.Namespace) -> int:
    """Handle the cardinality subcommand."""
    if args.top <= 0:
        print("--top must be a positive integer")
        return 1
    if not 0.0 <= args.min_unique_ratio <= 1.0:
        print("--min-unique-ratio must be between 0 and 1")
        return 1

    data = _load(args)
    report = DatasetAuditor().audit_dataframe(data)
    rows = report.cardinality_report(
        top=args.top,
        min_unique_ratio=args.min_unique_ratio,
        include=tuple(args.include) if args.include else None,
    )

    if args.json:
        import json

        print(json.dumps(rows, indent=2))
        return 0

    if not rows:
        print("(no columns matched)")
        return 0

    print(f"{'Column':<30}{'Cardinality':>13}{'Unique':>9}{'Ratio':>9}{'Dtype':>13}")
    print("-" * 74)
    for row in rows:
        print(
            f"{str(row['column'])[:29]:<30}"
            f"{str(row['cardinality']):>13}"
            f"{int(row['unique']):>9}"
            f"{float(row['unique_ratio']):>9.2%}"
            f"{str(row['dtype']):>13}"
        )
    print("-" * 74)

    # The two labels that should usually leave the feature set before modeling.
    droppable = [r["column"] for r in rows if r["cardinality"] in {"constant", "identifier"}]
    if droppable:
        print(f"{len(droppable)} column(s) are constant or identifier-like: {', '.join(map(str, droppable))}")
    return 0


def _cmd_dtype_summary(args: argparse.Namespace) -> int:
    """Handle the dtype-summary subcommand."""
    if args.top <= 0:
        print("--top must be a positive integer")
        return 1

    data = _load(args)
    report = DatasetAuditor().audit_dataframe(data)
    rows = report.dtype_summary(top=args.top)

    if args.json:
        import json

        print(json.dumps(rows, indent=2))
        return 0

    if not rows:
        print("(no columns found)")
        return 0

    print(f"{'Dtype':<20}{'Count':>8}{'Columns'}")
    print("-" * 80)
    for row in rows:
        cols = ", ".join(str(c) for c in row["columns"])
        print(f"{str(row['dtype']):<20}{int(row['column_count']):>8}{cols}")
    print("-" * 80)
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    """Handle the optimize subcommand."""
    if args.min_saved_bytes < 0:
        print("--min-saved-bytes must be a non-negative integer")
        return 1

    data = _load(args)
    report = DatasetAuditor.memory_optimization_report(
        data, min_saved_bytes=args.min_saved_bytes
    )

    if args.out:
        converted, _ = DatasetAuditor.apply_optimal_dtypes(data)
        converted.to_csv(args.out, index=False)

    if args.json:
        import json

        print(json.dumps(report, indent=2))
        return 0

    columns = report["columns"]
    if not columns:
        print("(no columns above the saving threshold)")
    else:
        print(f"{'Column':<26}{'Current':>12}{'Optimized':>12}{'Saved':>12}{'Pct':>8}")
        print("-" * 70)
        for row in columns:
            print(
                f"{str(row['column'])[:25]:<26}"
                f"{str(row['current_dtype'])[:11]:>12}"
                f"{str(row['optimized_dtype'])[:11]:>12}"
                f"{_human_bytes(int(row['saved_bytes'])):>12}"
                f"{float(row['saved_ratio']):>8.1%}"
            )
        print("-" * 70)

    print(
        f"{_human_bytes(int(report['current_bytes']))} -> "
        f"{_human_bytes(int(report['optimized_bytes']))} "
        f"({_human_bytes(int(report['saved_bytes']))} saved, "
        f"{float(report['saved_ratio']):.1%})"
    )
    for column, reason in report["skipped"].items():
        print(f"skipped {column}: {reason}")
    if args.out:
        print(f"Wrote optimized dataset to {args.out}")
    return 0


def _human_bytes(size: int) -> str:
    """Format a byte count for the optimize table."""
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if abs(value) < 1024.0 or unit == "GB":
            return f"{value:.0f}{unit}" if unit == "B" else f"{value:.1f}{unit}"
        value /= 1024.0
    return f"{value:.1f}GB"


def _cmd_describe(args: argparse.Namespace) -> int:
    """Handle the describe subcommand."""
    data = _load(args)

    numeric = data.select_dtypes(include="number")
    categorical = data.select_dtypes(exclude="number")

    if args.include == "numeric":
        categorical = categorical.iloc[:, :0]
    elif args.include == "categorical":
        numeric = numeric.iloc[:, :0]

    if numeric.empty and categorical.empty:
        print("No columns to describe.")
        return 0

    if not numeric.empty:
        print("Numeric columns")
        print("-" * 78)
        print(f"{'Column':<22}{'count':>8}{'mean':>12}{'std':>12}{'min':>12}{'max':>12}")
        for column in numeric.columns:
            series = numeric[column]
            print(
                f"{str(column)[:21]:<22}{int(series.count()):>8}"
                f"{series.mean():>12.4g}{series.std():>12.4g}"
                f"{series.min():>12.4g}{series.max():>12.4g}"
            )

    if not categorical.empty:
        if not numeric.empty:
            print()
        print("Categorical columns")
        print("-" * 78)
        print(f"{'Column':<22}{'count':>8}{'unique':>10}{'top':>20}{'freq':>10}")
        for column in categorical.columns:
            series = categorical[column].dropna()
            if series.empty:
                print(f"{str(column)[:21]:<22}{0:>8}{0:>10}{'-':>20}{'-':>10}")
                continue
            counts = series.value_counts()
            print(
                f"{str(column)[:21]:<22}{int(series.count()):>8}"
                f"{int(series.nunique()):>10}{str(counts.index[0])[:19]:>20}"
                f"{int(counts.iloc[0]):>10}"
            )

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # `rename` takes --output as its destination file, so it is not a redirect.
    redirect = getattr(args, "output", None) if args.command not in {"rename", "emit-config"} else None
    if redirect:
        import contextlib

        try:
            handle = open(redirect, "w", encoding="utf-8", newline="")
        except OSError as exc:
            print(f"Cannot write to '{redirect}': {exc}", file=sys.stderr)
            return 2
        with handle, contextlib.redirect_stdout(handle):
            return _dispatch(args, parser)
    return _dispatch(args, parser)


def _dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:

    if getattr(args, "version", False):
        from . import __version__
        print(f"dataset-audit-kit v{__version__} (Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro})")
        return 0

    if args.command is None:
        parser.print_help(sys.stderr)
        print("\nError: a command is required.", file=sys.stderr)
        return 2

    if args.command == "audit":
        return _cmd_audit(args)
    elif args.command == "audit-glob":
        return _cmd_audit_glob(args)
    elif args.command == "check":
        return _cmd_check(args)
    elif args.command == "columns":
        return _cmd_columns(args)
    elif args.command == "head":
        return _cmd_head(args)
    elif args.command == "info":
        return _cmd_info(args)
    elif args.command == "tail":
        return _cmd_tail(args)
    elif args.command == "unique":
        return _cmd_unique(args)
    elif args.command == "dtype":
        return _cmd_dtype(args)
    elif args.command == "correlate":
        return _cmd_correlate(args)
    elif args.command == "shape":
        return _cmd_shape(args)
    elif args.command == "hist":
        return _cmd_hist(args)
    elif args.command == "cardinality":
        return _cmd_cardinality(args)
    elif args.command == "dtype-summary":
        return _cmd_dtype_summary(args)
    elif args.command == "optimize":
        return _cmd_optimize(args)
    elif args.command == "describe":
        return _cmd_describe(args)
    elif args.command == "missing":
        return _cmd_missing(args)
    elif args.command == "stats":
        return _cmd_stats(args)
    elif args.command == "profile":
        return _cmd_profile(args)
    elif args.command == "rename":
        return _cmd_rename(args)
    elif args.command == "schema":
        return _cmd_schema(args)
    elif args.command == "infer-rules":
        return _cmd_infer_rules(args)
    elif args.command == "emit-config":
        return _cmd_emit_config(args)
    elif args.command == "validate-config":
        return _cmd_validate_config(args)
    elif args.command == "diff":
        return _cmd_diff(args)
    elif args.command == "profile-diff":
        return _cmd_profile_diff(args)
    elif args.command == "refs":
        return _cmd_refs(args)
    elif args.command == "distance":
        return _cmd_distance(args)
    elif args.command == "adversarial":
        return _cmd_adversarial(args)
    elif args.command == "associate":
        return _cmd_associate(args)
    elif args.command == "fd":
        return _cmd_fd(args)
    elif args.command == "simpson":
        return _cmd_simpson(args)
    elif args.command == "imbalance":
        return _cmd_imbalance(args)
    elif args.command == "complexity":
        return _cmd_complexity(args)
    elif args.command == "mcar":
        return _cmd_mcar(args)
    elif args.command == "special-codes":
        return _cmd_special_codes(args)
    elif args.command == "mmd-drift":
        return _cmd_mmd_drift(args)
    elif args.command == "mv-outliers":
        return _cmd_mv_outliers(args)
    elif args.command == "label-issues":
        return _cmd_label_issues(args)
    elif args.command == "privacy":
        return _cmd_privacy(args)
    elif args.command == "near-dups":
        return _cmd_near_dups(args)
    else:
        parser.error("unsupported command")
