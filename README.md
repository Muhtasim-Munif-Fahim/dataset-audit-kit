# Dataset Audit Kit

[![Tests](https://github.com/Muhtasim-Munif-Fahim/dataset-audit-kit/actions/workflows/tests.yml/badge.svg)](https://github.com/Muhtasim-Munif-Fahim/dataset-audit-kit/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

`dataset-audit-kit` is a small Python library and CLI for dataset validation. It checks schema drift, missing values, duplicates, label consistency, and basic distribution shifts before a dataset reaches training or production.

The goal is to make data quality checks boring, repeatable, and easy to run in a maintainer-friendly OSS workflow.

## Problem

Many ML failures start with the data, not the model:

- a column disappears after a source change
- missing values silently spike
- duplicate rows leak into training
- a feature quietly copies the label
- labels become imbalanced
- a new dataset shifts far away from the reference baseline

This toolkit gives you a lightweight audit layer before you launch a training job or publish a dataset update.

## Features

- Schema checks against expected columns.
- Missingness summary by column.
- Duplicate-row detection.
- Label balance and label completeness checks.
- Numeric and categorical drift checks against a reference dataset, including Population Stability Index (PSI).
- Kolmogorov-Smirnov significance test for numeric distribution drift.
- Opt-in numeric outlier / extreme-value detection (IQR or z-score).
- Opt-in multicollinearity audit via variance inflation factors (VIF) on numeric columns.
- **Target-encoding leakage** (opt-in): flag numeric features that match in-sample categorical target means — a common leakage from fitting mean encodings on the full frame.
- Opt-in label-leakage audit: absolute correlation and normalized mutual information between each feature and the label.
- **Categorical association** (Cramér's V): pairwise association for text / low-cardinality columns via the `associate` CLI — fills the gap Pearson redundancy leaves for non-numeric features.
- **Functional dependencies** (g3 error): exact and approximate `A -> B` dependencies (`zip -> city`, relabelled copies) via the `fd` CLI — finds redundant / derived columns and the rows that break the mapping.
- **Little's MCAR test**: chi-square test (EM-estimated mean / covariance, per-pattern contributions) of whether numeric values are missing completely at random, via the `mcar` CLI — tells you whether dropping or mean-imputing missing rows is safe.
- **Survey codes**: finds answers such as 98 (don't know) or 99 (missing) that were left in numeric columns as if they were measurements, via the `special-codes` CLI. `audit` notes them on every run.
- **Multivariate drift (kernel MMD)**: two-sample maximum mean discrepancy test (Gretton et al. 2012) with a permutation p-value over all shared numeric columns jointly, plus per-column marginal tests, via the `mmd-drift` CLI — catches joint shifts (e.g. a correlation flip) that per-column PSI / KS / distance checks cannot see.
- **Robust multivariate outliers**: FastMCD (minimum covariance determinant) location / scatter and robust Mahalanobis distances with a chi-square cutoff, via the `mv-outliers` CLI — catches rows whose *combination* of values is implausible even when every column looks normal, and lists outliers the classical distance would mask.
- **Label issues (confident learning)**: finds rows whose label is probably wrong from out-of-sample predicted probabilities (Northcutt et al. 2021) via the `label-issues` CLI: calibrated confident joint, estimated noise rate and ranked suspicious rows with suggested labels. Reproduces `cleanlab.filter.find_label_issues` without the dependency.
- **Privacy / re-identification audit**: k-anonymity, distinct and entropy l-diversity, and t-closeness (Earth Mover's Distance) over quasi-identifiers via the `privacy` CLI, with prosecutor re-identification risk and the riskiest equivalence classes.
- **Near-duplicate rows**: MinHash + LSH banding (Broder 1997; Indyk & Motwani 1998) via the `near-dups` CLI finds rows that are almost but not exactly identical (one edited field, a typo in a free-text column), verified with exact Jaccard and grouped into clusters with the columns that differ.
- **Data complexity** (Ho & Basu 2002): model-free difficulty measures for a labelled dataset (feature overlap F1–F3, MST borderline N1, NN distance ratio N2, 1-NN error N3, T2) via the `complexity` CLI.
- Configurable per-column validation rules with JSON-based rule files.
- CI-friendly `check` command that exits with code 1 on issues.
- CSV, JSONL/NDJSON, and Parquet dataset loading.
- JSON, Markdown, and HTML report output.
- CLI and notebook demo paths for documentation and review.

### Re-identification risk (`privacy`)

Before sharing a dataset, check how easily a person can be singled out from their **quasi-identifiers** (age, zip, sex, ...). Rows with identical quasi-identifier values form an equivalence class:

- **k-anonymity** (Sweeney 2002) is the smallest class size; rows in classes smaller than `--k` are flagged and the prosecutor re-identification risk is `1 / class size`.
- **l-diversity** (Machanavajjhala et al. 2007): distinct l is the fewest distinct sensitive values in any class; entropy l is `exp(min class entropy)`.
- **t-closeness** (Li et al. 2007): the largest Earth Mover's Distance between a class's sensitive distribution and the whole table's (ordered distance for numeric attributes, equal distance otherwise).

```bash
dataset-audit-kit privacy data.csv --qi age,zip,sex --sensitive diagnosis --k 5 --l 2 --t 0.2
dataset-audit-kit privacy data.csv --qi age,zip --sensitive salary,diagnosis --json --fail-on-violation
```

```python
res = DatasetAuditor().privacy_risk_report(df, ["age", "zip"], sensitive="diagnosis", k=5)
d = DatasetAuditor.t_closeness_distance(class_counts, overall_counts, ordered=True)
```

### Near-duplicate rows (`near-dups`)

`row_duplicates_report` only catches exact copies. `near-dups` turns every row into a token set (`column=value` for each field plus character shingles for free-text columns), so two rows that differ in one field or by a typo have a high **Jaccard similarity**.

- **MinHash** signatures (`--num-perm` universal hashes mod the Mersenne prime 2^31 - 1) estimate Jaccard without comparing token sets.
- **LSH banding** splits each signature into `b` bands of `r` rows. A pair becomes a candidate when any band matches, which happens with probability `1 - (1 - s^r)^b`. `b, r` are chosen by minimising the false-positive/false-negative area around `--threshold`, weighted towards recall.
- Candidates are **verified with exact Jaccard**, so there are no false positives. `--exact` compares all pairs instead, for small tables or as a check.
- Exact copies are collapsed first and appear inside clusters (`size` vs `n_distinct`). Text columns are auto-detected (long, space-containing strings) or set with `--text-columns`.

```bash
dataset-audit-kit near-dups customers.csv --threshold 0.8
dataset-audit-kit near-dups reviews.csv --columns title,body --text-columns body --json --fail-on-duplicates
```

```python
res = DatasetAuditor().near_duplicates_report(df, threshold=0.8, num_perm=128)
res["pairs"][0]  # {'left': 17, 'right': 402, 'jaccard': 0.82, 'differing_columns': ['phone']}
bands, rows = DatasetAuditor.lsh_parameters(0.8, 128)
```

### Functional dependencies (`fd`)

A functional dependency `A -> B` means each value of `A` maps to exactly one value of `B` (`zip -> city`, `product_id -> category`). Such columns are derived or redundant, and the few rows that violate an almost-perfect mapping are usually data-entry errors. `fd` scores every ordered column pair with the **g3 error** (Kivinen & Mannila): the minimum share of rows that must change for the dependency to hold exactly.

```bash
dataset-audit-kit fd data.csv                       # exact + approximate (g3 <= 0.01)
dataset-audit-kit fd data.csv --max-g3 0 --json     # exact dependencies only
dataset-audit-kit fd data.csv --include-all --top 50 --fail-on-dependency
```

Rows report `g3`, `violating_rows`, level counts, `exact` (g3 = 0) and `bijective` (the reverse dependency also holds, i.e. a relabelled copy). Identifier-like determinants (distinct/rows above `--max-determinant-ratio`, default `0.5`) and constant dependents are skipped, since they make dependencies trivially true.

```python
from dataset_audit_kit import DatasetAuditor

rows = DatasetAuditor().functional_dependency_report(df, max_g3=0.01)
g3, violations, n = DatasetAuditor.functional_dependency_g3(df["zip"], df["city"])
```

### Missing completely at random? (`mcar`)

Dropping incomplete rows or mean-imputing is only unbiased when values are **missing completely at random** (MCAR). `mcar` runs Little's (1988) test: rows are grouped by missingness pattern, the Gaussian mean / covariance are estimated by EM from all observed values, and each pattern's observed means are compared with them,
`d2 = sum_j n_j (ybar_j - mu_j)' Sigma_j^-1 (ybar_j - mu_j)`, which is chi-square with `sum_j p_j - p` degrees of freedom under MCAR. A small p-value means missingness depends on the data (at best MAR), so prefer model-based imputation.

```bash
dataset-audit-kit mcar data.csv                      # all numeric columns
dataset-audit-kit mcar data.csv --columns age,income,score --alpha 0.01
dataset-audit-kit mcar data.csv --json --fail-on-reject
```

The pattern table lists each missingness pattern's row count and its contribution to `d2`, so the patterns driving a rejection stand out. The chi-square tail uses a pure-Python regularized incomplete gamma, so no scipy is needed.

```python
res = DatasetAuditor().mcar_test_report(df, columns=["age", "income"])
res["statistic"], res["df"], res["p_value"], res["mcar_rejected"], res["patterns"][:3]
```

### Survey codes left in the data (`special-codes`)

Household and health surveys store "don't know", "refused" and "missing" as numbers. The [DHS guide](https://www.dhsprogram.com/data/Guide-to-DHS-Statistics/Organization_of_DHS_Data.htm) lists 97 (inconsistent), 98 (don't know) and 99 (missing) for age at first sex, and warns that the mean is inflated if they stay in. The CDC's [BRFSS](https://www.cdc.gov/brfss/annual_data/2013/pdf/CODEBOOK13_LLCP_version1.pdf) uses 77 (don't know), 88 (none) and 99 (refused).

`special-codes` looks for 94 to 99, 77 and 88, the same endings in wider fields (998, 9999), and the negative fillers -9, -99, -999 and -9999. A code is reported only when it stands clearly apart: the step from the real values to the code must be wider than their interquartile range and wider than any step between two real values. Ages that run up to 96, or scores out of 100, are left alone.

```bash
dataset-audit-kit special-codes survey.csv
dataset-audit-kit special-codes survey.csv --columns age,education_years --json --fail-on-codes
dataset-audit-kit special-codes survey.csv --codes=8,9,98,99      # codes from your codebook: every occurrence counts
```

```python
res = DatasetAuditor().special_codes_report(df)
res["columns"][0]  # column, codes, coded_share, real_min, real_max, mean, mean_without_codes, ...
```

One-digit codes (8, 9) and codes that directly follow the real values (age 95, then 98) look like real values, so name those with `--codes`. Look every code up before you recode it: most mean a missing answer, but 88 in BRFSS means none, so 0. `audit` adds the same finding as a note, which does not change the status or the exit code.

### Multivariate drift (`mmd-drift`)

PSI, KS and the distance report test one column at a time, so a shift that only changes how columns move *together* passes unnoticed. `mmd-drift` standardizes the shared numeric columns with the reference mean / standard deviation, uses a Gaussian kernel with the median-heuristic bandwidth, and computes the unbiased `MMD^2_u` between reference and current rows. The p-value comes from label permutations with the `(b + 1) / (B + 1)` correction. Per-column marginal tests show whether a joint shift is explained by a single column.

```bash
dataset-audit-kit mmd-drift current.csv --reference train.csv
dataset-audit-kit mmd-drift current.csv --reference train.csv --columns x,y --permutations 500 --fail-on-drift
```

```python
res = DatasetAuditor().mmd_drift_report(current_df, train_df)
res["mmd2"], res["p_value"], res["drift_detected"], res["per_column"][:3], res["note"]
```

### Jointly outlying rows (`mv-outliers`)

Per-column rules miss rows whose values are each plausible but whose combination is not. `mv-outliers` fits the **minimum covariance determinant** (FastMCD: random starts refined by concentration steps, consistency factor, one reweighting step) on the complete numeric rows and flags rows whose squared robust Mahalanobis distance exceeds the `chi2_{p, 1-alpha}` quantile. Because the outliers are excluded from the fit they cannot inflate the covariance and hide themselves; `masked` lists flagged rows the classical (mean / sample covariance) distance would have missed.

```bash
dataset-audit-kit mv-outliers data.csv                          # all numeric columns
dataset-audit-kit mv-outliers data.csv --columns height,weight --alpha 0.01
dataset-audit-kit mv-outliers data.csv --json --fail-on-outliers
```

```python
res = DatasetAuditor().multivariate_outlier_report(df, columns=["height", "weight"])
res["n_outliers"], res["threshold"], res["outliers"][:3], res["masked"]
```

### Class imbalance (`imbalance`)

`imbalance` profiles a classification target: per-class counts and shares, the imbalance ratio (max/min count) with a severity band, Pielou evenness (normalized entropy) and the normalized Gini-Simpson index, the effective number of samples per class `(1 - beta^n_c) / (1 - beta)` with the matching class-balanced loss weights (Cui et al., CVPR 2019) next to plain inverse-frequency weights, and flags for minority classes (share < 0.5/K) and classes too rare for stratified K-fold. With `--by` it breaks the class shares down per segment and runs a chi-square label-shift test (with Cramér's V).

```bash
dataset-audit-kit imbalance data.csv --target label
dataset-audit-kit imbalance data.csv --target label --by site --json
dataset-audit-kit imbalance data.csv --target label --fail-on-imbalance --ir-threshold 5
```

```python
res = DatasetAuditor().class_imbalance_report(df, "label", beta=0.999)
res["imbalance_ratio"], res["severity"], [c["class_balanced_weight"] for c in res["classes"]]
```

### Data complexity (`complexity`)

`complexity` measures how hard a classification dataset is before any model is trained, using the Ho & Basu (2002) measures with the Lorena et al. (2019) conventions (all in `[0, 1]`, higher = harder). Numeric features are min-max scaled; at most `--max-rows` rows are used.

- Feature overlap: `F1` maximum Fisher discriminant ratio as `1/(1 + max r_j)`, `F2` volume of the class-pair overlap region, `F3` share of rows left in the overlap of the single best feature.
- Neighbourhood: `N1` share of rows on a cross-class edge of the minimum spanning tree, `N2` intra- vs extra-class nearest-neighbour distance ratio `r/(1+r)`, `N3` leave-one-out 1-NN error.
- `T2` features per row.

```bash
dataset-audit-kit complexity data.csv --target label
dataset-audit-kit complexity data.csv --target label --features age,income --json
dataset-audit-kit complexity data.csv --target label --fail-on-hard --n3-threshold 0.25
```

```python
res = DatasetAuditor().data_complexity_report(df, "label")
res["measures"]["N3"], res["best_fisher_feature"], res["hard_to_separate"]
```

### Simpson's paradox (`simpson`)

A two-level factor can look helpful overall yet harmful inside every subgroup when a third variable confounds the comparison. `simpson` compares the aggregate effect `mean(y | b) - mean(y | a)` with the stratum-adjusted effect (Mantel-Haenszel-weighted average of within-stratum differences, `w = n_a n_b / (n_a + n_b)`) for every factor/stratifier pair, and flags pairs whose signs disagree. The target may be numeric, boolean or any two-level column.

```bash
dataset-audit-kit simpson data.csv --target converted                  # auto-detect factors and strata
dataset-audit-kit simpson data.csv --target converted --factors treatment --strata region,size --all
dataset-audit-kit simpson data.csv --target converted --json --fail-on-reversal
```

```python
res = DatasetAuditor().simpsons_paradox_report(df, "success", min_cell=10)
res["n_reversals"], res["pairs"][0]
```

### Mislabelled rows (`label-issues`)

Label noise silently caps model quality. `label-issues` runs **confident learning** (Northcutt, Jiang & Chuang, 2021) on *out-of-sample* (cross-validated) class probabilities:

1. Per-class thresholds `t_j` = mean predicted probability of class `j` over rows labelled `j`.
2. **Confident joint** `C[given, true]`: each row is counted under the class whose probability clears its threshold (the argmax if several do), then calibrated so row `i` sums to the number of rows labelled `i`. `1 - trace(C) / n` estimates the share of mislabelled rows.
3. Pruning: `prune_by_noise_rate` (default) flags, for each off-diagonal cell `(i, j)`, the `C[i, j]` rows labelled `i` with the largest margin `p_j - p_i`. `prune_by_class` flags the `n_i - C[i, i]` lowest self-confidence rows. `both` takes the intersection, and `confident_joint` flags the raw off-diagonals. Rows whose argmax equals their label are never flagged.

The flagged mask matches `cleanlab.filter.find_label_issues(..., filter_by=...)`. This was cross-checked on 300 random problems across all four rules, and reference values are pinned in the tests, so cleanlab is not a dependency.

```bash
# probs.csv: one row per data row, one column per class (header = class values)
dataset-audit-kit label-issues data.csv --label species --probs oof_probs.csv
dataset-audit-kit label-issues data.csv --label species --probs oof_probs.csv --method both --json --fail-on-issues
```

```python
res = DatasetAuditor().label_issues_report(df, "species", oof_probs_df, top=20)
res["noise_rate"], res["n_issues"], res["issues"][:3]       # index, given, suggested, self_confidence, margin
mask = DatasetAuditor.find_label_issues(y_idx, P, method="prune_by_noise_rate")
cj = DatasetAuditor.confident_joint(y_idx, P)              # joint, thresholds, noise matrices
```

### Categorical association (Cramér's V)

Pearson redundancy only sees numeric columns. Use `associate` to score every pair of categorical / low-cardinality columns with bias-corrected Cramér's V:

```bash
dataset-audit-kit associate data.csv
dataset-audit-kit associate data.csv --threshold 0.8 --fail-on-associated
dataset-audit-kit associate data.csv --json --columns city,region,segment
```

Pairs at or above `--threshold` (default `0.8`) are marked `associated`. Identifier-like columns and columns with more than `--max-levels` distinct values (default `50`) are skipped.

In Python:

```python
from dataset_audit_kit import DatasetAuditor

rows = DatasetAuditor().categorical_association_report(df, threshold=0.8)
v = DatasetAuditor.cramers_v(df["city"], df["region"])
```

## Installation

```bash
pip install git+https://github.com/Muhtasim-Munif-Fahim/dataset-audit-kit

# Development install
pip install -e ".[dev]"
```

## Quickstart

```python
import pandas as pd
from dataset_audit_kit import DatasetAuditor

auditor = DatasetAuditor(missing_threshold=0.05, drift_threshold=0.20)
report = auditor.audit_file(
    "train.parquet",
    reference_path="reference.jsonl",
    label_column="target",
    expected_columns=["feature_1", "feature_2", "target"],
)

print(report.to_markdown())
```

## CLI

```bash
dataset-audit-kit audit data.parquet \
  --reference reference.jsonl \
  --label-column target \
  --expected-columns feature_1,feature_2,target \
  --select-columns feature_1,feature_2,target
```

Use `--json` if you want machine-readable output for automation. In `--json`
and `--minimal` mode, notices such as "report saved to ..." go to stderr, so
stdout stays parseable: `dataset-audit-kit audit data.csv --json | jq .`.

Use `--html-out report.html` to export a shareable standalone HTML report.

### Outlier / extreme-value checks

Numeric columns can be scanned for extreme values during `audit` and `check`. The check is off by default so a long-tailed column does not fail a run unless you ask for it.

```bash
dataset-audit-kit audit data.csv --check-outliers
dataset-audit-kit audit data.csv --check-outliers --outlier-method zscore --outlier-threshold 3
dataset-audit-kit audit data.csv --check-outliers --max-outlier-ratio 0.05
```

IQR (Tukey fences at `Q1 - k×IQR` / `Q3 + k×IQR`, default `k=1.5`) is the default method. Switch to `--outlier-method zscore` for a mean/standard-deviation rule. `--max-outlier-ratio` is the share of values a column may have outside the fences before a warning is raised (default `0`, so any outlier flags).

Findings are one issue per column, with the count, ratio, fences or `|z|` cutoff, and the extreme min/max. JSON reports also include `outlier_summary`; Markdown and HTML reports add an **Outliers** table with per-column IQR detail even when the check is off.

In Python:

```python
from dataset_audit_kit import DatasetAuditor

auditor = DatasetAuditor(
    outlier_check=True,
    outlier_method="iqr",      # or "zscore"
    outlier_threshold=1.5,     # IQR multiplier, or z-score cutoff
    outlier_max_ratio=0.0,
)
report = auditor.audit_file("data.csv")
```

Per-column rules still support `max_outlier_ratio`, `percentile_fences`, and `max_zscore` when you want a contract on specific fields rather than a dataset-wide scan.

### Population Stability Index (PSI)

When `--reference` is supplied, the audit computes PSI for every shared column except the label. Numeric columns are split into equal-frequency quantile bins from the reference (values outside that range fold into the nearest edge bucket). Categorical columns compare category proportions over the union of observed levels.

Findings show up in every report format:

- JSON: `{column}__psi` inside `drift_scores`, plus `issues` entries with `check: "psi"`
- Markdown / HTML: the drift-score table and the issue list

```bash
dataset-audit-kit audit data.csv --reference baseline.csv
dataset-audit-kit audit data.csv --reference baseline.csv --psi-threshold 0.25
dataset-audit-kit audit data.csv --reference baseline.csv --psi-bins 20
```

Conventionally, PSI < 0.10 is a stable shift, 0.10–0.25 is moderate, and above 0.25 is large. The warning threshold defaults to `--drift-threshold` (0.20) unless `--psi-threshold` or a per-column `max_drift` rule is set.

In Python:

```python
from dataset_audit_kit import DatasetAuditor

auditor = DatasetAuditor(psi_threshold=0.25, psi_bins=10)
report = auditor.audit_file("data.csv", reference_path="baseline.csv")
print(report.drift_scores["revenue__psi"])
```

`--psi-threshold` and `--psi-bins` are part of the report `config_hash`, so two saved reports with different PSI settings will not compare as the same contract.

### Kolmogorov–Smirnov numeric drift

When `--reference` is supplied, the audit also runs a two-sample Kolmogorov–Smirnov test on every shared **numeric** column except the label (categorical and boolean columns are skipped; they already have PSI and category-level checks). The test records both the statistic `D` (largest gap between the empirical CDFs) and an asymptotic two-sided p-value. Unlike the mean-ratio drift score and PSI's bins, KS is shape-aware: it flags a spread or modality change even when the mean stays put.

A `ks_drift` warning is raised when `p < --ks-alpha` **and** `D >= --ks-threshold`. The p-value gate defaults to `0.05`. The D gate defaults to `0` (any statistically significant result is reported). Raise `--ks-threshold` when you want a practical-size filter: with large samples the p-value shrinks even for tiny shifts.

Findings show up in every report format:

- JSON: `{column}__ks_stat` and `{column}__ks_pvalue` inside `drift_scores`, plus `issues` entries with `check: "ks_drift"`
- Markdown / HTML: the drift-score table and the issue list

```bash
dataset-audit-kit audit data.csv --reference baseline.csv
dataset-audit-kit audit data.csv --reference baseline.csv --ks-alpha 0.01
dataset-audit-kit audit data.csv --reference baseline.csv --ks-threshold 0.10
```

In Python:

```python
from dataset_audit_kit import DatasetAuditor

auditor = DatasetAuditor(ks_alpha=0.05, ks_threshold=0.10)
report = auditor.audit_file("data.csv", reference_path="baseline.csv")
print(report.drift_scores["revenue__ks_stat"], report.drift_scores["revenue__ks_pvalue"])
```

`--ks-alpha` and `--ks-threshold` are part of the report `config_hash`.

### Multicollinearity (variance inflation factor)

Numeric columns can be scanned for multicollinearity during `audit` and `check`. The check is off by default. Pairwise redundancy (`|r| >= 0.95`) still runs on every audit; VIF adds the multi-column view, where several moderate correlations can make one feature a near-linear combination of the others even though no single pair crosses that bar.

VIF for a column is `1 / (1 - R²)` from regressing it on the other numeric columns (the diagonal of the inverse correlation matrix). A singular design, such as a duplicated column, is reported as an infinite VIF. Boolean columns are skipped, constant columns are omitted, and rows with a non-finite value in any included column are dropped before the fit. Pass `--label-column` to keep the target out of the design matrix: a feature that tracks the label is signal, not multicollinearity.

A warning is raised when VIF is at or above `--vif-threshold` (default `10`, the usual severe cutoff; `5` is a moderate cutoff). With only two columns, VIF `10` corresponds to `|r| ≈ 0.95`.

```bash
dataset-audit-kit audit data.csv --check-vif
dataset-audit-kit audit data.csv --check-vif --vif-threshold 5 --label-column target
dataset-audit-kit check data.csv --check-vif
```

Findings show up in every report format:

- JSON: `vif_scores` (a `null` score means infinite VIF) plus `issues` entries with `check: "vif"`
- Markdown / HTML: a **Variance inflation factors** table and the issue list

In Python:

```python
from dataset_audit_kit import DatasetAuditor

auditor = DatasetAuditor(vif_check=True, vif_threshold=10)
report = auditor.audit_file("data.csv", label_column="target")
print(report.vif_scores)
```

`--check-vif` and `--vif-threshold` are part of the report `config_hash`.

### Label leakage

Features can be scored against the label during `audit` and `check`. The check is off by default, and it does nothing until you name the label with `--label-column`: a strong feature is not a defect until you ask whether it is a copy of the target.

Two scores are reported for every other column, both on a 0–1 scale:

- **|correlation|** — absolute Pearson r. Boolean columns count as 0/1, so a numeric feature against a boolean or 0/1 label is the point-biserial correlation. The score is omitted when either side is not numeric.
- **mutual information** — the uncertainty coefficient `I(feature; label) / H(label)`, the share of label entropy the feature explains. Numeric columns are split into 10 quantile bins first; a column that already has few distinct values, such as a 0/1 target, is left as-is. Categorical columns use their observed levels.

A warning is raised when either score is at or above `--label-leakage-threshold` (default `0.9`, near-deterministic). Mutual information is how a non-linear or categorical copy is caught when correlation cannot see it. Quantile binning can underestimate some non-monotone numeric relationships; lower the threshold when that is the leak you care about.

The label column itself is not scored. Rows with a missing or non-finite value in the pair are dropped. A categorical column that takes a distinct value on 90% or more of its rows is treated as an identifier and is not given a mutual-information score: a unique key determines any label, so the coefficient would be 1 either way. A numeric copy of the label is still caught by correlation.

```bash
dataset-audit-kit audit data.csv --label-column target --check-label-leakage
dataset-audit-kit audit data.csv --label-column target --check-label-leakage --label-leakage-threshold 0.8
dataset-audit-kit check data.csv --label-column target --check-label-leakage
```

Findings show up in every report format:

- JSON: `label_leakage_scores` (each column maps to `correlation` and `mutual_information`; `null` means that score does not apply) plus `issues` entries with `check: "label_leakage"`
- Markdown / HTML: a **Label leakage** table and the issue list

In Python:

```python
from dataset_audit_kit import DatasetAuditor

auditor = DatasetAuditor(label_leakage_check=True, label_leakage_threshold=0.9)
report = auditor.audit_file("data.csv", label_column="target")
print(report.label_leakage_scores)
```

`--check-label-leakage` and `--label-leakage-threshold` are part of the report `config_hash`. `check` accepts `--label-column` so the same gate can run in CI.

Every `audit` run is stamped with provenance metadata — an `audit_id`, the UTC generation time, and a `config_hash` covering every setting that changes findings (thresholds, sampling, schema expectations, rules file contents). The stamps appear in the JSON report under `meta`, in SARIF run properties (`auditId`, `createdUtc`, `configHash`), and as a footer line in HTML reports, so two saved reports with equal config hashes were produced under the same contract.

### Exit codes

| Code | Meaning |
| --- | --- |
| 0 | No errors or warnings. Informational findings (a new column, an outlier note) do not fail the run. |
| 1 | At least one warning or error was reported. |
| 2 | The command could not run: bad arguments, unreadable input, or an unwritable output path. |

Supported formats are `.csv`, `.jsonl`, `.ndjson`, and `.parquet`.

### Shape

```bash
# Default output
dataset-audit-kit shape data.csv
# 1000 rows x 10 columns

# CSV output for scripting
dataset-audit-kit shape data.csv --csv
# 1000,10
```

### CI check

```bash
dataset-audit-kit check data.csv --rules rules.json
```

Exits with code `0` if all checks pass, `1` if any issues are found. Use it in CI:

```yaml
- name: Validate dataset
  run: dataset-audit-kit check data.csv --rules rules.json
```

## Per-column Validation Rules

Define stronger expectations than global thresholds with a JSON rule file:

```json
{
  "age": {
    "dtype": "numeric",
    "min_value": 0,
    "max_value": 120,
    "max_missing_ratio": 0.05
  },
  "income": {
    "dtype": "numeric",
    "min_value": 0
  },
  "category": {
    "dtype": "categorical",
    "allowed_values": ["A", "B", "C"]
  }
}
```

Use it via the CLI:

```bash
dataset-audit-kit audit data.csv --rules rules.json
```

Or in Python:

```python
from dataset_audit_kit import DatasetAuditor, ValidationRules

rules = ValidationRules.from_json("rules.json")
auditor = DatasetAuditor(rules=rules)
report = auditor.audit_file("data.csv")
```

Rules are checked per-column for:
- **Data type** — `numeric`, `categorical`, or `string`
- **Numeric bounds** — `min_value` / `max_value`
- **Allowed values** — `allowed_values` for categorical columns
- **Missing ratio** — `max_missing_ratio` (overrides the global threshold per column)

### Lint a Rules File

Check a rules contract before pointing an audit at it — bad JSON, malformed rules, uncompilable patterns, invalid date formats, and unknown dtypes each get one actionable line:

```bash
dataset-audit-kit validate-config rules.json
# OK: 3 column rule(s), 0 cross-column rule(s).
```

`validate-config` exits `0` when the file is sound, `1` when it has findings, and `2` when the file cannot be read. Pass `--profile` to lint one named profile (see below).

### Named Profiles

One rules file can hold several reusable rule sets under a top-level `profiles` object. Pick one at run time with `--profile`:

```json
{
  "profiles": {
    "strict": {
      "age": {"dtype": "numeric", "min_value": 0, "max_value": 120}
    },
    "loose": {
      "age": {"dtype": "numeric"}
    }
  }
}
```

```bash
dataset-audit-kit audit data.csv --rules rules.json --profile strict
```

`audit`, `check`, and `audit-glob` all accept `--profile`. Running against a profiles file without `--profile` fails with a list of the available names, so a CI job never audits against the wrong contract by accident.

## Demo

The repository includes a fully self-contained demo based on the public Iris dataset.

- Script: [`examples/demo.py`](examples/demo.py)
- Notebook: [`examples/demo.ipynb`](examples/demo.ipynb)

![Dataset audit demo](assets/demo-screenshot.svg)

## How it compares

`dataset-audit-kit` is intentionally **lightweight** — a fast pre-flight check, not a full data platform.

| Capability | dataset-audit-kit | Pandera | Great Expectations |
| --- | --- | --- | --- |
| Install size / setup | Small, single CLI | Medium | Large, suite-oriented |
| Schema + dtype checks | Yes | Yes | Yes |
| Missingness / duplicates | Yes | Partial | Yes |
| Reference drift signals | Yes (basic) | No | Yes (richer) |
| CI `check` exit codes | Yes | Yes | Yes |
| Best for | Quick audits before training | Typed DataFrame pipelines | Enterprise data contracts |

Use this when you want a **maintainer-friendly OSS audit layer** before a training job or dataset release — not when you need a full observability platform.

## What It Reports

- Total rows and columns.
- Missing values per column.
- Duplicate rows.
- Label distribution.
- Drift score summaries for reference comparisons, including PSI (`{column}__psi`) and KS statistic/p-value.
- Numeric outlier summaries (IQR fences, counts, and ratios) plus opt-in outlier issues.
- Opt-in variance inflation factors (`vif_scores`) for numeric multicollinearity.
- Opt-in label-leakage scores (`label_leakage_scores`): absolute correlation and normalized mutual information with the label.
- A short issue list with severity, column, and explanation.

## Roadmap

- ~~Add HTML report export~~ ✅ v0.1.1
- ~~Add Parquet and JSONL loaders~~ ✅ v0.1.2
- ~~Add per-column validation rules~~ ✅ v0.2.0
- ~~Add CI check for auditable sample datasets~~ ✅ v0.2.0
- ~~Add columns subcommand~~ ✅ v0.3.0
- ~~Add head subcommand~~ ✅ v0.3.0
- ~~Add tail subcommand~~ ✅ v0.3.3
- ~~Add unique subcommand~~ ✅ v0.3.3
- ~~Add dtype subcommand~~ ✅ v0.3.3
- ~~Add correlate subcommand~~ ✅ v0.3.3
- ~~Add --csv flag to shape subcommand~~ ✅ v0.3.4
- ~~Add --select-columns flag to audit subcommand~~ ✅ v0.3.4
- ~~Add opt-in VIF multicollinearity check~~ ✅ v0.3.7
- ~~Add opt-in label-leakage check~~ ✅ v0.3.8

## Tests

```bash
python -m pytest -q
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup and pull request guidance.

## License

MIT - see [LICENSE](LICENSE).


## Benford's law report

`DatasetAuditor.benford_law_report(df)` compares each numeric column's
leading-digit distribution to Benford's `log10(1 + 1/d)` probabilities
with a Pearson chi-square test. Low p-values flag columns that deviate
from the law (useful for fraud / fabricated-number screens).

```python
from dataset_audit_kit import DatasetAuditor
import pandas as pd

report_rows = DatasetAuditor().benford_law_report(df, min_samples=50)
for row in report_rows:
    if row["suspect"]:
        print(row["column"], row["p_value"], row["mean_abs_deviation"])
```

## Digit heaping (terminal-digit preference) report

Human-recorded numbers pile up on round values: ages ending in 0 or 5,
weights rounded to the nearest 5 kg. `DatasetAuditor.digit_heaping_report(df)`
infers each numeric column's recording resolution (fewest decimals at which
every value is a whole number of units), then tests whether the last recorded
digit is uniform over 0-9 with a chi-square test. It also reports a
Whipple-style index (`share(0 or 5) / 0.2`; 1 = no heaping, 5 = everything
ends in 0/5) and the most over-represented digit. Unrounded continuous
columns and columns spanning fewer than `min_range_units` units are skipped.

```python
from dataset_audit_kit import DatasetAuditor

for row in DatasetAuditor().digit_heaping_report(df):
    if row["suspect"]:
        print(row["column"], row["whipple_index"], row["preferred_digit"], row["p_value"])
```

## Distribution distance report

PSI and the KS test tell you whether a column moved. They do not tell you how
far it moved on a scale you can compare across columns.
`DatasetAuditor.distribution_distance_report(current, reference)` returns
bounded distances for every column the two frames share:

| Field | Meaning |
| --- | --- |
| `js_distance` | Jensen-Shannon distance (base 2) in `[0, 1]` |
| `hellinger` | Hellinger distance `sqrt(1 - Σ sqrt(p·q))` in `[0, 1]` |
| `total_variation` | `½ Σ \|p - q\|` in `[0, 1]` |
| `wasserstein` | exact earth mover's (W1) distance on raw numeric values |
| `wasserstein_scaled` | W1 divided by the reference standard deviation (unit-free) |
| `drifted` | `js_distance >= js_threshold` (default `0.1`) |

Numeric columns are binned with reference-quantile buckets. The outer edges
are open, so values outside the reference range land in the edge buckets.
Categorical columns compare level shares over the union of levels, and their
Wasserstein fields are `None`. Rows are sorted by descending JS distance.

```python
rows = DatasetAuditor().distribution_distance_report(current_df, reference_df, bins=10)
DatasetAuditor.wasserstein_distance([0, 1, 2], [1, 2, 3])  # 1.0
```

```bash
dataset-audit-kit distance current.csv --reference reference.csv
dataset-audit-kit distance current.csv --reference reference.csv --json --fail-on-drift --threshold 0.15
```

## Adversarial validation

Per-column drift tests look at one marginal at a time. Adversarial validation
asks a joint question: can a classifier tell current rows from reference rows?
`DatasetAuditor.adversarial_validation(current, reference)` trains an
L2-penalised logistic regression (pure numpy, Newton-Raphson) that predicts
which dataset each pooled row came from, and reports its stratified
out-of-fold ROC AUC. An AUC near `0.5` means the two datasets are
exchangeable. An AUC near `1.0` means they are trivially separable.

Numeric columns are standardised (median-imputed, plus a missing indicator).
Categorical columns are one-hot encoded (top `max_levels` levels plus
"other"), and datetimes become numbers. A linear model only sees location
shifts, so pass `interactions=True` to add squares and pairwise products of
numeric columns. That also catches changes in spread and correlation.

| Field | Meaning |
| --- | --- |
| `auc` | out-of-fold domain-classifier AUC |
| `drifted` | `auc >= auc_threshold` (default `0.6`) |
| `p_value` | permutation p-value when `n_permutations > 0` |
| `columns` | per column: `solo_auc` (that column alone) and `importance` (absolute standardised coefficients), sorted by `solo_auc` |
| `reference_most_like_current` | reference rows with the highest P(current), useful for a test-like validation split |

A column with `solo_auc` near `1` (a row id, a timestamp) leaks the split on
its own. Leave it out with `exclude=[...]` / `--exclude`.

```python
result = DatasetAuditor().adversarial_validation(
    test_df, train_df, exclude=["id"], interactions=True, n_permutations=100
)
result["auc"], result["columns"][0]
DatasetAuditor.rank_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])  # 0.75
```

```bash
dataset-audit-kit adversarial test.csv --reference train.csv --exclude id
dataset-audit-kit adversarial test.csv --reference train.csv --interactions --permutations 200 --json --fail-on-shift
```
