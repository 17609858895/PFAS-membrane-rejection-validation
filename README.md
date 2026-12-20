# PFAS membrane-rejection validation: data and code

Source data, analysis scripts, configurations, row-level logs and machine-readable results for the claim-matched validation of PFAS rejection by nanofiltration and reverse-osmosis membranes.

## Source data

`05_Source_Data/es6c02287_si_002.xlsx` is the unchanged Supporting Information workbook accompanying:

Tomsovic Y, Gu S, Doudrick K, Straub AP. *Mechanistic Insights into PFAS Rejection in Nanofiltration and Reverse Osmosis from Data-Driven Analysis*. Environmental Science & Technology. 2026;60:13711–13723. https://doi.org/10.1021/acs.est.6c02287

The source article and its Supporting Information are distributed under the Creative Commons Attribution 4.0 International licence. The workbook is redistributed here with attribution.

SHA-256 of the workbook: `ecd4349b334d6dfad4e3a076481e0345a59d71ed7d2523d0eb4a4082e8095a3a`

`05_Source_Data/derived/crossref_study_doi_cache.json` is a frozen Crossref title-to-DOI lookup used for the study inventory (Table S2); with it, no network access is needed.

## Analysis sets

The present study modifies the source dataset through its own eligibility rules. Every result is labelled by one of three analysis sets:

| Label | Rule | Rows | Studies |
|---|---|---|---|
| `P2424` (primary) | worksheet `PFAS_literature_dataset_2b`, rejection ≥ 0.50, membrane class NF or RO | 2,424 | 61 |
| `A2353` (author-rule sensitivity) | rejection ≥ 0.50, omitting membrane IDs NF270-PEI_Jeong, NF270-PAA_Jeong and reference IDs `Ma J., 2022`, `Ma et al, 2024 (2)` as stated by the source first author | 2,353 | 60 |
| `U2487` (threshold sensitivity) | membrane class NF or RO, no rejection threshold | 2,487 | 61 |

`04_Tables/DesignsAndDiagnostics/A01_row_level_eligibility_log.csv` lists all 2,517 workbook rows with Excel row number, a stable row identifier, study, DOI, membrane, PFAS, reason codes and membership of each set; `A02_dataset_registry.csv` gives the counts. A2353 matches the published row and study counts, but the source modelling rows were not supplied, so its identity with the original modelling set cannot be verified.

## Environment

Python 3.12.3. Install the exact versions in an isolated environment:

```bash
python -m pip install -r requirements-lock.txt
```

`requirements.txt` lists the direct dependencies only.

## Reproduction

Run everything from the repository root with one command:

```bash
python run_all.py
```

`run_all.py` executes the scripts below in this order and writes all outputs to `reproduced/<UTC timestamp>/` (or `--output-root DIR`), so committed results are never overwritten. Use `--steps` to run selected steps.

| Step | Script | Outputs |
|---|---|---|
| figures | `07_Scripts/generate_pfas_paper_figures.py` | Figs 1, 3, 4, 6, 7 and S9; split, censoring, interval, SHAP and temporal tables |
| baselines | `07_Scripts/run_baselines_retransformation_temporal_controls.py` | prediction-time baselines, prediction summaries, temporal controls, ridge/OLS sensitivity |
| supplementary | `07_Scripts/build_supplementary_evidence.py` | evidence flow, study inventory, predictor and fold tables; Figs S1-S4 |
| fixed_holdout | `07_Scripts/run_fixed_study_holdout.py` | fixed 13-study holdout (Fig. 2 numbers) |
| fixed_holdout_figure | `07_Scripts/draw_fixed_study_holdout.py` | Fig. 2 |
| partitions | `07_Scripts/run_partitions_threshold_bootstrap_intervals.py` | `04_Tables/Robustness` |
| ranking | `07_Scripts/compute_design_spread_and_within_study_ranking.py` | `04_Tables/RankingAndIntervals`; reads earlier tables and writes new files only |
| author_rule | `07_Scripts/run_author_rule_sensitivity.py` | `04_Tables/AuthorRule` (Table S16) |
| designs | `07_Scripts/run_designs_tuning_diagnostics.py` | `04_Tables/DesignsAndDiagnostics` (harmonised and nested designs, baselines, diagnostics) |
| diagnostic_figures | `07_Scripts/draw_diagnostic_figures.py` | Figs S5-S7 |
| transfer | `07_Scripts/run_transfer_sensitivity_analyses.py` | `04_Tables/TransferSensitivity` (conditional-mean comparisons, paired ranking, study-specific limits, local calibration, boosting length, extended grid, preprints, added descriptors) |
| transfer_figures | `07_Scripts/draw_transfer_sensitivity_figures.py` | Figs 5 and S8 |
| records | `07_Scripts/build_reproducibility_records.py` | lock file, data dictionary, provenance table, manifest, verification |

`07_Scripts/aft_candidates_row_tuning.py` holds the 12 candidate configurations and is imported by the other scripts.

Scripts and result folders are named by analysis since release v1.1.0. Names in v1.0.0: `run_reviewer_requested_checks.py` (now baselines), `audit_disjoint_high_accuracy_claim.py` (fixed_holdout), `generate_disjoint_transfer_fig2.py` (fixed_holdout_figure), `run_major_revision_robustness.py` (partitions), `repair_reviewer_consistency_20260905.py` (ranking), `run_round2_revision_analyses.py` (designs), `draw_round2_supplementary_figures.py` (diagnostic_figures), `audit_internal_high_accuracy_claim.py` (candidate definitions); folders `Revision`, `Consistency_20260905` and `Round2` became `Robustness`, `RankingAndIntervals` and `DesignsAndDiagnostics`.

Two figure errors were corrected in v1.1.0: study residuals are predicted minus observed (they were plotted with the opposite sign), and the chain-group error map uses exact rows only.

Release v1.1.1 redraws Fig. 1a, which now shows the record flow from the workbook to the primary analysis set `P2424`; v1.1.0 still contained an earlier version of this panel. The dataset labels of Fig. 1 in Table S27 were updated accordingly. No analysis, result table or other script changed: the `figures` step was rerun with the versions in `requirements-lock.txt`, and all 20 tables it writes are byte-identical to those of v1.1.0.

The final step writes `reproducibility_manifest.csv` (every output with its generating script and SHA-256 checksum, plus checksums of inputs and code) and `verification_against_committed.csv`. The comparison for v1.1.0 is stored as `04_Tables/DesignsAndDiagnostics/P04_clean_run_verification.csv`; figures are regenerated by the pipeline and are not stored in the repository. For v1.1.0 the pipeline was rerun with the versions in `requirements-lock.txt` and compared with the tables of v1.0.0. All result tables agreed within 5e-6, apart from renamed text labels, the corrected sign in `study_mean_residuals.csv`, two extended record tables, and `Table_C06_within_study_concordance.csv`, in which ties of the logistic-normal-mean summary are broken by the last floating-point digit.

XGBoost row subsampling depends on the number of threads. Every fit uses four threads (one in the extended grid), and parallel workers are pinned to the same number; with fewer threads the nested-tuning R² values shift by about 0.02.

### Floating-point reproducibility

Byte-for-byte identity of regenerated tables depends on last-digit floating-point behaviour of multithreaded linear algebra (Intel MKL in this environment) and is not guaranteed across machines or sessions; the reported values do not depend on it.

All random seeds are fixed in the scripts; `04_Tables/DesignsAndDiagnostics/P02_display_item_provenance.csv` (Table S27) gives the dataset, splitter, folds, seeds, loss, hyperparameter source, post-processing, script and result files for every table and figure.

## Contents

- `candidate_configurations.json` — the 12 candidate AFT architectures.
- `06_Definitions/` — applicability-distance and temporal-matching definitions and the analysis configuration.
- `04_Tables/` — precomputed machine-readable results (top level, `Supplementary/`, `Robustness/`, `RankingAndIntervals/`, `AuthorRule/`, `DesignsAndDiagnostics/`, `TransferSensitivity/`).
- `04_Tables/DesignsAndDiagnostics/P01_data_dictionary.csv` — source, unit, transformation, missingness, imputation rule and pipeline stage of every predictor.
- `04_Tables/DesignsAndDiagnostics/C02_test_fold_membership_long.csv` — test-fold membership of every row for every design; `B04_row_level_out_of_fold_predictions.csv` — leave-one-study-out and 10-fold out-of-fold predictions with training-fold baselines.
- `source_reconciliation/` — earlier row-level filter audit sent to the source authors.

The primary ranking comparison is the equal-weight mean of within-study C-index over 59 scorable studies: 0.639 for the model versus 0.500 for the constant baseline. Bootstrap intervals resample studies while holding fitted predictions fixed. Partition ranges describe variation across sampled partitions, not population confidence intervals.
