# When Machine Learning Fails - Online Shoppers Shortcut Learning

**Course:** Introduction to Artificial Intelligence and Machine Learning, ECC Spring 2026  
**Mini-project:** When ML Fails - Diagnosing and Repairing Failure Modes of a Non-Linear Model

This repository contains a complete, reproducible investigation of a failure mode in a non-linear model. The chosen dataset is the UCI **Online Shoppers Purchasing Intention Dataset**. The main failure mode is **shortcut learning / spurious correlation**: a Random Forest obtains strong in-distribution performance by relying heavily on `PageValues`, a feature that is highly correlated with the purchase outcome and may be unavailable or unstable at deployment time.

The corrected pipeline removes the shortcut feature and uses cost-sensitive training plus validation-based decision-threshold selection. A brief bonus experiment stresses **class imbalance** by varying the positive rate in the training data.

## Repository structure

```text
.
├── data/raw/online_shoppers_intention.csv       # UCI dataset copy for reproducibility
├── notebooks/01_failure_analysis.ipynb          # Notebook front-end for the investigation
├── src/common.py                                # Shared data, preprocessing, metrics, models
├── src/run_broken.py                            # Broken pipeline, runnable independently
├── src/run_corrected.py                         # Corrected pipeline, runnable independently
├── src/run_bonus_imbalance.py                   # Bonus failure-mode experiment
├── src/make_figures.py                          # Builds report figures from CSV outputs
├── reports/figures/                             # Generated figures used in the report
├── reports/tables/                              # Generated metric tables
├── reports/When_ML_Fails_Report.docx            # Written report
└── reports/When_ML_Fails_Report.pdf             # Written report, PDF version
```

## Reproducibility

The experiments use fixed random seeds:

```python
RANDOM_SEEDS = [0, 1, 2, 3, 4]
```

The main train/validation/test protocol is stratified:

- Test split: 20% of the dataset.
- Validation split: 20% of the remaining training set.
- Metrics are reported as mean +/- standard deviation over the five seeds.

## Installation

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the broken pipeline independently

```bash
PYTHONPATH=src python src/run_broken.py
```

Outputs:

- `reports/tables/broken_results_by_seed.csv`
- `reports/tables/broken_summary.csv`
- `reports/tables/broken_grouped_gini_importance_seed4.csv`

## Run the corrected pipeline independently

```bash
PYTHONPATH=src python src/run_corrected.py
```

Outputs:

- `reports/tables/corrected_results_by_seed.csv`
- `reports/tables/corrected_summary.csv`

## Regenerate all outputs

Run these commands from the repository root. They are deliberately separated because each pipeline is independently reproducible and auditable.

```bash
PYTHONPATH=src python src/run_broken.py
PYTHONPATH=src python src/run_corrected.py
PYTHONPATH=src python src/run_bonus_imbalance.py
PYTHONPATH=src python src/make_figures.py
PYTHONPATH=src python src/build_report.py
```

Outputs are written to `reports/tables/`, `reports/figures/`, and `reports/`.

## Key results

Averaged over five seeds:

| Pipeline / scenario | Accuracy | Recall on purchase class | F2 | PR-AUC |
|---|---:|---:|---:|---:|
| Broken Random Forest, normal test | 0.900 +/- 0.006 | 0.525 +/- 0.023 | 0.559 +/- 0.023 | 0.725 +/- 0.024 |
| Broken Random Forest, PageValues set to zero | 0.845 +/- 0.000 | 0.002 +/- 0.001 | 0.003 +/- 0.001 | 0.303 +/- 0.010 |
| Corrected Random Forest, normal test | 0.616 +/- 0.034 | 0.823 +/- 0.046 | 0.577 +/- 0.010 | 0.367 +/- 0.028 |
| Corrected Random Forest, PageValues set to zero | 0.616 +/- 0.034 | 0.823 +/- 0.046 | 0.577 +/- 0.010 | 0.367 +/- 0.028 |

The broken model looks strong in-distribution, but it almost stops detecting purchases when the shortcut breaks. The corrected model sacrifices aggregate accuracy but remains invariant to the PageValues counterfactual and keeps high purchase recall.

## Data citation

Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset* [Dataset]. UCI Machine Learning Repository. DOI: 10.24432/C5F88Q. Licensed under CC BY 4.0.
