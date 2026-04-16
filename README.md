# Predictive Modeling of User Retention Based on Online Behavior in Media Service Platforms

This repository provides a reproducible implementation of the paper's end-to-end pipeline for user retention prediction on the **MovieLens 1M** dataset. It includes:

- data loading and validation
- feature engineering
- retention-label construction
- model training with stratified 5-fold cross-validation
- held-out test evaluation
- table generation
- figure generation for the manuscript

## Repository structure

```text
user_retention_repo/
├── README.md
├── requirements.txt
├── run_pipeline.py
├── data/
│   └── README.txt
├── src/
│   └── retention_modeling/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── features.py
│       ├── modeling.py
│       ├── evaluation.py
│       ├── plots.py
│       └── utils.py
└── tests/
    └── test_feature_builder.py
```

## Dataset

The code expects the official MovieLens 1M files in:

```text
data/raw/ml-1m/
├── ratings.dat
├── users.dat
└── movies.dat
```

Please obtain the dataset from the official GroupLens source and place the extracted files in that directory.

## Recommended citation sentence for the manuscript

> The complete implementation used in this study, including preprocessing, feature engineering, model training, evaluation, and visualization scripts, is publicly available at [GitHub link]. The MovieLens 1M dataset is available from the official GroupLens repository.

## How the label is defined

The repository supports multiple retention-label strategies because manuscripts often describe the task slightly differently.

### Default strategy: `last_gap`
This implementation uses a leakage-reduced setup:

- sort each user's interactions by time
- use the **gap between the final two interactions**
- label the user as **retained (1)** if the final gap is **<= threshold_days**
- label the user as **churned (0)** otherwise
- build user features from the historical interactions **before the last event**

This best matches the paper's intended idea of using past behavior to predict near-future retention.

### Alternative strategy: `end_window`
This labels a user as retained if the time between the user's last observed interaction and the dataset end is within the threshold. This can be useful for sensitivity checks, but it is more prone to temporal leakage.

You can choose the strategy with `--label-strategy`.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the full pipeline

```bash
python run_pipeline.py \
  --data-dir data/raw/ml-1m \
  --output-dir outputs \
  --threshold-days 30 \
  --label-strategy last_gap \
  --random-state 42
```

## Outputs

The pipeline generates:

- `outputs/processed/user_level_dataset.csv`
- `outputs/tables/*.csv`
- `outputs/metrics/model_performance.csv`
- `outputs/metrics/cv_summary.csv`
- `outputs/figures/figure2_class_histogram.png`
- `outputs/figures/figure3_feature_boxplots.png`
- `outputs/figures/figure4_roc_curves.png`
- `outputs/figures/figure5_precision_recall_curves.png`
- `outputs/figures/figure6_confusion_matrices.png`
- `outputs/figures/figure7_metric_comparison.png`
- `outputs/figures/figure8_feature_importance.png`

## Notes on reproducibility

- All train/test splits use `random_state=42` unless overridden.
- Model selection is based on **mean cross-validated ROC AUC**.
- The code saves the best hyperparameters for every model.
- The numerical preprocessing uses **min-max scaling** and categorical features are one-hot encoded.

## Suggested GitHub sections

### Data availability
The MovieLens 1M dataset used in this study is publicly available from GroupLens.

### Code availability
This repository contains the verified code for data preprocessing, feature engineering, model training, evaluation, and figure generation used in the study.

## Reproducing the paper figures

After the full pipeline finishes, all main manuscript figures are written to `outputs/figures/`.

## Quick smoke test

```bash
python -m pytest tests -q
```

## License

Add the license file that fits your journal or institutional preference before publishing.
