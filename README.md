# Football Match Performance Analysis

Capstone project (DSAI4901), The Hong Kong Polytechnic University.
Student: Tsang Hing Ho Donald · Supervisor: Prof. Han Ruijian

This project builds an open and reproducible pipeline for evaluating football match
performance from event data. It uses StatsBomb Open Data for the 2015/16 La Liga season
(380 matches) and currently includes an expected goals (xG) model with SHAP explanations.
A VAEP action-value model, team performance indicators and an interactive dashboard
will be added in the next stage.

## Repository structure

| File / folder | Description |
| --- | --- |
| `step2_download.py` | Downloads all 380 matches, converts events to SPADL and saves shot and player tables |
| `step3_eda.ipynb` | Exploratory analysis of the shot data (conversion rates, shot map, distance bins) |
| `step4_xg_baseline.ipynb` | Logistic regression xG baseline (distance and angle) and train/test split by match |
| `step5_xg_xgboost.ipynb` | XGBoost xG model with 28 features, evaluation and calibration curves |
| `step6_shap.ipynb` | SHAP explanations of the XGBoost model (PermutationExplainer) |
| `models/` | Saved XGBoost model |
| `figures/` | Figures used in the interim report |
| `requirements.txt` | Exact package versions |

The `data/` folder is not included in the repository. It is created by running
`step2_download.py`.

## Setup

Python 3.11 is required (socceraction cannot be installed on Python 3.13).

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

On macOS, XGBoost also needs the OpenMP runtime:

```bash
brew install libomp
```

## How to run

1. `python step2_download.py` (about 5–6 minutes; already downloaded matches are skipped)
2. Run the notebooks in order: `step3_eda.ipynb`, `step4_xg_baseline.ipynb`,
   `step5_xg_xgboost.ipynb`, `step6_shap.ipynb`

## Current results (76 test matches, 1,751 shots)

| Model | Log loss | Brier score | ROC-AUC |
| --- | --- | --- | --- |
| Naive (league average) | 0.3548 | 0.1009 | 0.5000 |
| Baseline (distance + angle) | 0.3045 | 0.0901 | 0.7754 |
| XGBoost (all features) | 0.2873 | 0.0851 | 0.8088 |
| StatsBomb xG | 0.2679 | 0.0782 | 0.8391 |

## Data

Data provided by StatsBomb Open Data (https://github.com/statsbomb/open-data).
The data is used under StatsBomb's terms of use, and StatsBomb is credited as the
data source for all outputs.
