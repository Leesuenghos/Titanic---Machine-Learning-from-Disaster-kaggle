# Kaggle Titanic – XGBoost Baseline
Reproducible pipeline: feature engineering → 5-fold CV → final inference.

## Data
Do **not** re-host data. Download via Kaggle CLI:
1) pip install kaggle
2) Place `kaggle.json` under `~/.kaggle/` (Windows: `%USERPROFILE%\.kaggle\`)
3) `kaggle competitions download -c titanic && unzip titanic.zip -d data/`

## Run
pip install -r requirements.txt
python titanic_xgb.py  # prints CV scores and writes submission_refactored.csv
