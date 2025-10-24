# GlucoVision — Diabetes Risk Prediction (Your Original Version)

GlucoVision is a fresh, **from-scratch** take on diabetes risk prediction.
It uses a clean, modular pipeline with cross‑validation, robust metrics (ROC‑AUC, PR‑AUC, F1),
and simple model comparison (LogReg vs RandomForest).

This repo is **not** a fork or copy of any prior project; it’s your own implementation.
You can later point to a public dataset (e.g., Pima Indians Diabetes) or bring your own.
A small *synthetic* dataset is included so everything runs out-of-the-box.

## Features
- `src/` modular sklearn pipelines (impute → scale → model)
- Stratified CV with model selection by PR‑AUC
- Threshold tuning for best F1 on validation
- Reproducible reports and saved artifacts in `models/` and `reports/`
- Lightweight dependencies only

## Quickstart
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/train.py --data data/synthetic/diabetes_synth.csv --target Outcome
python src/evaluate.py --data data/synthetic/diabetes_synth.csv --model_path models/best_model.joblib --target Outcome
```

## Use your own data
- CSV with numeric columns is ideal. If using the **Pima Indians Diabetes** dataset,
  rename the target column to `Outcome` (0/1). Typical columns:
  `Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome`.

## Notebook
See `notebooks/01_eda.ipynb` for a quick interactive walkthrough.

## Roadmap
- Add calibration curves & confidence intervals
- Add permutation feature importance report
- Optional: Hydra/MLflow, Docker, DVC
