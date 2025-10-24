import argparse, json, joblib, yaml
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_recall_curve
from itertools import product

from data_prep import load_data, numeric_features
from models import ModelSpec, build_model

def grid_iter(grid: dict):
    # grid like {"C":[0.1,1], "max_iter":[100]}
    keys = list(grid.keys())
    for values in product(*[grid[k] if isinstance(grid[k], (list, tuple)) else [grid[k]] for k in keys]):
        yield dict(zip(keys, values))

def main(args):
    # Load config
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    seed = cfg.get("seed", 42)
    cv_splits = cfg.get("cv_splits", 5)
    scoring_primary = cfg.get("scoring_primary", "average_precision")

    # Data
    X, y = load_data(args.data, args.target)
    num_cols = numeric_features(X)

    # Model spaces
    model_spaces = []
    for name, sub in cfg["models"].items():
        mtype = sub["type"]
        grid = {k:v for k,v in sub.items() if k not in {"type"}}
        model_spaces.append((name, mtype, grid))

    best = {"score": -np.inf, "summary": None, "model": None}

    for name, mtype, grid in model_spaces:
        for hparams in grid_iter(grid):
            spec = ModelSpec(name=name, params=hparams)
            pipe = build_model(spec, num_cols)

            # CV
            skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
            scores_ap, scores_roc = [], []
            for tr, va in skf.split(X, y):
                pipe.fit(X.iloc[tr], y.iloc[tr])
                p = pipe.predict_proba(X.iloc[va])[:,1]
                scores_ap.append(average_precision_score(y.iloc[va], p))
                scores_roc.append(roc_auc_score(y.iloc[va], p))

            mean_ap, mean_roc = float(np.mean(scores_ap)), float(np.mean(scores_roc))

            summary = {
                "model": name,
                "hparams": hparams,
                "cv_average_precision": mean_ap,
                "cv_roc_auc": mean_roc
            }

            primary = mean_ap if scoring_primary == "average_precision" else mean_roc
            if primary > best["score"]:
                best = {"score": primary, "summary": summary, "model": pipe}

            print("Tried", summary)

    # Refit best on all data
    best["model"].fit(X, y)
    joblib.dump(best["model"], args.output_model)
    with open(args.output_report, "w") as f:
        json.dump(best["summary"], f, indent=2)
    print("Saved model to", args.output_model)
    print("Summary:", best["summary"])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to CSV data")
    ap.add_argument("--target", default="Outcome")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--output_model", default="models/best_model.joblib")
    ap.add_argument("--output_report", default="reports/cv_summary.json")
    args = ap.parse_args()
    main(args)
