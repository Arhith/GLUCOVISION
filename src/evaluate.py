import argparse, json, joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score, precision_recall_curve

from data_prep import load_data

def tune_threshold(y_true, y_prob):
    prec, rec, thr = precision_recall_curve(y_true, y_prob)
    f1 = 2*(prec*rec)/(prec+rec+1e-9)
    idx = int(np.nanargmax(f1))
    return float(thr[max(idx-1,0)]), float(f1[max(idx-1,0)])

def main(args):
    X, y = load_data(args.data, args.target)
    model = joblib.load(args.model_path)
    y_prob = model.predict_proba(X)[:,1]

    roc = float(roc_auc_score(y, y_prob))
    ap = float(average_precision_score(y, y_prob))
    thr, best_f1 = tune_threshold(y, y_prob)
    y_pred = (y_prob >= thr).astype(int)

    report = classification_report(y, y_pred, output_dict=True)
    cm = confusion_matrix(y, y_pred).tolist()

    out = {
        "roc_auc": roc,
        "average_precision": ap,
        "best_threshold_f1": best_f1,
        "threshold": thr,
        "confusion_matrix": cm,
        "classification_report": report
    }
    with open(args.output_json, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--target", default="Outcome")
    ap.add_argument("--output_json", default="reports/eval.json")
    args = ap.parse_args()
    main(args)
