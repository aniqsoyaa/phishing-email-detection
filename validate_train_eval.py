"""
validate_train_eval.py
=======================
Trains and evaluates a Random Forest on the FULL cleaned dataset produced by
validate_pipeline_pandas.py as an independent cross-check against train_model.py.
"""

import argparse
import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from feature_extraction import FEATURE_COLUMNS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="reports/validation_feature_dataset.csv")
    parser.add_argument("--out", default="reports/validation_results.json")
    parser.add_argument("--save-model", action="store_true", help="Also save validation .pkl to model/")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    X = df[FEATURE_COLUMNS]
    y = df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    print(f"Total records   : {len(df)}")
    print(f"Training records: {len(X_train)}")
    print(f"Testing records : {len(X_test)}\n")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}\n")
    print(f"TN={tn} FP={fp} FN={fn} TP={tp}")

    importances = dict(sorted(zip(FEATURE_COLUMNS, model.feature_importances_), key=lambda x: -x[1]))
    print("\nTop 10 feature importances:")
    for k, v in list(importances.items())[:10]:
        print(f"  {k}: {v:.4f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "total_records": len(df),
            "train_records": len(X_train),
            "test_records": len(X_test),
            "top_features": {k: round(float(v), 4) for k, v in list(importances.items())[:10]},
        }, f, indent=2)
    print(f"\nSaved metrics to {args.out}")

    if args.save_model:
        os.makedirs("model", exist_ok=True)
        joblib.dump(model, "model/random_forest_model_validation.pkl")
        print("Saved validation model to model/random_forest_model_validation.pkl")


if __name__ == "__main__":
    main()