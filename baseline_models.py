"""
baseline_models.py
===================
Compares the proposed Random Forest (31 features) against three baseline models on the
SAME data and the SAME stratified 80:20 split (random_state = 42) used in train_model.py.
Also runs 5-fold stratified cross-validation on the proposed Random Forest.
"""
import argparse
import glob
import os
import time
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from feature_extraction import FEATURE_COLUMNS

REPORT_FEATURES = FEATURE_COLUMNS[:23]   # 13 URL-based + 10 email-based (Tables 3.7 / 3.8)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
    GB_NAME = "XGBoost"
except ImportError:
    HAS_XGB = False
    GB_NAME = "Gradient Boosting (sklearn, XGBoost substitute)"
    print("WARNING: xgboost is not installed - using scikit-learn gradient boosting instead.")
    print("         Run 'pip install xgboost' and re-run to report real XGBoost results.\n")


def make_gb(y_train):
    if HAS_XGB:
        pos = max(int((y_train == 1).sum()), 1)
        neg = int((y_train == 0).sum())
        return XGBClassifier(
            n_estimators=200,
            scale_pos_weight=neg / pos,
            random_state=42,
            n_jobs=-1,
            eval_metric="logloss",
        )
    return HistGradientBoostingClassifier(class_weight="balanced", random_state=42)


def load_features(path):
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "part-*.csv")))
        if not files:
            raise FileNotFoundError(f"No part-*.csv files in {path}")
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    else:
        df = pd.read_csv(path)
    for c in FEATURE_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
    return df


def evaluate(name, model, cols, X_tr, X_te, y_tr, y_te):
    t0 = time.time()
    model.fit(X_tr[cols], y_tr)
    pred = model.predict(X_te[cols])
    proba = model.predict_proba(X_te[cols])[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
    print(f"  done: {name} ({time.time() - t0:.1f}s)")
    return {
        "Model": name,
        "Features": len(cols),
        "Accuracy": accuracy_score(y_te, pred),
        "Precision": precision_score(y_te, pred, zero_division=0),
        "Recall": recall_score(y_te, pred, zero_division=0),
        "F1-score": f1_score(y_te, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_te, proba),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="processed_features")
    ap.add_argument("--out", default="model/baseline_comparison.csv")
    a = ap.parse_args()

    df = load_features(a.features)
    X, y = df[FEATURE_COLUMNS], df["label"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Records: {len(df)} | train: {len(X_tr)} | test: {len(X_te)}")
    print(f"Majority-class accuracy (sanity floor, no model): {max(y_te.mean(), 1 - y_te.mean()) * 100:.2f}%\n")

    rf = lambda: RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1)
    experiments = [
        ("Logistic Regression",         make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")), FEATURE_COLUMNS),
        ("Decision Tree",               DecisionTreeClassifier(random_state=42, class_weight="balanced"), FEATURE_COLUMNS),
        (GB_NAME,                       make_gb(y_tr), FEATURE_COLUMNS),
        ("Random Forest (23 features)", rf(), REPORT_FEATURES),
        ("Random Forest (31 features)", rf(), FEATURE_COLUMNS),
    ]
    rows = [evaluate(n, m, c, X_tr, X_te, y_tr, y_te) for n, m, c in experiments]
    res = pd.DataFrame(rows)

    show = res.copy()
    for c in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]:
        show[c] = (show[c] * 100).round(2)
    print("\n" + show.to_string(index=False))

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    res.round(4).to_csv(a.out, index=False)
    print(f"\nSaved to {a.out}")

    # 5-fold stratified cross-validation check for the proposed model
    print("\nRunning 5-fold stratified cross-validation for Random Forest (31 features)...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_validate(
        rf(), X, y, cv=cv, scoring=["accuracy", "precision", "recall", "f1", "roc_auc"], n_jobs=-1
    )
    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        vals = cv_scores[f"test_{metric}"] * 100
        print(f"  5-fold {metric:<9}: {vals.mean():.2f}% +/- {vals.std():.2f}%")