"""
calibrate_risk_bands.py
========================
Sets the Low / Medium / High risk bands of the prototype from DATA, not by hand.
"""
import argparse
import glob
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from feature_extraction import FEATURE_COLUMNS

TOLERANCE = 0.02


def load_features(path):
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "part-*.csv")))
        if not files:
            raise FileNotFoundError("No part-*.csv files in " + path)
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    else:
        df = pd.read_csv(path)
    for c in FEATURE_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="processed_features")
    ap.add_argument("--out", default="model/risk_bands.json")
    a = ap.parse_args()

    df = load_features(a.features)
    X, y = df[FEATURE_COLUMNS], df["label"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1, oob_score=True
    )
    model.fit(X_tr, y_tr)

    oob = model.oob_decision_function_[:, 1]
    keep = ~np.isnan(oob)
    oob, y_oob = oob[keep], y_tr.values[keep]

    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    low = max((t for t in grid if (oob < t).sum() > 0 and y_oob[oob < t].mean() <= TOLERANCE), default=0.30)
    high = min((t for t in grid if (oob >= t).sum() > 0 and (1 - y_oob[oob >= t].mean()) <= TOLERANCE), default=0.70)
    if low >= high:
        low, high = 0.30, 0.70

    print("Bands set from %d training emails (out-of-bag, tolerance %.0f%%):" % (len(oob), TOLERANCE * 100))
    print("  Low   : phishing probability < %.2f" % low)
    print("  Medium: %.2f to %.2f" % (low, high))
    print("  High  : phishing probability >= %.2f" % high)

    p_te = model.predict_proba(X_te)[:, 1]
    band = np.where(p_te < low, "Low", np.where(p_te >= high, "High", "Medium"))
    table, test_stats = [], {}
    for name in ["Low", "Medium", "High"]:
        mask = band == name
        n = int(mask.sum())
        phish = float(y_te.values[mask].mean() * 100) if n else 0.0
        test_stats[name] = {
            "emails": n,
            "share_pct": round(100.0 * n / len(y_te), 1),
            "phishing_pct": round(phish, 1),
        }
        table.append((name, n, test_stats[name]["share_pct"], test_stats[name]["phishing_pct"]))
    print("\nCheck on the unseen test set (%d emails):" % len(y_te))
    print(pd.DataFrame(table, columns=["Band", "Emails", "Share of emails (%)", "Actually phishing (%)"]).to_string(index=False))

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({
            "low": float(low),
            "high": float(high),
            "tolerance": TOLERANCE,
            "method": "Out-of-bag probabilities of the training emails; test set used only to check the bands",
            "train_emails": int(len(oob)),
            "test_emails": int(len(y_te)),
            "test_bands": test_stats,
            "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }, f, indent=2)
    print("\nSaved to " + a.out)