"""
evaluate_safeguard.py
=====================
Reproducibly computes:
  1. Exact Table 4.9 structural characteristics on the SAME saved Random Forest
     model and PySpark-partitioned 80:20 test split as Table 4.8.
  2. Empirical evaluation of the app.py Length-Bias Safeguard on the 10,692 test emails.
"""
import glob
import os
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from feature_extraction import FEATURE_COLUMNS


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    files = sorted(glob.glob(os.path.join(base, "processed_features", "part-*.csv")))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    for c in FEATURE_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)

    X, y = df[FEATURE_COLUMNS], df["label"]
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = joblib.load(os.path.join(base, "model", "random_forest_model.pkl"))
    raw_pred = model.predict(X_te)

    te = X_te.copy()
    te["label"] = y_te.values
    te["pred"] = raw_pred

    print("=== TABLE 4.9 (EXACT SAME SPLIT AS TABLE 4.8) ===")
    for name, mask in [
        ("True Positives (TP)", (te.label == 1) & (te.pred == 1)),
        ("False Negatives (FN)", (te.label == 1) & (te.pred == 0)),
        ("True Negatives (TN)", (te.label == 0) & (te.pred == 0)),
        ("False Positives (FP)", (te.label == 0) & (te.pred == 1)),
    ]:
        g = te[mask]
        print(f"  {name:22s}: n={len(g):4d} | med_body={g.body_length.median():.0f} | med_words={g.word_count.median():.0f} | has_url={100*g.has_url.mean():.1f}%")

    has_warn = (
        (X_te.credential_request_count > 0)
        | (X_te.sensitive_info_request_count > 0)
        | (X_te.has_password_request == 1)
        | (X_te.threat_keyword_count > 0)
        | (X_te.time_pressure_keyword_count > 0)
        | (X_te.reply_request_count > 0)
        | (X_te.no_url_but_suspicious == 1)
        | (X_te.has_ip_url == 1)
        | (X_te.suspicious_url_keyword_count >= 3)
    )
    has_any_ind = (
        has_warn
        | (X_te.url_count > 0)
        | (X_te.suspicious_word_count > 0)
        | (X_te.urgent_keyword_count > 0)
        | (X_te.financial_keyword_count > 0)
        | (X_te.body_has_click_keyword > 0)
        | (X_te.html_tag_count > 0)
    )
    override = (raw_pred == 1) & (~has_any_ind) & (X_te.body_length <= 300)
    sg_pred = raw_pred.copy()
    sg_pred[override] = 0

    tn, fp, fn, tp = confusion_matrix(y_te, sg_pred, labels=[0, 1]).ravel()
    print("\n=== LENGTH-BIAS SAFEGUARD TEST-SET EVALUATION ===")
    print(f"  Triggered: {int(override.sum())} / {len(y_te)} ({100*override.mean():.2f}%)")
    print(f"  FP rescued: {int(((y_te == 0) & override).sum())} | FN introduced: {int(((y_te == 1) & override).sum())}")
    print(f"  Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"  Acc={100*accuracy_score(y_te, sg_pred):.2f}% | Prec={100*precision_score(y_te, sg_pred):.2f}% | Rec={100*recall_score(y_te, sg_pred):.2f}% | F1={100*f1_score(y_te, sg_pred):.2f}%")


if __name__ == "__main__":
    main()
