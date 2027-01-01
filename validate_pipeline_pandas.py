"""
validate_pipeline_pandas.py
============================
Pandas equivalent of the cleaning + feature extraction steps, using the
EXACT SAME extract_features_python() from feature_extraction.py that the
Streamlit app uses.
"""

import os
import pandas as pd

from feature_extraction import extract_features_python, FEATURE_COLUMNS


def clean_dataset(input_path):
    df = pd.read_csv(input_path)
    print(f"Original records: {len(df)}")
    print(df["label"].value_counts(dropna=False))

    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df[df["label"].isin([0, 1])].copy()
    df["label"] = df["label"].astype(int)

    df = df[df["body"].notna()]
    df = df[df["body"].astype(str).str.strip() != ""]
    df = df[~df["body"].astype(str).str.strip().str.lower().isin(["nan", "none", "null"])]
    df["subject"] = df["subject"].fillna("")
    df = df.drop_duplicates(subset=["body"]).reset_index(drop=True)

    print(f"\nCleaned records: {len(df)}")
    print(df["label"].value_counts().sort_index())
    return df


def build_features(df):
    records = [
        (*extract_features_python(subject, body), int(label))
        for subject, body, label in zip(df["subject"], df["body"], df["label"])
    ]
    return pd.DataFrame(records, columns=FEATURE_COLUMNS + ["label"])


if __name__ == "__main__":
    df = clean_dataset("dataset/AVN_Basic.csv")
    feature_df = build_features(df)

    out_path = "reports/validation_feature_dataset.csv"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    feature_df.to_csv(out_path, index=False)

    print(f"\nFeature dataset shape: {feature_df.shape}")
    print(f"Saved to {out_path}")