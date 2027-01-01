"""
chapter4_evidence.py
=====================
Creates the FIGURES and the NUMBERS for Chapter 4 from your own project files.

Run it from the project folder, after train_model.py, baseline_models.py and
calibrate_risk_bands.py have been run:

    python chapter4_evidence.py

Output
  chapter4_figures/                 PNG figures for Chapter 4 (Figures 4.1 - 4.6)
  chapter4_numbers.txt              the numbers for the tables (also printed on screen)
  chapter4_error_examples.csv       examples of misclassified emails (for the error analysis)

Needs: pandas, scikit-learn, matplotlib, and the project files feature_extraction.py and
dashboard_extras.py. Use --skip-errors if dataset/AVN_Basic.csv is not available.

Note: the error analysis re-extracts the features with the Python version of the feature
extraction and retrains the Random Forest with the same settings and the same split as
train_model.py. Its numbers can differ slightly from your Spark run, so use it to explain
WHAT kinds of emails are misclassified, and quote the headline results from your own run.
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from feature_extraction import FEATURE_COLUMNS, extract_features_python
import dashboard_extras as d

try:
    from matplotlib.figure import Figure
except ImportError:
    raise SystemExit("matplotlib is required: pip install matplotlib")

FIG_DIR = "chapter4_figures"
OUT_TXT = "chapter4_numbers.txt"
LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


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


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    say("  saved " + path)


# ----------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------
def fig_class_distribution(df):
    counts = [int((df["label"] == 0).sum()), int((df["label"] == 1).sum())]
    fig, ax = d._new_figure(6, 4)
    bars = ax.bar(["Legitimate", "Phishing"], counts, color=["#6d8cb1", "#1f5fbf"], width=0.55, zorder=3)
    ax.yaxis.grid(True, color="#e6ebf2")
    ax.set_axisbelow(True)
    total = sum(counts)
    for bar, n in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, n + total * 0.01, "{:,}\n({:.1f}%)".format(n, 100.0 * n / total),
                ha="center", va="bottom", fontsize=11, color="#13243b")
    ax.set_ylim(0, max(counts) * 1.18)
    ax.set_ylabel("Number of emails", color="#51627a")
    ax.tick_params(axis="x", labelsize=12)
    save(fig, "fig_4_1_class_distribution.png")


def fig_length_by_class(df):
    data = [df.loc[df["label"] == 0, "body_length"].clip(lower=1), df.loc[df["label"] == 1, "body_length"].clip(lower=1)]
    fig, ax = d._new_figure(6.4, 4.4)
    box = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops={"color": "#13243b", "linewidth": 2})
    for patch, color in zip(box["boxes"], ["#9db0c7", "#3478db"]):
        patch.set_facecolor(color)
        patch.set_edgecolor("#51627a")
    ax.set_yscale("log")
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Legitimate", "Phishing"], fontsize=12)
    ax.yaxis.grid(True, color="#e6ebf2")
    ax.set_axisbelow(True)
    for i, series in enumerate(data, start=1):
        ax.text(i + 0.32, series.median(), "median %s" % "{:,.0f}".format(series.median()), va="center", fontsize=10, color="#13243b")
    ax.set_ylabel("Email body length (characters, log scale)", color="#51627a")
    save(fig, "fig_4_2_body_length_by_class.png")


def fig_risk_levels(bands):
    stats = bands.get("test_bands")
    if not stats:
        say("  (risk_bands.json has no test_bands - skipping Figure 4.6)")
        return
    names = ["Low", "Medium", "High"]
    colors = ["#20b486", "#e7a52e", "#d64545"]
    fig = Figure(figsize=(9.5, 4))
    fig.patch.set_alpha(0)
    ax1, ax2 = fig.subplots(1, 2)
    for ax, key, title, fmt in [(ax1, "share_pct", "Share of test emails (%)", "{:.1f}%"),
                                (ax2, "phishing_pct", "Emails that were actually phishing (%)", "{:.1f}%")]:
        values = [float(stats[n][key]) for n in names]
        bars = ax.bar(names, values, color=colors, width=0.55, zorder=3)
        ax.set_facecolor("none")
        ax.yaxis.grid(True, color="#e6ebf2")
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.set_ylim(0, 112)
        ax.set_title(title, fontsize=11, color="#334760")
        ax.tick_params(length=0, colors="#51627a")
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 2, fmt.format(v), ha="center", fontsize=11, color="#13243b")
    fig.subplots_adjust(wspace=0.25)
    save(fig, "fig_4_6_risk_levels.png")


def make_figures(df):
    say("FIGURES")
    fig_class_distribution(df)
    fig_length_by_class(df)

    base = d.load_baseline_results()
    if base is not None:
        save(d._grouped_figure(base, d._axis_floor(base), height=4.6), "fig_4_4_model_comparison.png")
    else:
        say("  model/baseline_comparison.csv not found - skipping Figure 4.4 (run baseline_models.py)")

    parsed = d.parse_evaluation_results()
    if parsed and all(parsed["cm"].get(k) is not None for k in ("TN", "FP", "FN", "TP")):
        cm = parsed["cm"]
        save(d._confusion_figure(cm["TN"], cm["FP"], cm["FN"], cm["TP"]), "fig_4_3_confusion_matrix.png")
    else:
        say("  model/evaluation_results.txt not found - skipping Figure 4.3 (run train_model.py)")

    imp = d.load_importance_df()
    if imp is not None:
        save(d._importance_figure(imp.head(10)), "fig_4_5_feature_importance.png")
    else:
        say("  model/feature_importance.csv not found - skipping Figure 4.5 (run train_model.py)")

    if os.path.exists("model/risk_bands.json"):
        with open("model/risk_bands.json") as f:
            fig_risk_levels(json.load(f))
    else:
        say("  model/risk_bands.json not found - skipping Figure 4.6 (run calibrate_risk_bands.py)")
    say()


# ----------------------------------------------------------------------------------------
# Numbers for the tables
# ----------------------------------------------------------------------------------------
def describe(df):
    y = df["label"]
    say("CLASS DISTRIBUTION (cleaned data): legitimate %d | phishing %d | total %d | phishing share %.1f%%"
        % ((y == 0).sum(), (y == 1).sum(), len(y), 100 * y.mean()))
    say()
    say("TABLE 4.3 - PROFILE OF THE TWO CLASSES (median / mean)")
    say("%-26s %-22s %-22s" % ("Feature", "Legitimate", "Phishing"))
    for col in ["subject_length", "body_length", "word_count", "url_count", "max_url_length"]:
        L, P = df[df.label == 0][col], df[df.label == 1][col]
        say("%-26s %-22s %-22s" % (col, "%.0f / %.1f" % (L.median(), L.mean()), "%.0f / %.1f" % (P.median(), P.mean())))
    for col, label in [("has_url", "Emails with at least one URL (%)"), ("has_ip_url", "Emails with an IP-address URL (%)"),
                       ("body_has_click_keyword", "Emails containing 'click here' (%)")]:
        say("%-26s %-22s %-22s" % (label[:26], "%.1f" % (100 * df[df.label == 0][col].mean()), "%.1f" % (100 * df[df.label == 1][col].mean())))
    for text, fn in [("Short emails <= 300 chars (%)", lambda s: s <= 300), ("Long emails >= 2000 chars (%)", lambda s: s >= 2000)]:
        say("%-26s %-22s %-22s" % (text[:26], "%.1f" % (100 * fn(df[df.label == 0].body_length).mean()), "%.1f" % (100 * fn(df[df.label == 1].body_length).mean())))
    say("Emails without any URL: %.1f%% of all cleaned emails" % (100 * (df.has_url == 0).mean()))
    say()
    say("TABLE 4.4 - HOW OFTEN EACH WARNING-SIGN FEATURE IS PRESENT, AND HOW MANY OF THOSE EMAILS ARE PHISHING")
    say("(baseline phishing rate = %.1f%%)" % (100 * y.mean()))
    for col, cond in [("credential_request_count", lambda s: s > 0), ("sensitive_info_request_count", lambda s: s > 0),
                      ("has_password_request", lambda s: s == 1), ("threat_keyword_count", lambda s: s > 0),
                      ("time_pressure_keyword_count", lambda s: s > 0), ("reply_request_count", lambda s: s > 0),
                      ("no_url_but_suspicious", lambda s: s == 1), ("has_ip_url", lambda s: s == 1)]:
        m = cond(df[col])
        say("  %-30s present in %5d emails (%.1f%%) | phishing rate %.1f%%" % (col, m.sum(), 100 * m.mean(), 100 * y[m].mean()))
    say()
    imp = d.load_importance_df()
    if imp is not None:
        totals = imp.groupby("Group")["Importance (%)"].sum()
        say("FEATURE IMPORTANCE BY GROUP: " + " | ".join("%s %.1f%%" % (g, totals.get(g, 0.0)) for g in d.GROUP_ORDER))
        say("TOP 10: " + ", ".join("%s %.2f%%" % (r.feature, r["Importance (%)"]) for _, r in imp.head(10).iterrows()))
        say()



def ablation(df):
    """Does adding the 8 extra indicators help, overall and for emails without any URL?"""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    X, y = df[FEATURE_COLUMNS], df["label"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    make = lambda: RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1)
    m23 = make().fit(X_tr[FEATURE_COLUMNS[:23]], y_tr)
    m31 = make().fit(X_tr, y_tr)
    say("TABLE 4.9 - EFFECT OF THE 8 ADDITIONAL FEATURES (accuracy / recall / F1, %)")
    for name, mask in [("All test emails", pd.Series(True, index=X_te.index)),
                       ("Test emails without any URL", X_te.url_count == 0),
                       ("Test emails with a URL", X_te.url_count > 0)]:
        yt = y_te[mask]
        row = []
        for label, m, cols in [("23 features", m23, FEATURE_COLUMNS[:23]), ("31 features", m31, FEATURE_COLUMNS)]:
            p = m.predict(X_te.loc[mask, cols])
            row.append("%s: %.2f / %.2f / %.2f" % (label, 100 * accuracy_score(yt, p), 100 * recall_score(yt, p), 100 * f1_score(yt, p)))
        say("  %-30s n=%5d | %s" % (name, int(mask.sum()), " | ".join(row)))
    say()

# ----------------------------------------------------------------------------------------
# Error analysis (needs the raw dataset)
# ----------------------------------------------------------------------------------------
def clean_text(text, n):
    text = re.sub(r"\S+@\S+", "<email>", str(text))
    text = re.sub(r"\s+", " ", text).strip()
    return text[:n] + ("..." if len(text) > n else "")


def error_analysis(dataset_path):
    say("ERROR ANALYSIS (Python feature extraction, same split and settings as train_model.py)")
    raw = pd.read_csv(dataset_path)
    raw["label"] = pd.to_numeric(raw["label"], errors="coerce")
    raw = raw[raw["label"].isin([0, 1])].copy()
    raw = raw[raw["body"].notna() & (raw["body"].astype(str).str.strip() != "")]
    raw = raw[~raw["body"].astype(str).str.strip().str.lower().isin(["nan", "none", "null"])]
    raw["subject"] = raw["subject"].fillna("")
    raw = raw.drop_duplicates(subset=["body"]).reset_index(drop=True)
    feats = pd.DataFrame([extract_features_python(s, b) for s, b in zip(raw["subject"], raw["body"])], columns=FEATURE_COLUMNS)
    y = raw["label"].astype(int)

    idx = np.arange(len(raw))
    tr, te = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1)
    model.fit(feats.iloc[tr], y.iloc[tr])
    proba = model.predict_proba(feats.iloc[te])[:, 1]
    pred = (proba >= 0.5).astype(int)
    test = raw.iloc[te].copy()
    test["pred"], test["p_phish"] = pred, proba
    test = pd.concat([test.reset_index(drop=True), feats.iloc[te].reset_index(drop=True)], axis=1)

    groups = {"Correct phishing (TP)": test[(test.label == 1) & (test.pred == 1)],
              "Missed phishing (FN)": test[(test.label == 1) & (test.pred == 0)],
              "Correct legitimate (TN)": test[(test.label == 0) & (test.pred == 0)],
              "False alarm (FP)": test[(test.label == 0) & (test.pred == 1)]}
    say("TABLE 4.8 - CHARACTERISTICS OF CORRECT AND INCORRECT PREDICTIONS")
    say("%-26s %7s %14s %14s %14s" % ("Group", "Emails", "Median chars", "Median words", "Has URL (%)"))
    for name, g in groups.items():
        say("%-26s %7d %14.0f %14.0f %14.1f" % (name, len(g), g.body_length.median(), g.word_count.median(), 100 * g.has_url.mean()))
    say()

    rng = np.random.RandomState(1)
    rows = []
    for name, tag in [("Missed phishing (FN)", "FN"), ("False alarm (FP)", "FP")]:
        g = groups[name]
        pick = g.iloc[rng.permutation(len(g))[:4]]
        say("EXAMPLES - %s (4 random cases)" % name)
        for _, r in pick.iterrows():
            say("  P(phishing)=%.2f | %d chars | URL: %s | subject: %s" % (r.p_phish, r.body_length, "yes" if r.has_url else "no", clean_text(r.subject, 50)))
            say("     %s" % clean_text(r.body, 140))
            rows.append({"type": tag, "p_phishing": round(r.p_phish, 2), "body_length": int(r.body_length),
                         "has_url": int(r.has_url), "subject": clean_text(r.subject, 80), "excerpt": clean_text(r.body, 220)})
        say()
    pd.DataFrame(rows).to_csv("chapter4_error_examples.csv", index=False)

    # why the hand-set risk points were replaced
    say("HAND-SET RISK POINTS VS THE MODEL PROBABILITY (test set)")
    t = test
    pts = (2 * (t.credential_request_count > 0) + 2 * (t.sensitive_info_request_count > 0) + 2 * (t.has_password_request == 1)
           + 1 * (t.threat_keyword_count > 0) + 1 * (t.time_pressure_keyword_count > 0) + 1 * (t.reply_request_count > 0)
           + 2 * (t.no_url_but_suspicious == 1) + 2 * (t.has_ip_url == 1) + 2 * (t.suspicious_url_keyword_count >= 3))
    say("  ROC-AUC, hand-set points: %.3f | Random Forest probability: %.3f" % (roc_auc_score(t.label, pts), roc_auc_score(t.label, t.p_phish)))
    miss = t.pred == 0
    for thr in (4, 8):
        flag = miss & (pts >= thr)
        caught = int(((t.label == 1) & flag).sum())
        say("  Model says legitimate and points >= %d: %d warnings, %d real phishing, %d false alarms" % (thr, flag.sum(), caught, flag.sum() - caught))
    say()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="processed_features")
    ap.add_argument("--dataset", default="dataset/AVN_Basic.csv")
    ap.add_argument("--skip-errors", action="store_true")
    a = ap.parse_args()

    features = load_features(a.features)
    make_figures(features)
    describe(features)
    ablation(features)
    if a.skip_errors or not os.path.exists(a.dataset):
        say("(error analysis skipped - dataset not found or --skip-errors used)")
    else:
        error_analysis(a.dataset)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES))
    print("Numbers saved to " + OUT_TXT)
