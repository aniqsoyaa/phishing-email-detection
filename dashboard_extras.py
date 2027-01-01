"""
dashboard_extras.py
====================
Extra Streamlit components for app.py. Place this file in the same folder as app.py.

  inject_extra_css()                       small CSS additions (tabs, info table, insight box)
  render_model_comparison(compact, key)    chart + table comparing the proposed Random Forest with
                                           the baseline models (reads model/baseline_comparison.csv,
                                           which is created by baseline_models.py)
  render_reports_page(model)               the complete "Reports & Features" page in four tabs:
                                           Model Performance | Model Comparison |
                                           Feature Importance | Feature Dictionary

Charts are drawn with matplotlib (pip install matplotlib) and shown with st.pyplot.
"""
import html
import os
import re

import pandas as pd
import streamlit as st

try:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Patch, Rectangle
    HAS_MPL = True
except ImportError:          # the app still works; charts are replaced by a short message
    HAS_MPL = False

from feature_extraction import FEATURE_COLUMNS


# ============================================================
# Paths and constants
# ============================================================
EVALUATION_PATH = "model/evaluation_results.txt"
FEATURE_IMPORTANCE_PATH = "model/feature_importance.csv"
BASELINE_PATH = "model/baseline_comparison.csv"

METRICS = ["Accuracy", "Precision", "Recall", "F1-score"]

PROPOSED_NAME = "Random Forest (31 features)"
ABLATION_NAME = "Random Forest (23 features)"

COLOR_PROPOSED = "#1f5fbf"
COLOR_ABLATION = "#e7a52e"
COLORS_BASELINE = ["#b9c5d6", "#93a8c4", "#6d8cb1", "#4f739f"]

GROUP_ORDER = ["URL-based", "Email-based", "Additional indicators"]
GROUP_COLORS = {
    "URL-based": "#3478db",
    "Email-based": "#20b486",
    "Additional indicators": "#e7a52e",
}

URL_FEATURES = [
    "url_count", "has_url", "avg_url_length", "max_url_length", "has_http", "has_https",
    "has_www", "dot_count", "slash_count", "special_char_count", "digit_count",
    "has_ip_url", "suspicious_url_keyword_count",
]
EMAIL_FEATURES = [
    "subject_length", "body_length", "word_count", "urgent_keyword_count",
    "suspicious_word_count", "financial_keyword_count", "uppercase_word_count",
    "email_address_count", "html_tag_count", "body_has_click_keyword",
]

FEATURE_DESCRIPTIONS = {
    "url_count": "Number of URLs found in the email body",
    "has_url": "Whether the email contains at least one URL",
    "avg_url_length": "Average length of the URLs",
    "max_url_length": "Length of the longest URL",
    "has_http": "Whether a URL uses http://",
    "has_https": "Whether a URL uses https://",
    "has_www": "Whether a URL contains www",
    "dot_count": "Number of dots in the URLs",
    "slash_count": "Number of slashes in the URLs",
    "special_char_count": "Number of special characters in the URLs",
    "digit_count": "Number of digits in the URLs",
    "has_ip_url": "Whether a URL uses an IP address",
    "suspicious_url_keyword_count": "Suspicious keywords in URLs (login, verify, secure, ...)",
    "subject_length": "Number of characters in the subject",
    "body_length": "Number of characters in the body",
    "word_count": "Number of words in the body",
    "urgent_keyword_count": "Occurrences of urgency-related words",
    "suspicious_word_count": "Occurrences of phishing-related words (verify, password, ...)",
    "financial_keyword_count": "Occurrences of finance-related words (bank, payment, ...)",
    "uppercase_word_count": "Number of fully uppercase words",
    "email_address_count": "Number of email addresses in the body",
    "html_tag_count": "Number of HTML tags in the body",
    "body_has_click_keyword": "Whether the body contains 'click here'",
    "credential_request_count": "Phrases asking for passwords or login details",
    "sensitive_info_request_count": "Phrases asking for personal or financial data",
    "threat_keyword_count": "Threatening words (suspended, closed, blocked, ...)",
    "time_pressure_keyword_count": "Time-pressure phrases (within 24 hours, immediately, ...)",
    "reply_request_count": "Phrases asking the user to reply or send information",
    "has_password_request": "Whether the body contains the word 'password'",
    "has_sensitive_info_request": "Whether any sensitive-information request is present",
    "no_url_but_suspicious": "No URL, but credential / threat / pressure indicators present",
}


def feature_group(name):
    if name in URL_FEATURES:
        return "URL-based"
    if name in EMAIL_FEATURES:
        return "Email-based"
    return "Additional indicators"


# ============================================================
# Small UI helpers
# ============================================================
def inject_extra_css():
    st.markdown(
        """<style>
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    flex-wrap: wrap;
    background: rgba(255, 255, 255, 0.52);
    backdrop-filter: blur(18px) saturate(180%);
    -webkit-backdrop-filter: blur(18px) saturate(180%);
    border: 1px solid rgba(255, 255, 255, 0.86);
    border-radius: 14px;
    padding: 5px;
    margin-bottom: 16px;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.045), inset 0 1px 0 rgba(255, 255, 255, 0.9);
}
.stTabs [data-baseweb="tab"] {
    font-weight: 620;
    font-size: 13px;
    color: #475569;
    padding: 7px 12px;
    border-radius: 10px !important;
    border-bottom: none !important;
    transition: all 0.18s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    background: rgba(255, 255, 255, 0.58);
    color: #0f172a;
}
.stTabs [aria-selected="true"] {
    color: #0060c7 !important;
    background: rgba(255, 255, 255, 0.88) !important;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.08) !important;
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
    background-color: transparent !important;
    height: 0 !important;
}
.info-table { width: 100%; border-collapse: collapse; font-size: 13px; }
.info-table td { padding: 10px 6px; border-bottom: 1px solid rgba(15, 23, 42, 0.07); }
.info-table tr:last-child td { border-bottom: none; }
.info-table td:first-child { color: #5b6b82; width: 48%; }
.info-table td:last-child { color: #0f172a; font-weight: 650; text-align: right; }
.insight-box {
    box-sizing: border-box;
    width: auto;
    max-width: 100%;
    background: rgba(0, 122, 255, 0.09);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(0, 122, 255, 0.22);
    color: #0c4a8a;
    border-radius: 13px;
    padding: 11px 15px;
    font-size: 13px;
    margin-top: 10px;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.65);
}
.note-text { color: #64748b; font-size: 11.5px; margin-top: 7px; }
</style>""",
        unsafe_allow_html=True,
    )


def _card_header(title, subtitle=""):
    st.markdown(
        '<div class="card-title">%s</div><div class="card-subtitle">%s</div>'
        % (html.escape(title), html.escape(subtitle)),
        unsafe_allow_html=True,
    )


def _kpi(label, value, css_class, note=""):
    st.markdown(
        '<div class="kpi-card %s"><div class="kpi-label">%s</div>'
        '<div class="kpi-value">%s</div><div class="kpi-note">%s</div></div>'
        % (css_class, html.escape(label), html.escape(str(value)), html.escape(note)),
        unsafe_allow_html=True,
    )


def _info_table(rows):
    body = "".join(
        "<tr><td>%s</td><td>%s</td></tr>" % (html.escape(str(k)), html.escape(str(v)))
        for k, v in rows
    )
    st.markdown('<table class="info-table">%s</table>' % body, unsafe_allow_html=True)


def _insight(text):
    st.markdown('<div class="insight-box">%s</div>' % html.escape(text), unsafe_allow_html=True)


def _note(text):
    st.markdown('<div class="note-text">%s</div>' % html.escape(text), unsafe_allow_html=True)


def _need_mpl():
    """Return True if matplotlib is available; otherwise show a short hint."""
    if not HAS_MPL:
        st.info("Charts need matplotlib. Install it with: pip install matplotlib")
    return HAS_MPL


def _show(fig):
    try:
        st.pyplot(fig)
    except Exception as error:   # never let a chart break the whole page
        st.warning("The chart could not be displayed: %s" % error)


def _new_figure(width, height):
    fig = Figure(figsize=(width, height))
    fig.patch.set_alpha(0)
    ax = fig.subplots()
    ax.set_facecolor("none")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cfd8e3")
    ax.tick_params(colors="#51627a", length=0)
    return fig, ax


# ============================================================
# Data loading
# ============================================================
def _display_name(model_name):
    if model_name == PROPOSED_NAME:
        return "Random Forest (proposed)"
    if model_name.startswith("Gradient Boosting"):
        return "Gradient Boosting"
    return model_name


def _role(model_name):
    if model_name == PROPOSED_NAME:
        return "Proposed"
    if model_name == ABLATION_NAME:
        return "Ablation"
    return "Baseline"


def load_baseline_results():
    """Read model/baseline_comparison.csv (written by baseline_models.py). Returns None if unavailable."""
    if not os.path.exists(BASELINE_PATH):
        return None
    try:
        df = pd.read_csv(BASELINE_PATH)
        if "Model" not in df.columns or any(m not in df.columns for m in METRICS):
            return None
        df = df.copy()
        for metric in METRICS:
            df[metric] = pd.to_numeric(df[metric], errors="coerce")
        df = df.dropna(subset=METRICS)
        if df.empty:
            return None
        if float(df[METRICS].max().max()) <= 1.0:      # stored as fractions -> convert to %
            df[METRICS] = df[METRICS] * 100
        df["Display"] = df["Model"].astype(str).map(_display_name)
        df["Role"] = df["Model"].astype(str).map(_role)
        df = df[df["Role"] != "Ablation"].copy()     # the dashboard compares baselines with the proposed model only
        if df.empty:
            return None
        order = {"Baseline": 0, "Proposed": 1}
        df["_order"] = df["Role"].map(order)
        df = df.sort_values("_order", kind="stable").drop(columns="_order").reset_index(drop=True)
        return df
    except Exception:
        return None


def load_importance_df():
    if not os.path.exists(FEATURE_IMPORTANCE_PATH):
        return None
    try:
        df = pd.read_csv(FEATURE_IMPORTANCE_PATH)
        if "feature" not in df.columns:
            return None
        value_col = None
        for candidate in ("importance", "feature_importance", "importance_score"):
            if candidate in df.columns:
                value_col = candidate
                break
        if value_col is None:
            numeric = df.select_dtypes(include="number").columns
            if len(numeric) == 0:
                return None
            value_col = numeric[0]
        out = df[["feature", value_col]].copy()
        out.columns = ["feature", "importance"]
        out["importance"] = pd.to_numeric(out["importance"], errors="coerce")
        out = out.dropna().sort_values("importance", ascending=False).reset_index(drop=True)
        out["Group"] = out["feature"].map(feature_group)
        out["Importance (%)"] = out["importance"] * 100
        out["Rank"] = range(1, len(out) + 1)
        return out
    except Exception:
        return None


def parse_evaluation_results():
    """Parse model/evaluation_results.txt written by train_model.py."""
    if not os.path.exists(EVALUATION_PATH):
        return None
    try:
        with open(EVALUATION_PATH, "r", encoding="utf-8") as file:
            text = file.read()
    except Exception:
        return None

    def find_float(label):
        match = re.search(label + r"\s*:\s*([0-9]*\.?[0-9]+)", text, re.IGNORECASE)
        return float(match.group(1)) if match else None

    def find_int(label):
        match = re.search(r"\b" + label + r"\s*:\s*(\d+)", text)
        return int(match.group(1)) if match else None

    metrics = {}
    for metric in METRICS:
        value = find_float(metric)
        if value is not None and value <= 1.0:
            value *= 100
        metrics[metric] = value

    mode = re.search(r"Dataset mode\s*:\s*(.+)", text)
    return {
        "metrics": metrics,
        "cm": {key: find_int(key) for key in ("TN", "FP", "FN", "TP")},
        "mode": mode.group(1).strip() if mode else None,
        "total": find_int("Total records used"),
        "train": find_int("Training records"),
        "test": find_int("Testing records"),
        "raw": text,
    }


# ============================================================
# Model comparison (dashboard + reports)
# ============================================================
def _axis_floor(df):
    lowest = float(df[METRICS].min().min())
    return max(0, int((lowest - 5) // 5 * 5))


def _color_scale(df):
    domain, colors, baseline_index = [], [], 0
    for _, row in df.iterrows():
        domain.append(row["Display"])
        if row["Role"] == "Proposed":
            colors.append(COLOR_PROPOSED)
        else:
            colors.append(COLORS_BASELINE[min(baseline_index, len(COLORS_BASELINE) - 1)])
            baseline_index += 1
    return domain, colors


def _grouped_figure(df, floor, height=4.8):
    domain, colors = _color_scale(df)
    n = len(df)
    fig, ax = _new_figure(11, height)
    group_width = 0.82
    bar_w = group_width / n
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#e6ebf2", linewidth=1)
    for i, (_, row) in enumerate(df.iterrows()):
        xs = [k - group_width / 2 + bar_w * (i + 0.5) for k in range(len(METRICS))]
        values = [float(row[m]) for m in METRICS]
        ax.bar(xs, values, width=bar_w * 0.9, color=colors[i], zorder=3)
        for x, v in zip(xs, values):
            ax.text(x, v + 0.25, "%.2f" % v, ha="center", va="bottom", fontsize=7.5,
                    color="#13243b" if row["Role"] == "Proposed" else "#51627a",
                    fontweight="bold" if row["Role"] == "Proposed" else "normal")
    ax.set_xticks(range(len(METRICS)))
    ax.set_xticklabels(METRICS, fontsize=12, color="#334760")
    ax.set_ylim(floor, 101.5)
    ax.set_yticks(list(range(int(floor), 101, 5)))
    ax.tick_params(axis="y", labelsize=10)
    ax.set_ylabel("Score (%)", color="#51627a", fontsize=11)
    handles = [Patch(color=c, label=d) for d, c in zip(domain, colors)]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09),
              ncol=min(n, 5), frameon=False, fontsize=10, labelcolor="#334760")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.97, bottom=0.2)
    return fig


def _single_metric_figure(df, metric, floor):
    domain, colors = _color_scale(df)
    color_of = dict(zip(domain, colors))
    ordered = df.sort_values(metric, ascending=True)            # best model ends up at the top
    fig, ax = _new_figure(10, 0.62 * len(ordered) + 1.1)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color="#e6ebf2", linewidth=1)
    y_positions = list(range(len(ordered)))
    values = [float(v) for v in ordered[metric]]
    ax.barh(y_positions, values, height=0.66, color=[color_of[d] for d in ordered["Display"]], zorder=3)
    for y, v, (_, row) in zip(y_positions, values, ordered.iterrows()):
        ax.text(v + 0.25, y, "%.2f%%" % v, va="center", ha="left", fontsize=11, color="#13243b",
                fontweight="bold" if row["Role"] == "Proposed" else "normal")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(list(ordered["Display"]), fontsize=12, color="#334760")
    ax.set_xlim(floor, 101.5)
    ax.set_xticks(list(range(int(floor), 101, 5)))
    ax.tick_params(axis="x", labelsize=10)
    ax.set_xlabel("%s (%%)" % metric, color="#51627a", fontsize=11)
    fig.subplots_adjust(left=0.24, right=0.97, top=0.97, bottom=0.17)
    return fig


def _confusion_figure(tn, fp, fn, tp):
    fig = Figure(figsize=(5.4, 4.5))
    fig.patch.set_alpha(0)
    ax = fig.subplots()
    ax.set_facecolor("none")
    cmap = LinearSegmentedColormap.from_list("cm", ["#eaf1fc", COLOR_PROPOSED])
    cells = [[(tn, "True Negative"), (fp, "False Positive")],
             [(fn, "False Negative"), (tp, "True Positive")]]
    biggest = float(max(tn, fp, fn, tp)) or 1.0
    for r in range(2):
        for c in range(2):
            value, label = cells[r][c]
            share = value / biggest
            ax.add_patch(Rectangle((c, 1 - r), 0.96, 0.96, color=cmap(share), zorder=2))
            text_color = "white" if share > 0.5 else "#13243b"
            ax.text(c + 0.48, 1 - r + 0.56, "{:,}".format(value), ha="center", va="center",
                    fontsize=22, fontweight="bold", color=text_color)
            ax.text(c + 0.48, 1 - r + 0.26, label, ha="center", va="center", fontsize=11, color=text_color)
    ax.set_xlim(0, 1.96)
    ax.set_ylim(0, 1.96)
    ax.set_aspect("equal")
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks([0.48, 1.48])
    ax.set_xticklabels(["Legitimate", "Phishing"], fontsize=12, color="#334760")
    ax.set_yticks([1.48, 0.48])
    ax.set_yticklabels(["Legitimate", "Phishing"], fontsize=12, color="#334760", rotation=90, va="center")
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Predicted class", color="#51627a", fontsize=11, labelpad=8)
    ax.set_ylabel("Actual class", color="#51627a", fontsize=11, labelpad=8)
    ax.tick_params(length=0)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.86, bottom=0.03)
    return fig


def _importance_figure(top):
    ordered = top.sort_values("Importance (%)", ascending=True)       # largest bar at the top
    fig, ax = _new_figure(9, 0.36 * len(ordered) + 1.3)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color="#e6ebf2", linewidth=1)
    y_positions = list(range(len(ordered)))
    values = [float(v) for v in ordered["Importance (%)"]]
    ax.barh(y_positions, values, height=0.7, color=[GROUP_COLORS[g] for g in ordered["Group"]], zorder=3)
    for y, v in zip(y_positions, values):
        ax.text(v + max(values) * 0.012, y, "%.2f" % v, va="center", ha="left", fontsize=9.5, color="#13243b")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(list(ordered["feature"]), fontsize=10.5, color="#334760")
    ax.set_xlim(0, max(values) * 1.12)
    ax.tick_params(axis="x", labelsize=9.5)
    ax.set_xlabel("Importance (%)", color="#51627a", fontsize=11)
    present = [g for g in GROUP_ORDER if g in set(ordered["Group"])]
    ax.legend(handles=[Patch(color=GROUP_COLORS[g], label=g) for g in present], loc="lower right",
              frameon=False, fontsize=10, labelcolor="#334760")
    fig.subplots_adjust(left=0.30, right=0.97, top=0.98, bottom=0.12)
    return fig


def _group_donut_figure(totals, n_features):
    values = [float(totals.get(g, 0.0)) for g in GROUP_ORDER]
    fig = Figure(figsize=(4.4, 3.9))
    fig.patch.set_alpha(0)
    ax = fig.subplots()
    ax.pie(values, colors=[GROUP_COLORS[g] for g in GROUP_ORDER], startangle=90, counterclock=False,
           wedgeprops={"width": 0.38, "edgecolor": "white", "linewidth": 2})
    ax.text(0, 0.07, str(int(n_features)), ha="center", va="center", fontsize=22,
            fontweight="bold", color="#13243b")
    ax.text(0, -0.17, "features", ha="center", va="center", fontsize=10, color="#7a889c")
    ax.legend(handles=[Patch(color=GROUP_COLORS[g], label=g) for g in GROUP_ORDER],
              loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=1, frameon=False,
              fontsize=10, labelcolor="#334760")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.2)
    return fig


def _comparison_insight(df):
    proposed = df[df["Role"] == "Proposed"]
    if proposed.empty:
        return None
    p = proposed.iloc[0]
    wins = sum(1 for m in METRICS if p[m] >= float(df[m].max()) - 1e-9)
    parts = ["The proposed Random Forest has the highest score in %d of 4 metrics." % wins]
    baselines = df[df["Role"] == "Baseline"]
    if not baselines.empty:
        best = baselines.sort_values("Accuracy", ascending=False).iloc[0]
        parts.append(
            "Closest baseline: %s (%.2f%% accuracy, proposed %+.2f points)."
            % (best["Display"], best["Accuracy"], p["Accuracy"] - best["Accuracy"])
        )
    return " ".join(parts)


def render_model_comparison(compact=False, key_prefix="cmp"):
    """Bar-chart comparison of the proposed model with the baselines (and a leaderboard table)."""
    df = load_baseline_results()

    with st.container(border=True):
        _card_header(
            "Model Comparison",
            "Proposed Random Forest vs baseline models on the same test set",
        )

        if df is None:
            st.info(
                "Baseline results were not found. Run `python baseline_models.py` "
                "to create model/baseline_comparison.csv."
            )
            return

        view = st.radio(
            "Metric to display",
            ["All metrics"] + METRICS,
            horizontal=True,
            key=key_prefix + "_metric",
            label_visibility="collapsed",
        )

        floor = _axis_floor(df)
        if _need_mpl():
            try:
                if view == "All metrics":
                    _show(_grouped_figure(df, floor, height=4.2 if compact else 4.8))
                else:
                    _show(_single_metric_figure(df, view, floor))
            except Exception as error:
                st.warning("The comparison chart could not be built: %s" % error)

        if floor > 0:
            _note("The score axis starts at %d%% so that differences between models are visible." % floor)

        insight = _comparison_insight(df)
        if insight:
            _insight(insight)

        if not compact:
            table = pd.DataFrame({"Model": df["Display"], "Type": df["Role"]})
            for metric in METRICS:
                table[metric] = df[metric].round(2)
            table = table.sort_values("F1-score", ascending=False).reset_index(drop=True)
            config = {
                metric: st.column_config.ProgressColumn(
                    metric + " (%)", format="%.2f", min_value=float(floor), max_value=100.0
                )
                for metric in METRICS
            }
            st.dataframe(table, column_config=config, use_container_width=True, hide_index=True)

            notes = ["All models were trained on the same training set and evaluated on the same test set. "
                     "All models use balanced class weighting without hyperparameter tuning."]
            if any(str(name).startswith("Gradient Boosting") for name in df["Model"]):
                notes.append("Gradient Boosting (scikit-learn) was used because the XGBoost package was not "
                             "installed when the baselines were run.")
            _note(" ".join(notes))


# ============================================================
# Reports & Features page
# ============================================================
def _tab_performance(model):
    parsed = parse_evaluation_results()
    if parsed is None:
        st.warning("model/evaluation_results.txt was not found. Run train_model.py to create it.")
        return

    metrics = parsed["metrics"]
    cards = [
        ("Accuracy", "kpi-purple", "Overall correct predictions"),
        ("Precision", "kpi-blue", "Flagged emails that are phishing"),
        ("Recall", "kpi-green", "Phishing emails detected"),
        ("F1-score", "kpi-orange", "Balance of precision and recall"),
    ]
    columns = st.columns(4)
    for column, (name, css, note) in zip(columns, cards):
        with column:
            value = metrics.get(name)
            _kpi(name, "%.2f%%" % value if value is not None else "N/A", css, note)

    st.write("")
    left, right = st.columns([1.15, 1])

    cm = parsed["cm"]
    with left:
        with st.container(border=True):
            _card_header("Confusion Matrix", "Predictions on the unseen test set")
            if all(cm.get(k) is not None for k in ("TN", "FP", "FN", "TP")):
                tn, fp, fn, tp = (int(cm[k]) for k in ("TN", "FP", "FN", "TP"))
                if _need_mpl():
                    _show(_confusion_figure(tn, fp, fn, tp))
                legit_total, phish_total = tn + fp, fn + tp
                if legit_total and phish_total:
                    _insight(
                        "False positives: %s (%.1f%% of legitimate emails). "
                        "False negatives: %s (%.1f%% of phishing emails)."
                        % ("{:,}".format(fp), 100.0 * fp / legit_total,
                           "{:,}".format(fn), 100.0 * fn / phish_total)
                    )
            else:
                st.info("Confusion matrix values were not found in the evaluation file.")

    with right:
        with st.container(border=True):
            _card_header("Experiment Setup", "Data split and model configuration")
            rows = []
            if parsed["mode"]:
                rows.append(("Dataset used", parsed["mode"]))
            if parsed["total"]:
                rows.append(("Total records", "{:,}".format(parsed["total"])))
            if parsed["train"] and parsed["test"]:
                total = parsed["train"] + parsed["test"]
                rows.append(("Training records", "{:,} ({:.0f}%)".format(parsed["train"], 100.0 * parsed["train"] / total)))
                rows.append(("Testing records", "{:,} ({:.0f}%)".format(parsed["test"], 100.0 * parsed["test"] / total)))
            rows.append(("Algorithm", "Random Forest"))
            if model is not None:
                if getattr(model, "n_estimators", None):
                    rows.append(("Number of trees", model.n_estimators))
                if getattr(model, "class_weight", None):
                    rows.append(("Class weight", model.class_weight))
                if getattr(model, "n_features_in_", None):
                    rows.append(("Number of features", model.n_features_in_))
            _info_table(rows)

        with st.expander("View raw evaluation file"):
            st.code(parsed["raw"], language="text")


def _tab_importance():
    imp = load_importance_df()
    if imp is None:
        st.warning("model/feature_importance.csv was not found. Run train_model.py to create it.")
        return

    left, right = st.columns([1.6, 1])

    with left:
        with st.container(border=True):
            _card_header("Feature Importance", "Contribution of each feature to the Random Forest decision")
            if len(imp) > 5:
                top_n = st.slider("Number of features to show", min_value=5, max_value=len(imp),
                                  value=min(10, len(imp)), key="imp_top_n")
            else:
                top_n = len(imp)
            top = imp.head(top_n)
            if _need_mpl():
                _show(_importance_figure(top))

    with right:
        with st.container(border=True):
            _card_header("Importance by Feature Group", "Share of total importance")
            totals = imp.groupby("Group")["Importance (%)"].sum()
            if _need_mpl():
                _show(_group_donut_figure(totals, len(imp)))
            _info_table([(g, "%.1f%%" % totals.get(g, 0.0)) for g in GROUP_ORDER])

    with st.container(border=True):
        _card_header("Importance Ranking", "All features, ordered by importance")
        table = imp[["Rank", "feature", "Group", "Importance (%)"]].copy()
        table.columns = ["Rank", "Feature", "Group", "Importance (%)"]
        table["Importance (%)"] = table["Importance (%)"].round(2)
        config = {"Importance (%)": st.column_config.ProgressColumn(
            "Importance (%)", format="%.2f", min_value=0.0,
            max_value=float(max(table["Importance (%)"].max(), 1.0)))}
        st.dataframe(table, column_config=config, use_container_width=True, hide_index=True)


def _tab_dictionary():
    counts = {g: sum(1 for f in FEATURE_COLUMNS if feature_group(f) == g) for g in GROUP_ORDER}
    columns = st.columns(len(GROUP_ORDER) + 1)
    css = ["kpi-blue", "kpi-green", "kpi-orange"]
    notes = ["From the links in the email", "From the subject and body", "Mainly for emails without links"]
    for column, group, style, note in zip(columns, GROUP_ORDER, css, notes):
        with column:
            _kpi(group, counts[group], style, note)
    with columns[-1]:
        _kpi("Total features", len(FEATURE_COLUMNS), "kpi-purple", "Used by the model")

    st.write("")
    with st.container(border=True):
        _card_header("Feature Dictionary", "What each feature measures")
        chosen = st.multiselect("Feature group", GROUP_ORDER, default=GROUP_ORDER, key="dict_groups")
        imp = load_importance_df()
        rank_map = dict(zip(imp["feature"], imp["Rank"])) if imp is not None else {}
        pct_map = dict(zip(imp["feature"], imp["Importance (%)"])) if imp is not None else {}

        rows = []
        for feature in FEATURE_COLUMNS:
            group = feature_group(feature)
            if group not in chosen:
                continue
            row = {"Feature": feature, "Group": group,
                   "Description": FEATURE_DESCRIPTIONS.get(feature, "")}
            if rank_map:
                row["Importance rank"] = int(rank_map.get(feature, 0)) or None
                row["Importance (%)"] = round(float(pct_map.get(feature, 0.0)), 2)
            rows.append(row)

        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("Select at least one feature group.")


def render_reports_page(model=None):
    """The full 'Reports & Features' page."""
    st.markdown('<div class="page-title">Reports & Model Features</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Model performance, comparison with baseline models and feature analysis</div>',
        unsafe_allow_html=True,
    )

    tabs = st.tabs(["📈 Model Performance", "⚖️ Model Comparison", "⭐ Feature Importance", "📖 Feature Dictionary"])
    with tabs[0]:
        _tab_performance(model)
    with tabs[1]:
        render_model_comparison(compact=False, key_prefix="rep_cmp")
    with tabs[2]:
        _tab_importance()
    with tabs[3]:
        _tab_dictionary()
