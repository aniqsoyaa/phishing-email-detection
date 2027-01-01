import html
import os
import re
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from feature_extraction import extract_features_python, FEATURE_COLUMNS
from dashboard_extras import inject_extra_css, render_model_comparison, render_reports_page
from risk_levels import (
    load_risk_bands,
    get_risk_level,
    get_warning_signs,
    get_recommended_action,
    describe_bands,
)
from email_parser import parse_eml_bytes

RISK_BANDS = load_risk_bands()   # Low / Medium / High cut-offs from model/risk_bands.json


# ============================================================
# FILE PATHS
# ============================================================
MODEL_PATH = "model/random_forest_model.pkl"
FEATURE_NAMES_PATH = "model/feature_names.pkl"
EVALUATION_PATH = "model/evaluation_results.txt"
FEATURE_IMPORTANCE_PATH = "model/feature_importance.csv"


# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="AI Phishing Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# LOAD MODEL
# ============================================================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_feature_names():
    return joblib.load(FEATURE_NAMES_PATH)


MODEL_ERROR = ""
try:
    model = load_model()
    feature_names = load_feature_names()
    MODEL_LOADED = True
except Exception as e:
    model = None
    feature_names = []
    MODEL_LOADED = False
    MODEL_ERROR = str(e)


# ============================================================
# SESSION STATE
# ============================================================
if "subject_input" not in st.session_state:
    st.session_state.subject_input = ""

if "body_input" not in st.session_state:
    st.session_state.body_input = ""

if "analysis_history" not in st.session_state:
    st.session_state.analysis_history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "scroll_to_result" not in st.session_state:
    st.session_state.scroll_to_result = False

if "scroll_nonce" not in st.session_state:
    st.session_state.scroll_nonce = 0


# ============================================================
# CUSTOM CSS — LIGHT FROSTED GLASS (APPLE / macOS STYLE)
# ============================================================
st.markdown(
    """
    <style>
    /* ========================================================
       BASE CANVAS & AMBIENT MESH GRADIENT
       ======================================================== */
    #MainMenu, footer,
    [data-testid="stAppDeployButton"],
    .stDeployButton { display: none !important; visibility: hidden !important; }
    header[data-testid="stHeader"] {
        background: transparent !important;
        z-index: 99990 !important;
        pointer-events: none !important;
    }
    header[data-testid="stHeader"] button {
        pointer-events: auto !important;
    }
    [data-testid="stToolbar"] { right: 1rem !important; }

    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text",
                     "Segoe UI", system-ui, Roboto, sans-serif !important;
        -webkit-font-smoothing: antialiased;
        -moz-osx-font-smoothing: grayscale;
        color: #0f172a;
    }

    .stApp {
        background-color: #eaf1fb !important;
        background-image:
            radial-gradient(at 8% 12%, rgba(125, 195, 255, 0.48) 0px, transparent 48%),
            radial-gradient(at 88% 10%, rgba(196, 181, 253, 0.42) 0px, transparent 46%),
            radial-gradient(at 82% 84%, rgba(134, 239, 222, 0.34) 0px, transparent 50%),
            radial-gradient(at 14% 88%, rgba(251, 207, 232, 0.28) 0px, transparent 46%),
            linear-gradient(145deg, #f3f7fe 0%, #e7f0fb 50%, #eef2fb 100%) !important;
        background-attachment: fixed !important;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1450px;
    }

    /* ========================================================
       SIDEBAR TOGGLE BUTTON (FROSTED GLASS)
       ======================================================== */
    [data-testid="stSidebarCollapseButton"],
    [data-testid="stSidebarCollapsedControl"],
    button[aria-label="Expand sidebar"],
    button[aria-label="Collapse sidebar"] {
        display: flex !important;
        visibility: visible !important;
        opacity: 1 !important;
        position: fixed !important;
        top: 0.65rem !important;
        left: 0.65rem !important;
        z-index: 999999 !important;
        background: rgba(255, 255, 255, 0.72) !important;
        backdrop-filter: blur(16px) saturate(180%) !important;
        -webkit-backdrop-filter: blur(16px) saturate(180%) !important;
        border: 1px solid rgba(255, 255, 255, 0.92) !important;
        border-radius: 10px !important;
        padding: 4px !important;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08) !important;
        transition: all 0.2s ease !important;
    }

    [data-testid="stSidebarCollapseButton"]:hover,
    [data-testid="stSidebarCollapsedControl"]:hover {
        background: rgba(255, 255, 255, 0.92) !important;
        transform: scale(1.03);
    }

    [data-testid="stSidebarCollapseButton"] svg,
    [data-testid="stSidebarCollapsedControl"] svg {
        fill: #1e293b !important;
        color: #1e293b !important;
    }

    /* ========================================================
       macOS LIGHT FROSTED GLASS SIDEBAR
       ======================================================== */
    [data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.56) !important;
        backdrop-filter: blur(28px) saturate(195%) !important;
        -webkit-backdrop-filter: blur(28px) saturate(195%) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.85) !important;
        box-shadow: 4px 0 32px rgba(15, 23, 42, 0.05) !important;
    }
    [data-testid="stSidebar"] > div {
        background: transparent !important;
    }
    [data-testid="stSidebar"] * {
        color: #1e293b;
    }

    .sidebar-brand {
        padding: 10px 4px 18px 4px;
        border-bottom: 1px solid rgba(15, 23, 42, 0.08);
        margin-bottom: 16px;
    }
    .sidebar-logo {
        display: inline-flex;
        width: 42px;
        height: 42px;
        align-items: center;
        justify-content: center;
        background: linear-gradient(145deg, #2b92ff 0%, #0066dc 100%);
        border: 1px solid rgba(255, 255, 255, 0.65);
        border-radius: 13px;
        font-size: 20px;
        margin-right: 10px;
        vertical-align: middle;
        box-shadow: 0 6px 16px rgba(0, 113, 227, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.45);
    }
    .sidebar-title {
        display: inline-block;
        vertical-align: middle;
        font-size: 16px;
        font-weight: 700;
        color: #0f172a !important;
        letter-spacing: -0.02em;
    }
    .sidebar-subtitle {
        font-size: 11px;
        color: #64748b !important;
        margin-left: 54px;
        margin-top: -4px;
        font-weight: 500;
    }
    .sidebar-section {
        font-size: 10px;
        font-weight: 700;
        color: #64748b !important;
        letter-spacing: 0.9px;
        margin: 20px 0 8px 6px;
        text-transform: uppercase;
    }

    /* Sidebar Radio Items as macOS Pills */
    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 4px !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        background: transparent !important;
        border-radius: 11px !important;
        padding: 8px 12px !important;
        margin: 0 !important;
        border: 1px solid transparent !important;
        transition: all 0.18s ease !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(255, 255, 255, 0.62) !important;
        border-color: rgba(255, 255, 255, 0.85) !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: rgba(0, 113, 227, 0.13) !important;
        border: 1px solid rgba(0, 113, 227, 0.24) !important;
        box-shadow: 0 2px 10px rgba(0, 113, 227, 0.09) !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
        color: #0060c7 !important;
        font-weight: 650 !important;
    }

    .sidebar-info {
        background: rgba(255, 255, 255, 0.54);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.86);
        border-radius: 15px;
        padding: 14px 15px;
        margin-top: 12px;
        margin-bottom: 14px;
        font-size: 12px;
        line-height: 1.65;
        color: #334155 !important;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04), inset 0 1px 0 rgba(255, 255, 255, 0.9);
    }
    .sidebar-info b {
        color: #0f172a !important;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 0.45px;
    }

    /* ========================================================
       FROSTED GLASS HERO HEADER
       ======================================================== */
    .top-header {
        background: linear-gradient(
            135deg,
            rgba(255, 255, 255, 0.74) 0%,
            rgba(236, 246, 255, 0.64) 55%,
            rgba(232, 240, 254, 0.62) 100%
        );
        backdrop-filter: blur(24px) saturate(190%);
        -webkit-backdrop-filter: blur(24px) saturate(190%);
        border-radius: 22px;
        padding: 26px 30px;
        margin-bottom: 24px;
        border: 1px solid rgba(255, 255, 255, 0.92);
        box-shadow:
            0 12px 36px rgba(30, 58, 138, 0.08),
            inset 0 1px 1px rgba(255, 255, 255, 0.96);
    }
    .top-header h1 {
        color: #0f172a;
        font-size: 28px;
        margin: 0;
        font-weight: 760;
        letter-spacing: -0.03em;
    }
    .top-header p {
        color: #475569;
        margin: 7px 0 0 0;
        font-size: 13.5px;
        font-weight: 450;
    }
    .header-status {
        float: right;
        margin-top: 2px;
        background: rgba(52, 199, 89, 0.14);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        color: #0f763d;
        border: 1px solid rgba(52, 199, 89, 0.34);
        border-radius: 999px;
        padding: 7px 14px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.4px;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.7);
    }

    /* ========================================================
       PAGE TITLES & NATIVE STREAMLIT GLASS CONTAINERS
       ======================================================== */
    .page-title {
        font-size: 24px;
        font-weight: 750;
        color: #0f172a;
        letter-spacing: -0.025em;
        margin: 4px 0 3px 0;
    }
    .page-subtitle {
        font-size: 13.5px;
        color: #52637a;
        margin-bottom: 20px;
    }

    /* Every st.container(border=True) becomes a frosted glass pane */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.58) !important;
        backdrop-filter: blur(22px) saturate(185%) !important;
        -webkit-backdrop-filter: blur(22px) saturate(185%) !important;
        border: 1px solid rgba(255, 255, 255, 0.86) !important;
        border-radius: 20px !important;
        box-sizing: border-box !important;
        overflow: hidden !important;
        box-shadow:
            0 10px 32px rgba(15, 23, 42, 0.055),
            inset 0 1px 0 rgba(255, 255, 255, 0.94) !important;
        transition: box-shadow 0.22s ease, background-color 0.22s ease;
    }

    /* Equal-height card rows across columns */
    [data-testid="stHorizontalBlock"] {
        align-items: stretch !important;
    }
    [data-testid="stColumn"] > div,
    [data-testid="stColumn"] [data-testid="stVerticalBlock"],
    [data-testid="stColumn"] [data-testid="stElementContainer"],
    [data-testid="stColumn"] [data-testid="stMarkdown"] {
        height: 100%;
    }

    /* ========================================================
       KPI CARDS (FROSTED GLASS)
       ======================================================== */
    .kpi-card {
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-sizing: border-box;
        height: 100%;
        background: rgba(255, 255, 255, 0.62);
        backdrop-filter: blur(20px) saturate(185%);
        -webkit-backdrop-filter: blur(20px) saturate(185%);
        border: 1px solid rgba(255, 255, 255, 0.88);
        border-radius: 18px;
        padding: 15px 14px;
        min-height: 118px;
        box-shadow:
            0 8px 26px rgba(15, 23, 42, 0.055),
            inset 0 1px 0 rgba(255, 255, 255, 0.95);
        transition: transform 0.2s ease, box-shadow 0.2s ease, background 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        background: rgba(255, 255, 255, 0.76);
        box-shadow:
            0 14px 32px rgba(15, 23, 42, 0.085),
            inset 0 1px 0 rgba(255, 255, 255, 0.98);
    }
    .kpi-label {
        color: #5b6b82;
        font-size: 10px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.45px;
        line-height: 1.3;
        word-break: keep-all;
        overflow-wrap: normal;
    }
    .kpi-value {
        color: #0f172a;
        font-size: clamp(20px, 1.75vw, 27px);
        font-weight: 760;
        letter-spacing: -0.025em;
        margin-top: 6px;
        white-space: nowrap;
    }
    .kpi-note {
        color: #64748b;
        font-size: 10.5px;
        line-height: 1.3;
        margin-top: 6px;
    }
    .kpi-blue { border-top: 3.5px solid #007aff; }
    .kpi-red { border-top: 3.5px solid #ff3b30; }
    .kpi-orange { border-top: 3.5px solid #ff9500; }
    .kpi-green { border-top: 3.5px solid #34c759; }
    .kpi-purple { border-top: 3.5px solid #af52de; }

    /* CARD HEADINGS */
    .card-title {
        color: #0f172a;
        font-size: 16px;
        font-weight: 720;
        letter-spacing: -0.015em;
        margin-bottom: 3px;
    }
    .card-subtitle {
        color: #64748b;
        font-size: 12px;
        margin-bottom: 14px;
    }

    /* ========================================================
       RESULT BANNERS (TINTED GLASS)
       ======================================================== */
    .result-phishing {
        background: linear-gradient(135deg, rgba(255, 59, 48, 0.13), rgba(255, 110, 110, 0.08));
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 59, 48, 0.28);
        border-left: 5px solid #ff3b30;
        border-radius: 16px;
        padding: 18px 22px;
        color: #991b1b;
        margin: 10px 0 18px 0;
        box-shadow: 0 6px 20px rgba(255, 59, 48, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.6);
    }
    .result-legitimate {
        background: linear-gradient(135deg, rgba(52, 199, 89, 0.14), rgba(16, 185, 129, 0.08));
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(52, 199, 89, 0.30);
        border-left: 5px solid #22c55e;
        border-radius: 16px;
        padding: 18px 22px;
        color: #065f46;
        margin: 10px 0 18px 0;
        box-shadow: 0 6px 20px rgba(34, 197, 94, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.65);
    }
    .result-title { font-size: 19px; font-weight: 750; letter-spacing: -0.015em; }
    .result-description { font-size: 12.5px; margin-top: 5px; opacity: 0.88; }

    /* ========================================================
       PROBABILITY, RISK & FEATURE CARDS (FROSTED GLASS)
       ======================================================== */
    .prob-card {
        background: rgba(255, 255, 255, 0.56);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.88);
        border-radius: 16px;
        padding: 16px 18px;
        margin-bottom: 10px;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04), inset 0 1px 0 rgba(255, 255, 255, 0.9);
    }
    .prob-title {
        font-size: 11px;
        font-weight: 700;
        color: #5b6b82;
        text-transform: uppercase;
        letter-spacing: 0.45px;
    }
    .prob-value {
        font-size: 26px;
        font-weight: 760;
        color: #0f172a;
        letter-spacing: -0.02em;
        margin-top: 5px;
    }
    .risk-box {
        border-radius: 12px;
        padding: 11px 14px;
        margin-top: 6px;
        text-align: center;
        font-weight: 750;
        font-size: 14px;
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
    }
    .risk-high {
        color: #b91c1c;
        background: rgba(255, 59, 48, 0.14);
        border: 1px solid rgba(255, 59, 48, 0.30);
    }
    .risk-medium {
        color: #b45309;
        background: rgba(255, 149, 0, 0.15);
        border: 1px solid rgba(255, 149, 0, 0.34);
    }
    .risk-low {
        color: #047857;
        background: rgba(52, 199, 89, 0.15);
        border: 1px solid rgba(52, 199, 89, 0.32);
    }

    .feature-card {
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-sizing: border-box;
        height: 100%;
        background: rgba(255, 255, 255, 0.58);
        backdrop-filter: blur(16px) saturate(180%);
        -webkit-backdrop-filter: blur(16px) saturate(180%);
        border: 1px solid rgba(255, 255, 255, 0.88);
        border-radius: 15px;
        padding: 14px 15px;
        min-height: 98px;
        margin-bottom: 10px;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04), inset 0 1px 0 rgba(255, 255, 255, 0.92);
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }
    .feature-card:hover {
        transform: translateY(-2px);
        background: rgba(255, 255, 255, 0.75);
        box-shadow: 0 8px 22px rgba(15, 23, 42, 0.07);
    }
    .feature-label {
        font-size: 10px;
        color: #64748b;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.3px;
        line-height: 1.3;
    }
    .feature-value {
        color: #0f172a;
        font-size: clamp(19px, 1.55vw, 24px);
        font-weight: 760;
        letter-spacing: -0.02em;
        margin-top: 7px;
        white-space: nowrap;
    }

    /* ========================================================
       PILL CHIPS (FROSTED GLASS)
       ======================================================== */
    .indicator-chip {
        display: inline-block;
        padding: 8px 14px;
        margin: 4px 6px 4px 0;
        border-radius: 999px;
        background: rgba(255, 59, 48, 0.11);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        color: #991b1b;
        border: 1px solid rgba(255, 59, 48, 0.25);
        font-size: 11.5px;
        font-weight: 650;
    }
    .safe-chip {
        display: inline-block;
        padding: 8px 14px;
        border-radius: 999px;
        background: rgba(52, 199, 89, 0.13);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        color: #065f46;
        border: 1px solid rgba(52, 199, 89, 0.28);
        font-size: 11.5px;
        font-weight: 650;
    }

    /* ========================================================
       INPUTS, BUTTONS, EXPANDERS, ALERTS & DATAFRAMES
       ======================================================== */
    div[data-baseweb="input"],
    div[data-baseweb="input"] > div,
    div[data-baseweb="textarea"],
    div[data-baseweb="textarea"] > div,
    [data-testid="stTextInput"] div,
    [data-testid="stTextArea"] div {
        border-radius: 12px !important;
        border-color: rgba(148, 163, 184, 0.35) !important;
        background: rgba(255, 255, 255, 0.68) !important;
        background-color: rgba(255, 255, 255, 0.68) !important;
        backdrop-filter: blur(10px) !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
    }
    div[data-baseweb="input"]:focus-within,
    div[data-baseweb="textarea"]:focus-within {
        border-color: #0071e3 !important;
        box-shadow: 0 0 0 3px rgba(0, 113, 227, 0.16) !important;
    }
    div[data-baseweb="input"] input,
    div[data-baseweb="textarea"] textarea,
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea {
        color: #0f172a !important;
        background-color: transparent !important;
    }
    [data-testid="stTextInput"] label,
    [data-testid="stTextArea"] label,
    [data-testid="stWidgetLabel"] p {
        color: #1e293b !important;
        font-weight: 600 !important;
    }

    /* Secondary Frosted Glass Buttons */
    .stButton > button,
    .stDownloadButton > button {
        border-radius: 12px !important;
        font-weight: 620 !important;
        font-size: 13px !important;
        padding: 0.5rem 0.8rem !important;
        white-space: normal !important;
        line-height: 1.25 !important;
        background: rgba(255, 255, 255, 0.68) !important;
        backdrop-filter: blur(14px) !important;
        -webkit-backdrop-filter: blur(14px) !important;
        border: 1px solid rgba(255, 255, 255, 0.90) !important;
        color: #0f172a !important;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05), inset 0 1px 0 rgba(255, 255, 255, 0.92) !important;
        transition: all 0.18s ease !important;
    }
    .stButton > button p,
    .stDownloadButton > button p {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
    }
    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background: rgba(255, 255, 255, 0.90) !important;
        border-color: rgba(0, 113, 227, 0.35) !important;
        color: #0060c7 !important;
        transform: translateY(-1px);
        box-shadow: 0 8px 20px rgba(0, 113, 227, 0.10) !important;
    }

    /* Primary Apple-Blue Glass Button */
    .stButton > button[kind="primary"] {
        background: linear-gradient(180deg, #1a8cff 0%, #0066dc 100%) !important;
        border: 1px solid rgba(255, 255, 255, 0.35) !important;
        color: #ffffff !important;
        box-shadow:
            0 6px 18px rgba(0, 113, 227, 0.28),
            inset 0 1px 0 rgba(255, 255, 255, 0.35) !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(180deg, #2e96ff 0%, #0071e3 100%) !important;
        color: #ffffff !important;
        transform: translateY(-1px);
        box-shadow: 0 10px 24px rgba(0, 113, 227, 0.36) !important;
    }

    /* Glass Expanders & Alerts */
    [data-testid="stExpander"] {
        background: rgba(255, 255, 255, 0.50) !important;
        backdrop-filter: blur(16px) !important;
        -webkit-backdrop-filter: blur(16px) !important;
        border: 1px solid rgba(255, 255, 255, 0.85) !important;
        border-radius: 15px !important;
        overflow: hidden;
    }
    [data-testid="stAlert"] {
        background: rgba(255, 255, 255, 0.62) !important;
        backdrop-filter: blur(16px) !important;
        -webkit-backdrop-filter: blur(16px) !important;
        border: 1px solid rgba(255, 255, 255, 0.85) !important;
        border-radius: 14px !important;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04) !important;
    }

    /* Dataframes */
    [data-testid="stDataFrame"] {
        border-radius: 14px !important;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.85) !important;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04) !important;
    }

    .footer {
        text-align: center;
        color: #64748b;
        font-size: 11px;
        padding: 22px 0 4px 0;
        border-top: 1px solid rgba(15, 23, 42, 0.08);
        margin-top: 28px;
    }

    /* ========================================================
       CUSTOM UPLOAD FILE CARD & OR DIVIDER (FROSTED GLASS)
       ======================================================== */
    .upload-card-title {
        font-size: 16px;
        font-weight: 720;
        color: #0f172a;
        letter-spacing: -0.015em;
        margin-bottom: 3px;
    }

    [data-testid="stFileUploader"] {
        width: 100%;
    }

    [data-testid="stFileUploaderDropzone"] {
        background: rgba(240, 248, 255, 0.52) !important;
        backdrop-filter: blur(14px) !important;
        -webkit-backdrop-filter: blur(14px) !important;
        border: 2px dashed rgba(0, 113, 227, 0.45) !important;
        border-radius: 16px !important;
        min-height: 190px !important;
        padding: 2rem 1.5rem !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 0.35rem !important;
        transition: all 0.22s ease !important;
    }

    [data-testid="stFileUploaderDropzone"]:hover {
        background: rgba(224, 242, 254, 0.64) !important;
        border-color: #0071e3 !important;
        box-shadow: 0 8px 24px rgba(0, 113, 227, 0.10) !important;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] {
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
        gap: 0.6rem !important;
        margin: 0 !important;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] svg {
        width: 44px !important;
        height: 44px !important;
        color: #0071e3 !important;
        fill: #0071e3 !important;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] > div {
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] > div > span:first-child {
        color: #475569 !important;
        font-size: 14px !important;
        font-weight: 500 !important;
    }

    /* Hide Streamlit's default inline limit text (replaced by footer row below) */
    [data-testid="stFileUploaderDropzoneInstructions"] small,
    [data-testid="stFileUploaderDropzoneInstructions"] > div > span:last-child {
        display: none !important;
    }

    /* Style native Browse/Upload button inside dropzone as an underlined blue link */
    [data-testid="stFileUploaderDropzone"] button {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        color: #0071e3 !important;
        text-decoration: underline !important;
        font-size: 14px !important;
        font-weight: 600 !important;
        padding: 0 4px !important;
        min-height: auto !important;
        margin-top: -2px !important;
        cursor: pointer !important;
    }

    [data-testid="stFileUploaderDropzone"] button:hover {
        color: #005bb5 !important;
        background: transparent !important;
        transform: none !important;
    }

    [data-testid="stFileUploaderDropzone"]::after {
        content: "Drag & drop your .eml or .txt email file here, or click Upload to browse";
        color: #475569;
        font-size: 13px;
        font-weight: 500;
        margin-top: 6px;
        text-align: center;
    }

    .upload-meta-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 12px;
        color: #64748b;
        margin-top: 8px;
        margin-bottom: 14px;
    }

    .or-divider {
        display: flex;
        align-items: center;
        text-align: center;
        margin: 16px 0;
        font-size: 11.5px;
        font-weight: 700;
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    .or-divider::before,
    .or-divider::after {
        content: "";
        flex: 1;
        border-bottom: 1px solid rgba(15, 23, 42, 0.12);
    }

    .or-divider span {
        padding: 5px 15px;
        margin: 0 12px;
        background: rgba(255, 255, 255, 0.68);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.90);
        border-radius: 999px;
        color: #475569;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True
)

inject_extra_css()


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def card_heading(title, subtitle=""):
    sub_html = f'<div class="card-subtitle">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="card-title">{html.escape(title)}</div>{sub_html}',
        unsafe_allow_html=True
    )


def metric_card(label, value, css_class="kpi-blue", note=""):
    st.markdown(
        f"""
        <div class="kpi-card {html.escape(css_class)}">
            <div class="kpi-label">{html.escape(str(label))}</div>
            <div class="kpi-value">{html.escape(str(value))}</div>
            <div class="kpi-note">{html.escape(str(note))}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def feature_card(label, value):
    st.markdown(
        f"""
        <div class="feature-card">
            <div class="feature-label">{html.escape(str(label))}</div>
            <div class="feature-value">{html.escape(str(value))}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def read_evaluation_accuracy():
    if not os.path.exists(EVALUATION_PATH):
        return "N/A"
    try:
        with open(EVALUATION_PATH, "r", encoding="utf-8") as file:
            text = file.read()
        for line in text.splitlines():
            if "accuracy" in line.lower():
                matches = re.findall(r"\d+(?:\.\d+)?%?", line)
                if matches:
                    value = matches[-1]
                    if value.endswith("%"):
                        return value
                    number = float(value)
                    if number <= 1:
                        number *= 100
                    return f"{number:.1f}%"
    except Exception:
        pass
    return "N/A"


def load_feature_importance():
    if not os.path.exists(FEATURE_IMPORTANCE_PATH):
        return None
    try:
        df = pd.read_csv(FEATURE_IMPORTANCE_PATH)
        if "feature" not in df.columns:
            return None
        value_column = next(
            (c for c in ("importance", "feature_importance", "importance_score") if c in df.columns),
            None
        )
        if value_column is None:
            numeric_columns = df.select_dtypes(include="number").columns
            if len(numeric_columns) == 0:
                return None
            value_column = numeric_columns[0]
        result = df[["feature", value_column]].copy()
        result.columns = ["feature", "importance"]
        return result.sort_values("importance", ascending=False)
    except Exception:
        return None


def save_history(subject, prediction, legitimate_probability, phishing_probability, risk_level):
    history_item = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "subject": subject[:60] if subject else "(No subject)",
        "prediction": "Phishing" if prediction == 1 else "Legitimate",
        "legitimate_probability": round(legitimate_probability, 2),
        "phishing_probability": round(phishing_probability, 2),
        "risk_level": risk_level
    }
    st.session_state.analysis_history.insert(0, history_item)
    st.session_state.analysis_history = st.session_state.analysis_history[:50]


def run_email_analysis(subject, body, source_label="Manual Input", email_headers=None):
    """Extract 31 features, run Random Forest + Length-Bias Safeguard, and persist result."""
    feature_values = extract_features_python(subject, body)
    feature_dict = dict(zip(FEATURE_COLUMNS, feature_values))
    full_feature_df = pd.DataFrame([feature_dict])

    for feature in feature_names:
        if feature not in full_feature_df.columns:
            full_feature_df[feature] = 0

    model_input_df = full_feature_df[feature_names]

    raw_rf_prediction = int(model.predict(model_input_df)[0])
    probability = model.predict_proba(model_input_df)[0]
    class_to_probability = dict(zip(model.classes_, probability))

    legitimate_probability = float(class_to_probability.get(0, 0)) * 100
    phishing_probability = float(class_to_probability.get(1, 0)) * 100

    high_risk_reasons = get_warning_signs(feature_dict)
    risk_level = get_risk_level(phishing_probability / 100, RISK_BANDS)

    # Length-bias safeguard: override short messages with zero phishing/URL cues
    has_any_indicator = (
        len(high_risk_reasons) > 0
        or int(feature_dict.get("url_count", 0)) > 0
        or int(feature_dict.get("suspicious_word_count", 0)) > 0
        or int(feature_dict.get("urgent_keyword_count", 0)) > 0
        or int(feature_dict.get("financial_keyword_count", 0)) > 0
        or int(feature_dict.get("body_has_click_keyword", 0)) > 0
        or int(feature_dict.get("html_tag_count", 0)) > 0
    )

    body_len = int(feature_dict.get("body_length", 0))
    short_benign_override = (
        raw_rf_prediction == 1
        and not has_any_indicator
        and body_len <= 300
    )

    if short_benign_override:
        rf_prediction = 0
        risk_level = "Low Risk"
        recommended_action = (
            "No URLs, warning signs, or suspicious keywords were detected. "
            "The raw Random Forest score was elevated due to short message length "
            f"({body_len} characters), so the prototype classifies this email as "
            "Legitimate (Low Risk). Continue to verify unknown senders as normal."
        )
    else:
        rf_prediction = raw_rf_prediction
        recommended_action = get_recommended_action(rf_prediction, risk_level)

    save_history(subject, rf_prediction, legitimate_probability, phishing_probability, risk_level)

    st.session_state.last_result = {
        "analysis_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source_label,
        "subject": subject,
        "rf_prediction": rf_prediction,
        "raw_rf_prediction": raw_rf_prediction,
        "short_benign_override": short_benign_override,
        "legitimate_probability": legitimate_probability,
        "phishing_probability": phishing_probability,
        "risk_level": risk_level,
        "high_risk_reasons": high_risk_reasons,
        "recommended_action": recommended_action,
        "feature_dict": feature_dict,
        "full_feature_df": full_feature_df,
        "email_headers": email_headers,
    }
    st.session_state.scroll_to_result = True
    st.session_state.scroll_nonce += 1


# ============================================================
# SAMPLE EMAILS
# ============================================================
sample_phishing_subject = "URGENT"
sample_phishing_body = "Account suspended immediately. Reply now with password. Act today or account closed."

sample_legitimate_subject = "Meeting Reminder"
sample_legitimate_body = """Dear team,

This is a reminder that we will have our project discussion
tomorrow at 10 AM.

Please prepare your progress update before the meeting.

Thank you."""

sample_url_phishing_subject = "Security Alert: Verify Your Account"
sample_url_phishing_body = """Dear Customer,

Your account has been temporarily suspended due to suspicious activity.

Please verify your account immediately by clicking the link below:

http://192.168.0.10/secure/login/account/verify/update/password

Failure to verify your account within 24 hours will result
in permanent suspension.

Click here to confirm your identity, update your password,
and secure your account immediately.

Regards,
Account Security Department"""


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <span class="sidebar-logo">🛡️</span>
            <span class="sidebar-title">AI Phishing Detector</span>
            <div class="sidebar-subtitle">Cybersecurity Toolkit</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown('<div class="sidebar-section">MAIN</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["Dashboard", "Analyze Email", "Analysis History", "Reports & Features"],
        label_visibility="collapsed"
    )

    st.markdown('<div class="sidebar-section">SYSTEM</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="sidebar-info">
            <b>Model</b><br>Random Forest<br><br>
            <b>Processing</b><br>PySpark + Scikit-learn<br><br>
            <b>Features</b><br>URL-based + Email-based<br><br>
            <b>Classification</b><br>Phishing / Legitimate
        </div>
        """,
        unsafe_allow_html=True
    )

    if MODEL_LOADED:
        st.success("Model loaded successfully")
    else:
        st.error(f"Model could not be loaded: {MODEL_ERROR}")


# ============================================================
# TOP HEADER
# ============================================================
status_badge = "● SYSTEM READY" if MODEL_LOADED else "● MODEL OFFLINE"
st.markdown(
    f"""
    <div class="top-header">
        <div class="header-status">{status_badge}</div>
        <h1>AI Phishing Detector</h1>
        <p>Feature-based phishing email analysis powered by Random Forest, URL analysis and email-content indicators.</p>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# DASHBOARD
# ============================================================
if page == "Dashboard":
    st.markdown('<div class="page-title">Dashboard Overview</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">System monitoring and phishing detection overview</div>', unsafe_allow_html=True)

    history = st.session_state.analysis_history
    total_emails = len(history)
    phishing_count = sum(1 for item in history if item["prediction"] == "Phishing")
    legitimate_count = sum(1 for item in history if item["prediction"] == "Legitimate")
    high_risk_count = sum(1 for item in history if item["risk_level"] == "High Risk")
    accuracy = read_evaluation_accuracy()

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        metric_card("Emails Analyzed", total_emails, "kpi-blue", "Current session")
    with k2:
        metric_card("Phishing Detected", phishing_count, "kpi-red", "Current session")
    with k3:
        metric_card("High Risk", high_risk_count, "kpi-orange", "Probability ≥ %d%%" % round(RISK_BANDS["high"] * 100))
    with k4:
        metric_card("Legitimate", legitimate_count, "kpi-green", "Current session")
    with k5:
        metric_card("Model Accuracy", accuracy, "kpi-purple", "Saved evaluation")

    st.write("")
    render_model_comparison(compact=True, key_prefix="dash")
    st.write("")

    left, right = st.columns([1.7, 1])

    with left:
        with st.container(border=True):
            card_heading("Analysis Overview", "Email classification results from the current session")
            if history:
                overview_df = pd.DataFrame(
                    {"Category": ["Phishing", "Legitimate"], "Count": [phishing_count, legitimate_count]}
                ).set_index("Category")
                st.bar_chart(overview_df, use_container_width=True)
            else:
                st.info("No email has been analyzed yet. Open Analyze Email to start testing.")

    with right:
        with st.container(border=True):
            card_heading("Risk Distribution", "Risk levels based on the model's phishing probability")
            if history:
                risk_counts = {
                    "High Risk": sum(1 for item in history if item["risk_level"] == "High Risk"),
                    "Medium Risk": sum(1 for item in history if item["risk_level"] == "Medium Risk"),
                    "Low Risk": sum(1 for item in history if item["risk_level"] == "Low Risk"),
                }
                risk_df = pd.DataFrame(
                    {"Risk Level": list(risk_counts.keys()), "Count": list(risk_counts.values())}
                ).set_index("Risk Level")
                st.bar_chart(risk_df, use_container_width=True)
            else:
                st.info("Risk distribution will appear after email testing.")

    importance_df = load_feature_importance()
    if importance_df is not None:
        with st.container(border=True):
            card_heading("⭐ Top Feature Importance", "Features contributing most to Random Forest classification")
            top10 = importance_df.head(10).set_index("feature")
            st.bar_chart(top10, use_container_width=True)

    with st.container(border=True):
        card_heading("Recent Analysis", "Latest email detection results")
        if history:
            recent_df = pd.DataFrame(history[:8])
            recent_df = recent_df[["time", "subject", "prediction", "phishing_probability", "risk_level"]]
            recent_df.columns = ["Time", "Subject", "Prediction", "Phishing Probability (%)", "Risk Level"]
            st.dataframe(recent_df, use_container_width=True, hide_index=True)
        else:
            st.info("No recent analysis available.")


# ============================================================
# ANALYZE EMAIL
# ============================================================
elif page == "Analyze Email":
    st.markdown('<div class="page-title">Analyze Email</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Analyze pasted email content or upload an original email file (.eml) from Gmail</div>', unsafe_allow_html=True)

    with st.container(border=True):
        card_heading("🧪 Quick Sample Testing", "Load a predefined email for quick system testing")
        s1, s2, s3 = st.columns(3)

        with s1:
            if st.button("⚠️ Phishing Without URL", use_container_width=True):
                st.session_state.subject_input = sample_phishing_subject
                st.session_state.body_input = sample_phishing_body
                st.session_state.last_result = None
                st.rerun()

        with s2:
            if st.button("🔗 Phishing With URL", use_container_width=True):
                st.session_state.subject_input = sample_url_phishing_subject
                st.session_state.body_input = sample_url_phishing_body
                st.session_state.last_result = None
                st.rerun()

        with s3:
            if st.button("✅ Legitimate Email", use_container_width=True):
                st.session_state.subject_input = sample_legitimate_subject
                st.session_state.body_input = sample_legitimate_body
                st.session_state.last_result = None
                st.rerun()

    with st.container(border=True):
        card_heading("✉️ Email Content", "Paste the subject and body of the email you want to analyze")
        subject = st.text_input("Email Subject", key="subject_input", placeholder="Example: Security Alert: Verify Your Account")
        body = st.text_area("Email Body", height=240, key="body_input", placeholder="Paste the email content here...")
        check_clicked = st.button("🔍 Analyze Email", use_container_width=True, type="primary")

    st.markdown(
        '<div class="or-divider"><span>OR</span></div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown(
            """
            <div class="upload-card-title">Upload Original Email File</div>
            <div class="card-subtitle">Click Upload to select a file or simply drag and drop your Gmail email file into the box below</div>
            """,
            unsafe_allow_html=True,
        )

        uploaded_file = st.file_uploader(
            "Drag & Drop your email file or Browse",
            type=["eml", "txt"],
            key="eml_uploader",
            label_visibility="collapsed",
        )

        st.markdown(
            """
            <div class="upload-meta-row">
                <span>Supported formats: EML, TXT</span>
                <span>Maximum size: 25MB</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        parsed_upload = None
        upload_error = False
        if uploaded_file is not None:
            max_bytes = 25 * 1024 * 1024
            if uploaded_file.size > max_bytes:
                st.error("File exceeds the 25MB maximum size limit.")
                upload_error = True
            else:
                try:
                    parsed_upload = parse_eml_bytes(uploaded_file.getvalue())
                    hdr = parsed_upload["headers"]

                    st.caption(
                        f"**From:** `{hdr['from']}`  |  "
                        f"**Subject:** `{parsed_upload['subject'] or '(No subject)'}`"
                    )
                    with st.expander("👀 Preview Extracted Email Text"):
                        st.text(parsed_upload["body"][:2000] if parsed_upload["body"] else "(Empty body)")
                except Exception as e:
                    st.error("Could not parse the uploaded email file. Please verify it is a valid .eml or Gmail original file.")
                    st.exception(e)
                    upload_error = True

        analyze_upload_clicked = st.button(
            "🔍 Analyze Uploaded Email",
            use_container_width=True,
            type="primary",
            key="analyze_upload_btn",
        )

        with st.expander("ℹ️ How to download an original email from Gmail"):
            st.markdown(
                "1. Open the suspicious email in **Gmail**.\n"
                "2. Click the three vertical dots (**⋮**) at the top-right corner of the message.\n"
                "3. Select **Download message** (saves as `.eml`) — or select **Show original** → **Download Original**.\n"
                "4. Drag and drop the file above and click **🔍 Analyze Uploaded Email**."
            )

    if check_clicked:
        if not MODEL_LOADED:
            st.error(f"The Random Forest model could not be loaded: {MODEL_ERROR}")
        elif body.strip() == "":
            st.warning("Please enter the email body before analyzing.")
        else:
            try:
                run_email_analysis(subject, body, source_label="Manual Input", email_headers=None)
            except Exception as e:
                st.error("An error occurred while analyzing the email.")
                st.exception(e)

    if analyze_upload_clicked:
        if not MODEL_LOADED:
            st.error(f"The Random Forest model could not be loaded: {MODEL_ERROR}")
        elif uploaded_file is None:
            st.warning("Please upload or drag and drop a .eml or .txt email file first.")
        elif upload_error or parsed_upload is None:
            st.warning("Please upload a valid email file under 25MB before analyzing.")
        elif parsed_upload["body"].strip() == "":
            st.warning("The uploaded email file does not contain any readable text body to analyze.")
        else:
            try:
                run_email_analysis(
                    parsed_upload["subject"],
                    parsed_upload["body"],
                    source_label=f"Uploaded File ({uploaded_file.name})",
                    email_headers=parsed_upload["headers"],
                )
            except Exception as e:
                st.error("An error occurred while analyzing the uploaded email.")
                st.exception(e)

    # Render persisted result so clicking Download does not clear the page
    if st.session_state.last_result is not None:
        res = st.session_state.last_result
        rf_prediction = res["rf_prediction"]
        short_benign_override = res.get("short_benign_override", False)
        legitimate_probability = res["legitimate_probability"]
        phishing_probability = res["phishing_probability"]
        risk_level = res["risk_level"]
        high_risk_reasons = res["high_risk_reasons"]
        recommended_action = res["recommended_action"]
        feature_dict = res["feature_dict"]
        full_feature_df = res["full_feature_df"]

        url_count = int(feature_dict.get("url_count", 0))
        suspicious_word_count = int(feature_dict.get("suspicious_word_count", 0))
        urgent_keyword_count = int(feature_dict.get("urgent_keyword_count", 0))
        credential_request_count = int(feature_dict.get("credential_request_count", 0))
        sensitive_info_request_count = int(feature_dict.get("sensitive_info_request_count", 0))
        threat_keyword_count = int(feature_dict.get("threat_keyword_count", 0))

        st.markdown(
            '<div id="prediction-result-anchor" style="scroll-margin-top: 20px;"></div>',
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            card_heading("📋 Prediction Result", f"Source: {res.get('source', 'Manual Input')}")
            if rf_prediction == 1:
                st.markdown(
                    """
                    <div class="result-phishing">
                        <div class="result-title">⚠️ PHISHING EMAIL DETECTED</div>
                        <div class="result-description">The Random Forest model classified this email as phishing.</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            elif short_benign_override:
                st.markdown(
                    """
                    <div class="result-legitimate">
                        <div class="result-title">✅ LEGITIMATE EMAIL (SAFEGUARD APPLIED)</div>
                        <div class="result-description">No URLs, warning signs, or suspicious keywords were found in this short message; the length-bias safeguard overrode the raw model alert.</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    """
                    <div class="result-legitimate">
                        <div class="result-title">✅ LEGITIMATE EMAIL</div>
                        <div class="result-description">The Random Forest model classified this email as legitimate.</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            legit_label = "Raw Model Legitimate Prob." if short_benign_override else "Legitimate Probability"
            phish_label = "Raw Model Phishing Prob." if short_benign_override else "Phishing Probability"

            p1, p2, p3 = st.columns(3)
            with p1:
                st.markdown(
                    f"""
                    <div class="prob-card">
                        <div class="prob-title">{legit_label}</div>
                        <div class="prob-value">{legitimate_probability:.2f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            with p2:
                st.markdown(
                    f"""
                    <div class="prob-card">
                        <div class="prob-title">{phish_label}</div>
                        <div class="prob-value">{phishing_probability:.2f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            with p3:
                risk_css = {
                    "High Risk": "risk-high",
                    "Medium Risk": "risk-medium",
                    "Low Risk": "risk-low",
                }.get(risk_level, "risk-low")
                st.markdown(
                    f"""
                    <div class="prob-card">
                        <div class="prob-title">Final Risk Level</div>
                        <div class="risk-box {risk_css}">{html.escape(risk_level)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                st.caption("Risk bands (phishing probability): " + describe_bands(RISK_BANDS))

            if short_benign_override:
                body_len = int(feature_dict.get("body_length", 0))
                st.info(
                    f"ℹ️ **Length-Bias Safeguard Applied:** The raw Random Forest model returned a "
                    f"{phishing_probability:.2f}% phishing score because short emails ({body_len} characters) "
                    f"strongly correlate with phishing in the training dataset. Because 0 URLs, 0 warning signs, "
                    f"and 0 suspicious keywords were detected, the prototype adjusted the final verdict to "
                    f"**Legitimate (Low Risk)**."
                )

        with st.container(border=True):
            card_heading("Model Confidence", "Probability distribution returned by Random Forest")
            probability_df = pd.DataFrame(
                {"Class": ["Legitimate", "Phishing"], "Probability (%)": [legitimate_probability, phishing_probability]}
            ).set_index("Class")
            st.bar_chart(probability_df, use_container_width=True)

        if rf_prediction == 0 and risk_level != "Low Risk":
            st.warning(
                "⚠️ The model classified this email as legitimate, but its phishing "
                "probability is in the " + risk_level + " range. Please review it carefully."
            )

        with st.container(border=True):
            card_heading("🧭 Recommended Action", "Suggested safety action based on the prediction and the risk level")
            st.info(recommended_action)

        with st.container(border=True):
            card_heading("📊 Feature Summary", "Key indicators extracted from the submitted email")
            f1, f2, f3, f4 = st.columns(4)
            with f1:
                feature_card("URLs Detected", url_count)
            with f2:
                feature_card("Suspicious Words", suspicious_word_count)
            with f3:
                feature_card("Urgent Keywords", urgent_keyword_count)
            with f4:
                feature_card("Credential Requests", credential_request_count)

            f5, f6, f7, f8 = st.columns(4)
            with f5:
                feature_card("Sensitive Info Requests", sensitive_info_request_count)
            with f6:
                feature_card("Threat Keywords", threat_keyword_count)
            with f7:
                feature_card("Risk Level", risk_level.replace(" Risk", ""))
            with f8:
                feature_card("Phishing Probability", f"{phishing_probability:.1f}%")

        with st.container(border=True):
            card_heading("🚩 Warning Signs Found", "Cues found in the email text. They explain the result but do not change the risk level")
            if high_risk_reasons:
                chip_html = "".join([f'<span class="indicator-chip">⚠️ {html.escape(reason)}</span>' for reason in high_risk_reasons])
                st.markdown(chip_html, unsafe_allow_html=True)
            else:
                st.markdown('<span class="safe-chip">✓ No warning signs found</span>', unsafe_allow_html=True)

        with st.container(border=True):
            card_heading("🔗 URL Analysis", "URL-based features extracted from the email body")
            u1, u2, u3, u4 = st.columns(4)
            with u1:
                feature_card("URL Count", int(feature_dict.get("url_count", 0)))
            with u2:
                avg_url_len = float(feature_dict.get("avg_url_length", 0))
                feature_card("Average URL Length", f"{avg_url_len:.1f}")
            with u3:
                feature_card("IP-based URL", "Yes" if int(feature_dict.get("has_ip_url", 0)) else "No")
            with u4:
                feature_card("Suspicious URL Keywords", int(feature_dict.get("suspicious_url_keyword_count", 0)))

        email_headers = res.get("email_headers")
        if email_headers:
            with st.container(border=True):
                card_heading(
                    "📬 Email Header & Authentication Metadata",
                    "Extracted from the uploaded .eml file (displayed for context; does not alter the 31-feature Random Forest score)"
                )
                h1, h2 = st.columns(2)
                with h1:
                    st.markdown(f"**From:** `{email_headers['from']}`")
                    st.markdown(f"**To:** `{email_headers['to']}`")
                with h2:
                    st.markdown(f"**Reply-To:** `{email_headers['reply_to']}`")
                    st.markdown(f"**Date:** `{email_headers['date']}`")

                a1, a2, a3, a4 = st.columns(4)
                with a1:
                    feature_card("SPF", email_headers["spf"].upper())
                with a2:
                    feature_card("DKIM", email_headers["dkim"].upper())
                with a3:
                    feature_card("DMARC", email_headers["dmarc"].upper())
                with a4:
                    feature_card("Attachments", len(email_headers.get("attachments", [])))

                if email_headers.get("attachments"):
                    st.caption("Attachment filenames: " + ", ".join(email_headers["attachments"]))

                if email_headers.get("header_warnings"):
                    hdr_chips = "".join(
                        f'<span class="indicator-chip">⚠️ {html.escape(w)}</span>'
                        for w in email_headers["header_warnings"]
                    )
                    st.markdown(hdr_chips, unsafe_allow_html=True)
                else:
                    st.markdown('<span class="safe-chip">✓ No header authentication failures detected</span>', unsafe_allow_html=True)

        with st.expander("🔎 View All Extracted Features"):
            st.dataframe(full_feature_df, use_container_width=True, hide_index=True)

        report_data = {
            "analysis_time": res["analysis_time"],
            "input_source": res.get("source", "Manual Input"),
            "subject": res["subject"],
            "final_prediction": "Phishing" if rf_prediction == 1 else "Legitimate",
            "raw_random_forest_prediction": "Phishing" if res.get("raw_rf_prediction", rf_prediction) == 1 else "Legitimate",
            "length_bias_safeguard_applied": short_benign_override,
            "legitimate_probability": round(legitimate_probability, 2),
            "phishing_probability": round(phishing_probability, 2),
            "risk_level": risk_level,
            "warning_signs_found": "; ".join(high_risk_reasons) if high_risk_reasons else "None",
            "recommended_action": recommended_action,
            **feature_dict,
        }
        report_csv = pd.DataFrame([report_data]).to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Analysis Report",
            data=report_csv,
            file_name="phishing_email_analysis_report.csv",
            mime="text/csv",
            use_container_width=True
        )

        if st.session_state.get("scroll_to_result", False):
            st.session_state.scroll_to_result = False
            nonce = st.session_state.get("scroll_nonce", 0)
            components.html(
                f"""
                <script>
                // scroll-nonce: {nonce}
                (function() {{
                    let attempts = 0;
                    function scrollToResult() {{
                        const anchor = window.parent.document.getElementById("prediction-result-anchor");
                        if (anchor) {{
                            anchor.scrollIntoView({{ behavior: "smooth", block: "start" }});
                            return;
                        }}
                        if (attempts < 30) {{
                            attempts += 1;
                            setTimeout(scrollToResult, 50);
                        }}
                    }}
                    setTimeout(scrollToResult, 120);
                }})();
                </script>
                """,
                height=0,
                width=0,
            )


# ============================================================
# ANALYSIS HISTORY
# ============================================================
elif page == "Analysis History":
    st.markdown('<div class="page-title">Analysis History</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Detection results from the current application session</div>', unsafe_allow_html=True)

    history = st.session_state.analysis_history

    if history:
        phishing_count = sum(1 for item in history if item["prediction"] == "Phishing")
        legitimate_count = sum(1 for item in history if item["prediction"] == "Legitimate")
        high_risk_count = sum(1 for item in history if item["risk_level"] == "High Risk")

        h1, h2, h3, h4 = st.columns(4)
        with h1:
            metric_card("Total Analyses", len(history), "kpi-blue")
        with h2:
            metric_card("Phishing", phishing_count, "kpi-red")
        with h3:
            metric_card("Legitimate", legitimate_count, "kpi-green")
        with h4:
            metric_card("High Risk", high_risk_count, "kpi-orange")

        st.write("")
        history_df = pd.DataFrame(history)
        history_df.columns = [
            "Time",
            "Subject",
            "Prediction",
            "Legitimate Probability (%)",
            "Phishing Probability (%)",
            "Risk Level"
        ]
        st.dataframe(history_df, use_container_width=True, hide_index=True)

        if st.button("🗑️ Clear Session History"):
            st.session_state.analysis_history = []
            st.rerun()
    else:
        st.info("No analysis history yet. Analyze an email to create history.")


# ============================================================
# REPORTS & FEATURES
# ============================================================
elif page == "Reports & Features":
    render_reports_page(model)


# ============================================================
# FOOTER
# ============================================================
st.markdown(
    """
    <div class="footer">
        AI Phishing Detector · Final Year Project ·
        Random Forest · PySpark · Scikit-learn · Streamlit
    </div>
    """,
    unsafe_allow_html=True
)