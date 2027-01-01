"""
risk_levels.py
===============
Risk level of the prototype, taken from the Random Forest's phishing probability.

  * The Low / Medium / High cut-offs are NOT hand-picked. They are set from data by
    calibrate_risk_bands.py and stored in model/risk_bands.json.
  * Rule-based keyword cues are still shown, but only as an EXPLANATION ("warning signs found").
    They carry no points and do not change the risk level.
"""
import json
import os

BANDS_PATH = "model/risk_bands.json"
DEFAULT_BANDS = {"low": 0.21, "high": 0.59, "source": "default"}


def load_risk_bands():
    """Read the calibrated cut-offs; fall back to the defaults if the file is missing or invalid."""
    try:
        with open(BANDS_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)
        low, high = float(data["low"]), float(data["high"])
        if 0.0 < low < high < 1.0:
            return {"low": low, "high": high, "source": "calibrated",
                    "tolerance": data.get("tolerance"), "test_bands": data.get("test_bands")}
    except Exception:
        pass
    return dict(DEFAULT_BANDS)


def get_risk_level(phishing_probability, bands=None):
    """phishing_probability is a fraction between 0 and 1."""
    bands = bands or load_risk_bands()
    if phishing_probability >= bands["high"]:
        return "High Risk"
    if phishing_probability >= bands["low"]:
        return "Medium Risk"
    return "Low Risk"


def get_warning_signs(feature_dict):
    """Plain-language cues found in the email text (explanation only, no points)."""
    checks = [
        ("credential_request_count", lambda v: v > 0, "Credential request detected"),
        ("sensitive_info_request_count", lambda v: v > 0, "Sensitive information request detected"),
        ("has_password_request", lambda v: v == 1, "Password request detected"),
        ("threat_keyword_count", lambda v: v > 0, "Threat-related words detected"),
        ("time_pressure_keyword_count", lambda v: v > 0, "Time-pressure words detected"),
        ("reply_request_count", lambda v: v > 0, "Request to reply or provide information detected"),
        ("no_url_but_suspicious", lambda v: v == 1, "Suspicious wording without any URL detected"),
        ("has_ip_url", lambda v: v == 1, "IP address used in a URL"),
        ("suspicious_url_keyword_count", lambda v: v >= 3, "Several suspicious keywords in the URL"),
    ]
    signs = []
    for name, test, text in checks:
        try:
            if test(float(feature_dict.get(name, 0))):
                signs.append(text)
        except (TypeError, ValueError):
            continue
    return signs


def get_recommended_action(rf_prediction, risk_level):
    if rf_prediction == 1:
        return (
            "Do not click any links, download attachments, or reply to this email. "
            "Verify the sender through an official communication channel before taking action."
        )
    if risk_level != "Low Risk":
        return (
            "The Random Forest model classified this email as legitimate, but its phishing "
            "probability is not low. Avoid sharing passwords or personal information and "
            "verify the sender before trusting the email."
        )
    return (
        "The email appears legitimate based on the model prediction. Continue to be careful "
        "with unknown senders, attachments, links, and requests for sensitive information."
    )


def describe_bands(bands=None):
    """Short text for the interface, e.g. 'Low < 21%, Medium 21-59%, High >= 59%'."""
    bands = bands or load_risk_bands()
    return "Low < %d%%  |  Medium %d-%d%%  |  High >= %d%%" % (
        round(bands["low"] * 100), round(bands["low"] * 100), round(bands["high"] * 100),
        round(bands["high"] * 100))
