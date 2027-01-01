"""
feature_extraction.py
======================
Merged feature extraction module combining:
  - The 23 report-required features (Tables 3.7 / 3.8)
  - 8 additional phishing-specific features (credential/sensitive-info/
    threat/time-pressure detection) as a documented extension

Two parallel implementations are kept in sync:
  - add_feature_columns(df)      -> Spark SQL / built-in functions only,
                                     NO Python UDFs.
  - extract_features_python(...) -> Pure Python, used by app.py for
                                     single-email inference.
"""

import re

try:
    from pyspark.sql.functions import (
        col, lit, coalesce, lower, length, regexp_replace,
        when, size, concat_ws, expr, trim
    )
    _PYSPARK_AVAILABLE = True
except ImportError:
    _PYSPARK_AVAILABLE = False


# ============================================================
# Feature column names (23 report-required + 8 extension features)
# ============================================================
FEATURE_COLUMNS = [
    # URL-based features (Table 3.7)
    "url_count",
    "has_url",
    "avg_url_length",
    "max_url_length",
    "has_http",
    "has_https",
    "has_www",
    "dot_count",
    "slash_count",
    "special_char_count",
    "digit_count",
    "has_ip_url",
    "suspicious_url_keyword_count",

    # Email-based features (Table 3.8)
    "subject_length",
    "body_length",
    "word_count",
    "urgent_keyword_count",
    "suspicious_word_count",
    "financial_keyword_count",
    "uppercase_word_count",
    "email_address_count",
    "html_tag_count",
    "body_has_click_keyword",

    # Extra email-based phishing features (documented extension)
    "credential_request_count",
    "sensitive_info_request_count",
    "threat_keyword_count",
    "time_pressure_keyword_count",
    "reply_request_count",
    "has_password_request",
    "has_sensitive_info_request",
    "no_url_but_suspicious",
]


# ============================================================
# Keyword lists
# ============================================================
SUSPICIOUS_URL_KEYWORDS = [
    "login", "verify", "secure", "account", "update", "bank",
    "signin", "confirm", "password", "payment", "refund", "alert"
]

URGENT_KEYWORDS = [
    "urgent", "immediately", "warning", "limited", "suspended",
    "verify", "required", "expire", "action", "important"
]

SUSPICIOUS_EMAIL_WORDS = [
    "verify", "password", "account", "login", "click", "security",
    "update", "confirm", "bank", "payment", "refund", "suspended"
]

FINANCIAL_KEYWORDS = [
    "bank", "payment", "refund", "transaction", "money",
    "credit", "debit", "invoice", "transfer"
]

CREDENTIAL_REQUEST_KEYWORDS = [
    "password", "username", "login", "credential",
    "verify your account", "confirm your identity", "account verification"
]

SENSITIVE_INFO_KEYWORDS = [
    "full name", "email address", "phone number", "date of birth",
    "bank account", "credit card", "debit card", "security answer",
    "personal information"
]

THREAT_KEYWORDS = [
    "suspended", "restricted", "terminated", "disabled", "blocked",
    "closed", "permanent suspension", "account closure", "final warning"
]

TIME_PRESSURE_KEYWORDS = [
    "within 24 hours", "immediately", "today", "urgent",
    "as soon as possible", "failure to respond", "last warning"
]

REPLY_REQUEST_KEYWORDS = [
    "reply to this email", "send us", "provide your", "submit your",
    "respond with", "email us your"
]


# ============================================================
# Spark helper: count total keyword OCCURRENCES (not just presence)
# ============================================================
def _escape_regex(keyword):
    return re.sub(r"([.^$*+?{}\[\]\\|()])", r"\\\1", keyword)


def keyword_occurrence_count(column_name, keywords):
    """
    Count total occurrences of all keywords in a column (summed), using
    Spark's built-in regexp_extract_all -- no Python UDF required.
    """
    total = lit(0)
    for keyword in keywords:
        pattern = _escape_regex(keyword.lower())
        total = total + size(expr(f"regexp_extract_all(lower({column_name}), '{pattern}', 0)"))
    return total


# ============================================================
# PySpark Feature Extraction (no Python UDFs)
# ============================================================
def add_feature_columns(df):
    """Add all 31 feature columns using Spark built-in functions only."""
    if not _PYSPARK_AVAILABLE:
        raise ImportError(
            "PySpark is not installed. add_feature_columns() requires PySpark "
            "(pip install pyspark). extract_features_python() does not."
        )

    df = df.withColumn("subject", coalesce(col("subject"), lit("")))
    df = df.withColumn("body", coalesce(col("body"), lit("")))

    # Extract URLs into array (case-insensitive)
    df = df.withColumn(
        "urls_array",
        expr(r"regexp_extract_all(body, '(?i)(https?://\\S+|www\\.\\S+)', 0)")
    )
    df = df.withColumn("all_urls_text", lower(concat_ws(" ", col("urls_array"))))
    df = df.withColumn("url_lengths", expr("transform(urls_array, x -> length(x))"))

    # --- URL-based features ---
    df = df.withColumn("url_count", size(col("urls_array")))
    df = df.withColumn("has_url", when(col("url_count") > 0, 1).otherwise(0))

    df = df.withColumn(
        "avg_url_length",
        when(
            col("url_count") > 0,
            expr("aggregate(url_lengths, 0D, (acc, x) -> acc + x) / size(url_lengths)")
        ).otherwise(0.0)
    )
    df = df.withColumn(
        "max_url_length",
        when(col("url_count") > 0, expr("array_max(url_lengths)")).otherwise(0.0)
    )
    df = df.withColumn("has_http", when(col("all_urls_text").contains("http://"), 1).otherwise(0))
    df = df.withColumn("has_https", when(col("all_urls_text").contains("https://"), 1).otherwise(0))
    df = df.withColumn("has_www", when(col("all_urls_text").contains("www."), 1).otherwise(0))
    df = df.withColumn(
        "dot_count",
        length(col("all_urls_text")) - length(regexp_replace(col("all_urls_text"), r"\.", ""))
    )
    df = df.withColumn(
        "slash_count",
        length(col("all_urls_text")) - length(regexp_replace(col("all_urls_text"), "/", ""))
    )
    df = df.withColumn(
        "special_char_count",
        length(regexp_replace(col("all_urls_text"), r"[A-Za-z0-9\s]", ""))
    )
    df = df.withColumn(
        "digit_count",
        length(regexp_replace(col("all_urls_text"), r"[^0-9]", ""))
    )
    df = df.withColumn(
        "has_ip_url",
        when(col("all_urls_text").rlike(r"(\d{1,3}\.){3}\d{1,3}"), 1).otherwise(0)
    )
    df = df.withColumn(
        "suspicious_url_keyword_count",
        keyword_occurrence_count("all_urls_text", SUSPICIOUS_URL_KEYWORDS)
    )

    # --- Email-based features ---
    df = df.withColumn("subject_length", length(col("subject")))
    df = df.withColumn("body_length", length(col("body")))
    df = df.withColumn(
        "word_count",
        when(length(trim(col("body"))) > 0, size(expr(r"split(trim(body), '\\s+')"))).otherwise(0)
    )
    df = df.withColumn("urgent_keyword_count", keyword_occurrence_count("body", URGENT_KEYWORDS))
    df = df.withColumn("suspicious_word_count", keyword_occurrence_count("body", SUSPICIOUS_EMAIL_WORDS))
    df = df.withColumn("financial_keyword_count", keyword_occurrence_count("body", FINANCIAL_KEYWORDS))

    df = df.withColumn(
        "uppercase_word_count",
        size(expr(r"regexp_extract_all(body, '\\b[A-Z]{2,}\\b', 0)"))
    )
    df = df.withColumn(
        "email_address_count",
        size(expr(r"regexp_extract_all(body, '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}', 0)"))
    )
    df = df.withColumn(
        "html_tag_count",
        size(expr(r"regexp_extract_all(body, '<[^>]+>', 0)"))
    )
    df = df.withColumn(
        "body_has_click_keyword",
        when(lower(col("body")).contains("click here"), 1).otherwise(0)
    )

    # --- Extra email-based phishing features ---
    df = df.withColumn("credential_request_count", keyword_occurrence_count("body", CREDENTIAL_REQUEST_KEYWORDS))
    df = df.withColumn("sensitive_info_request_count", keyword_occurrence_count("body", SENSITIVE_INFO_KEYWORDS))
    df = df.withColumn("threat_keyword_count", keyword_occurrence_count("body", THREAT_KEYWORDS))
    df = df.withColumn("time_pressure_keyword_count", keyword_occurrence_count("body", TIME_PRESSURE_KEYWORDS))
    df = df.withColumn("reply_request_count", keyword_occurrence_count("body", REPLY_REQUEST_KEYWORDS))
    df = df.withColumn("has_password_request", when(lower(col("body")).contains("password"), 1).otherwise(0))
    df = df.withColumn("has_sensitive_info_request", when(col("sensitive_info_request_count") > 0, 1).otherwise(0))
    df = df.withColumn(
        "no_url_but_suspicious",
        when(
            (col("url_count") == 0) &
            (
                (col("credential_request_count") > 0) |
                (col("sensitive_info_request_count") > 0) |
                (col("threat_keyword_count") > 0) |
                (col("time_pressure_keyword_count") > 0) |
                (col("reply_request_count") > 0)
            ),
            1
        ).otherwise(0)
    )

    df = df.drop("urls_array", "all_urls_text", "url_lengths")
    return df


# ============================================================
# Python Feature Extraction for Streamlit single-email inference
# (kept in exact sync with the Spark version above)
# ============================================================
URL_REGEX = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_REGEX = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
HTML_TAG_REGEX = re.compile(r"<[^>]+>")
UPPERCASE_WORD_REGEX = re.compile(r"\b[A-Z]{2,}\b")


def extract_urls(text):
    if text is None:
        return []
    return URL_REGEX.findall(str(text))


def count_keyword_occurrences(text, keywords):
    """Total occurrences of all keywords in text (summed) -- matches Spark version."""
    if text is None:
        return 0
    text = str(text).lower()
    return sum(text.count(keyword.lower()) for keyword in keywords)


def has_ip_address(url):
    return 1 if re.search(r"(\d{1,3}\.){3}\d{1,3}", url) else 0


def extract_features_python(subject, body):
    """Extract all 31 features for one email. Order matches FEATURE_COLUMNS."""
    if subject is None:
        subject = ""
    if body is None:
        body = ""
    subject = str(subject)
    body = str(body)

    urls = extract_urls(body)
    url_lengths = [len(url) for url in urls]
    all_urls_text = " ".join(urls).lower()

    avg_url_length = float(sum(url_lengths) / len(url_lengths)) if url_lengths else 0.0
    max_url_length = float(max(url_lengths)) if url_lengths else 0.0
    has_ip_url = max([has_ip_address(url) for url in urls], default=0)

    credential_request_count = count_keyword_occurrences(body, CREDENTIAL_REQUEST_KEYWORDS)
    sensitive_info_request_count = count_keyword_occurrences(body, SENSITIVE_INFO_KEYWORDS)
    threat_keyword_count = count_keyword_occurrences(body, THREAT_KEYWORDS)
    time_pressure_keyword_count = count_keyword_occurrences(body, TIME_PRESSURE_KEYWORDS)
    reply_request_count = count_keyword_occurrences(body, REPLY_REQUEST_KEYWORDS)

    has_password_request = 1 if "password" in body.lower() else 0
    has_sensitive_info_request = 1 if sensitive_info_request_count > 0 else 0

    no_url_but_suspicious = 1 if (
        len(urls) == 0 and (
            credential_request_count > 0 or sensitive_info_request_count > 0 or
            threat_keyword_count > 0 or time_pressure_keyword_count > 0 or
            reply_request_count > 0
        )
    ) else 0

    return (
        # URL-based features
        int(len(urls)),
        int(1 if len(urls) > 0 else 0),
        avg_url_length,
        max_url_length,
        int(1 if "http://" in all_urls_text else 0),
        int(1 if "https://" in all_urls_text else 0),
        int(1 if "www." in all_urls_text else 0),
        int(all_urls_text.count(".")),
        int(all_urls_text.count("/")),
        int(len(re.findall(r"[^a-zA-Z0-9\s]", all_urls_text))),
        int(len(re.findall(r"\d", all_urls_text))),
        int(has_ip_url),
        int(count_keyword_occurrences(all_urls_text, SUSPICIOUS_URL_KEYWORDS)),

        # Email-based features
        int(len(subject)),
        int(len(body)),
        int(len(body.split())),
        int(count_keyword_occurrences(body, URGENT_KEYWORDS)),
        int(count_keyword_occurrences(body, SUSPICIOUS_EMAIL_WORDS)),
        int(count_keyword_occurrences(body, FINANCIAL_KEYWORDS)),
        int(len(UPPERCASE_WORD_REGEX.findall(body))),
        int(len(EMAIL_REGEX.findall(body))),
        int(len(HTML_TAG_REGEX.findall(body))),
        int(1 if "click here" in body.lower() else 0),

        # Extra phishing features
        int(credential_request_count),
        int(sensitive_info_request_count),
        int(threat_keyword_count),
        int(time_pressure_keyword_count),
        int(reply_request_count),
        int(has_password_request),
        int(has_sensitive_info_request),
        int(no_url_but_suspicious),
    )