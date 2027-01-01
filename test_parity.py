"""
test_parity.py
==============
Automated feature-extraction parity test verifying 100% numerical equality
between PySpark SQL (add_feature_columns) and pure Python (extract_features_python)
across all 31 features on representative edge-case emails.
"""
import csv
import os
import sys
import tempfile

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from feature_extraction import FEATURE_COLUMNS, add_feature_columns, extract_features_python

TEST_CASES = [
    ("Leading/trailing spaces", "  Security Alert  ", "  Please verify your account immediately at http://example.com/login  "),
    ("Uppercase URL", "Check link", "Visit HTTPS://WWW.SECURE-BANK.COM/VERIFY/ACCOUNT?id=123&token=99 now."),
    ("Multiple URLs & IP", "Account Notice", "Click http://192.168.0.10/secure/login/update/password or www.help-desk.org/confirm"),
    ("HTML tags & email", "Invoice #402", "<html><body><p>Dear user, contact support@company.com and click here for refund payment.</p></body></html>"),
    ("Link-free phishing", "FINAL WARNING", "Your account will be suspended within 24 hours. Reply to this email with your password and bank account."),
    ("Short benign reminder", "Meeting Reminder", "the meeting will be around 10 minutes. Please make preparations."),
    ("Empty subject", "", "Normal plain text email with no links and no uppercase words or special triggers."),
]


def main():
    spark = SparkSession.builder.appName("FeatureParityTest").master("local[1]").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(suffix=".csv")
        os.close(fd)
        with open(tmp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["case_name", "subject", "body"])
            for name, subj, body in TEST_CASES:
                writer.writerow([name, subj, body])

        sdf = spark.read.option("header", True).option("multiLine", True).option("quote", '"').option("escape", '"').csv(tmp_path)
        spark_out = add_feature_columns(sdf).select(["case_name"] + FEATURE_COLUMNS).collect()

        mismatches = []
        for (name, subj, body), srow in zip(TEST_CASES, spark_out):
            py_vals = extract_features_python(subj, body)
            for col_name, py_val in zip(FEATURE_COLUMNS, py_vals):
                sp_val = srow[col_name]
                if isinstance(py_val, float) or isinstance(sp_val, float):
                    if abs(float(py_val) - float(sp_val)) > 1e-6:
                        mismatches.append((name, col_name, sp_val, py_val))
                else:
                    if int(py_val) != int(sp_val):
                        mismatches.append((name, col_name, sp_val, py_val))

        if mismatches:
            print(f"PARITY FAILED: {len(mismatches)} mismatch(es):")
            for m in mismatches:
                print(" ", m)
            sys.exit(1)
        print(f"PARITY PASSED: 100% exact agreement across {len(TEST_CASES)} edge cases x {len(FEATURE_COLUMNS)} features ({len(TEST_CASES)*len(FEATURE_COLUMNS)} checks).")
    finally:
        spark.stop()
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    main()
