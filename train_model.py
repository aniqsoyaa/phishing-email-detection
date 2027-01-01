import os
import sys
import glob
import shutil

# ============================================================
# Force PySpark to use current virtual environment Python
# ============================================================
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

# Prevent conflict with manually installed Spark path
os.environ.pop("SPARK_HOME", None)
os.environ.pop("PYTHONPATH", None)

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, trim, lower

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from feature_extraction import add_feature_columns, FEATURE_COLUMNS


# ============================================================
# 1. Settings
# ============================================================
USE_SAMPLE = False   # Keep False for final results
SAMPLE_SIZE = 5000

DATASET_PATH = "dataset/AVN_Basic.csv"
MODEL_FOLDER = "model"
PROCESSED_FEATURE_FOLDER = "processed_features"
SPARK_TEMP_FOLDER = "spark_temp"


# ============================================================
# 2. Create Required Folders
# ============================================================
os.makedirs(MODEL_FOLDER, exist_ok=True)
os.makedirs(SPARK_TEMP_FOLDER, exist_ok=True)

os.environ["SPARK_LOCAL_DIRS"] = os.path.abspath(SPARK_TEMP_FOLDER)


# ============================================================
# 3. Start Spark Session
# ============================================================
spark = SparkSession.builder \
    .appName("Train Phishing Email Detection Model") \
    .master("local[2]") \
    .config("spark.local.dir", os.path.abspath(SPARK_TEMP_FOLDER)) \
    .config("spark.sql.shuffle.partitions", "4") \
    .config("spark.python.worker.reuse", "false") \
    .config("spark.network.timeout", "600s") \
    .config("spark.executor.heartbeatInterval", "60s") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")


# ============================================================
# 4. Load Dataset using PySpark
# ============================================================
print("\n==============================")
print("LOADING DATASET")
print("==============================")

df = spark.read \
    .option("header", True) \
    .option("inferSchema", True) \
    .option("multiLine", True) \
    .option("quote", '"') \
    .option("escape", '"') \
    .csv(DATASET_PATH)

print("Original records:", df.count())

print("\nOriginal label distribution:")
df.groupBy("label").count().orderBy("label").show()


# ============================================================
# 5. Data Cleaning using PySpark
# ============================================================
print("\n==============================")
print("DATA CLEANING")
print("==============================")

df = df.withColumn("label", col("label").cast("int"))
df = df.filter(col("label").isin([0, 1]))

df = df.filter(
    col("body").isNotNull() &
    (trim(col("body")) != "") &
    ~lower(trim(col("body"))).isin("nan", "none", "null")
)

df = df.fillna({"subject": ""})
df = df.dropDuplicates(["body"])

if USE_SAMPLE:
    fraction = min(1.0, SAMPLE_SIZE / df.count())
    df = df.sample(withReplacement=False, fraction=fraction, seed=42)

print("Cleaned records:", df.count())

print("\nCleaned label distribution:")
df.groupBy("label").count().orderBy("label").show()


# ============================================================
# 6. Feature Extraction using PySpark
# ============================================================
print("\n==============================")
print("FEATURE EXTRACTION")
print("==============================")

feature_df = add_feature_columns(df)

selected_columns = ["label"] + FEATURE_COLUMNS
feature_df = feature_df.select(selected_columns)

print("Feature extraction completed.")
feature_df.show(5, truncate=False)
feature_df.printSchema()


# ============================================================
# 7. Save Feature Dataset to CSV using PySpark
# ============================================================
print("\n==============================")
print("SAVING FEATURES TO CSV")
print("==============================")

feature_df.repartition(4).write \
    .mode("overwrite") \
    .option("header", True) \
    .csv(PROCESSED_FEATURE_FOLDER)

# FIXED: sorted() guarantees identical row order across train/baseline/calibration scripts
csv_files = sorted(glob.glob(os.path.join(PROCESSED_FEATURE_FOLDER, "part-*.csv")))

if len(csv_files) == 0:
    raise FileNotFoundError("No CSV feature files found in processed_features folder.")

print("Feature CSV files saved:")
for file_path in csv_files:
    print(file_path)


# ============================================================
# 8. Read Feature CSV using Pandas
# ============================================================
print("\n==============================")
print("READING FEATURES WITH PANDAS")
print("==============================")

pandas_df = pd.concat([pd.read_csv(file_path) for file_path in csv_files], ignore_index=True)

print("Pandas feature dataset shape:", pandas_df.shape)
print(pandas_df.head())


# ============================================================
# 9. Prepare X and y
# ============================================================
print("\n==============================")
print("PREPARING TRAINING DATA")
print("==============================")

for feature in FEATURE_COLUMNS:
    pandas_df[feature] = pd.to_numeric(pandas_df[feature], errors="coerce").fillna(0)

pandas_df["label"] = pd.to_numeric(pandas_df["label"], errors="coerce").fillna(0).astype(int)

X = pandas_df[FEATURE_COLUMNS]
y = pandas_df["label"]

print("Total feature records:", len(X))
print("Total labels:", len(y))


# ============================================================
# 10. Train-Test Split
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records :", len(X_test))


# ============================================================
# 11. Train Random Forest Model
# ============================================================
print("\n==============================")
print("TRAINING RANDOM FOREST MODEL")
print("==============================")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)
print("Random Forest training completed.")


# ============================================================
# 12. Model Prediction & Evaluation
# ============================================================
print("\n==============================")
print("MODEL EVALUATION")
print("==============================")

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_prob)

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix:")
print(cm)
print(f"\nTP: {tp}\nTN: {tn}\nFP: {fp}\nFN: {fn}")

print("\nEvaluation Results:")
print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1-score :", round(f1, 4))
print("ROC-AUC  :", round(roc_auc, 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))


# ============================================================
# 13. Feature Importance
# ============================================================
feature_importance_df = pd.DataFrame({
    "feature": FEATURE_COLUMNS,
    "importance": model.feature_importances_
}).sort_values(by="importance", ascending=False)

print("\nTop 10 Important Features:")
print(feature_importance_df.head(10))


# ============================================================
# 14. Save Model and Output Files
# ============================================================
print("\n==============================")
print("SAVING MODEL")
print("==============================")

joblib.dump(model, os.path.join(MODEL_FOLDER, "random_forest_model.pkl"))
joblib.dump(FEATURE_COLUMNS, os.path.join(MODEL_FOLDER, "feature_names.pkl"))

feature_importance_df.to_csv(
    os.path.join(MODEL_FOLDER, "feature_importance.csv"),
    index=False
)

with open(os.path.join(MODEL_FOLDER, "evaluation_results.txt"), "w", encoding="utf-8") as file:
    file.write("Phishing Email Detection Model Evaluation\n")
    file.write("========================================\n\n")
    file.write(f"Dataset mode: {'Sample' if USE_SAMPLE else 'Full dataset'}\n")
    file.write(f"Total records used: {len(pandas_df)}\n")
    file.write(f"Training records: {len(X_train)}\n")
    file.write(f"Testing records: {len(X_test)}\n\n")

    file.write("Evaluation Results\n")
    file.write("------------------\n")
    file.write(f"Accuracy : {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall   : {recall:.4f}\n")
    file.write(f"F1-score : {f1:.4f}\n")
    file.write(f"ROC-AUC  : {roc_auc:.4f}\n\n")

    file.write("Confusion Matrix\n")
    file.write("----------------\n")
    file.write(f"TN: {tn}\n")
    file.write(f"FP: {fp}\n")
    file.write(f"FN: {fn}\n")
    file.write(f"TP: {tp}\n\n")

    file.write("Top 10 Important Features\n")
    file.write("-------------------------\n")
    for _, row in feature_importance_df.head(10).iterrows():
        file.write(f"{row['feature']}: {row['importance']:.6f}\n")

print("Model saved to:", os.path.join(MODEL_FOLDER, "random_forest_model.pkl"))
print("Feature names saved to:", os.path.join(MODEL_FOLDER, "feature_names.pkl"))
print("Feature importance saved to:", os.path.join(MODEL_FOLDER, "feature_importance.csv"))
print("Evaluation results saved to:", os.path.join(MODEL_FOLDER, "evaluation_results.txt"))


# ============================================================
# 15. Stop Spark Session and Clean Temporary Files
# ============================================================
spark.catalog.clearCache()
spark.stop()

try:
    shutil.rmtree(SPARK_TEMP_FOLDER, ignore_errors=True)
except Exception:
    pass

print("\nTraining process completed successfully.")