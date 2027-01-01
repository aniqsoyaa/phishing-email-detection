import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, trim, lower

from feature_extraction import add_feature_columns, FEATURE_COLUMNS


# ============================================================
# 1. Start Spark Session
# ============================================================
spark = SparkSession.builder \
    .appName("Test Feature Extraction") \
    .getOrCreate()


# ============================================================
# 2. Load Dataset
# ============================================================
df = spark.read \
    .option("header", True) \
    .option("inferSchema", True) \
    .option("multiLine", True) \
    .option("quote", '"') \
    .option("escape", '"') \
    .csv("dataset/AVN_Basic.csv")


# ============================================================
# 3. Clean Dataset
# ============================================================
df = df.withColumn("label", col("label").cast("int"))
df = df.filter(col("label").isin([0, 1]))

df = df.filter(
    col("body").isNotNull() &
    (trim(col("body")) != "") &
    ~lower(trim(col("body"))).isin("nan", "none", "null")
)

df = df.dropDuplicates(["body"])

print("\nCleaned dataset records:", df.count())

print("\nCleaned label distribution:")
df.groupBy("label").count().orderBy("label").show()


# ============================================================
# 4. Add Feature Columns
# ============================================================
feature_df = add_feature_columns(df)

print("\nFeature columns generated:")
print(FEATURE_COLUMNS)

print("\nFeature dataset preview:")
feature_df.select(["label"] + FEATURE_COLUMNS).show(10, truncate=False)

print("\nFeature dataset schema:")
feature_df.select(["label"] + FEATURE_COLUMNS).printSchema()


# ============================================================
# 5. Stop Spark Session
# ============================================================
spark.stop()

print("\nFeature extraction test completed successfully.")