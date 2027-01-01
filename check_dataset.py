from pyspark.sql import SparkSession
from pyspark.sql.functions import col, trim, lower, lit


# ============================================================
# 1. Start Spark Session
# ============================================================
spark = SparkSession.builder \
    .appName("Check AVN Dataset") \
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
# 3. Basic Dataset Information
# ============================================================
print("\n==============================")
print("DATASET BASIC INFORMATION")
print("==============================")

print("\nDataset schema:")
df.printSchema()

print("\nColumn names:")
print(df.columns)

print("\nTotal records:", df.count())

print("\nFirst 5 records:")
df.show(5, truncate=80)


# ============================================================
# 4. Label Distribution
# ============================================================
print("\n==============================")
print("LABEL DISTRIBUTION")
print("==============================")

df.groupBy("label").count().orderBy("label").show()


# ============================================================
# 5. Missing Value Checking
#    This checks NULL, empty string, 'nan', 'none', and 'null'
# ============================================================
print("\n==============================")
print("MISSING VALUE CHECKING")
print("==============================")

columns_to_check = ["subject", "receiver", "sender", "label", "body", "urls", "date"]

for column_name in columns_to_check:
    if column_name in df.columns:
        null_count = df.filter(col(column_name).isNull()).count()

        empty_count = df.filter(
            col(column_name).isNotNull() &
            (trim(col(column_name).cast("string")) == "")
        ).count()

        text_null_count = df.filter(
            lower(trim(col(column_name).cast("string"))).isin("nan", "none", "null")
        ).count()

        total_problem_count = df.filter(
            col(column_name).isNull() |
            (trim(col(column_name).cast("string")) == "") |
            lower(trim(col(column_name).cast("string"))).isin("nan", "none", "null")
        ).count()

        print(f"\nColumn: {column_name}")
        print("Null records:", null_count)
        print("Empty records:", empty_count)
        print("Text NaN/None/Null records:", text_null_count)
        print("Total problematic records:", total_problem_count)


# ============================================================
# 6. Specific Body Checking
# ============================================================
print("\n==============================")
print("BODY COLUMN CHECKING")
print("==============================")

null_body = df.filter(col("body").isNull()).count()

empty_body = df.filter(
    col("body").isNotNull() &
    (trim(col("body")) == "")
).count()

text_null_body = df.filter(
    lower(trim(col("body"))).isin("nan", "none", "null")
).count()

total_problem_body = df.filter(
    col("body").isNull() |
    (trim(col("body")) == "") |
    lower(trim(col("body"))).isin("nan", "none", "null")
).count()

print("Null body records:", null_body)
print("Empty body records:", empty_body)
print("NaN/None/Null text body records:", text_null_body)
print("Total problematic body records:", total_problem_body)


# ============================================================
# 7. Duplicate Checking
# ============================================================
print("\n==============================")
print("DUPLICATE CHECKING")
print("==============================")

total_records = df.count()

full_duplicate_count = total_records - df.dropDuplicates().count()
duplicate_body_count = total_records - df.dropDuplicates(["body"]).count()

print("Full duplicate rows:", full_duplicate_count)
print("Duplicate email body records:", duplicate_body_count)


# ============================================================
# 8. URL Indicator Checking in Body
# ============================================================
print("\n==============================")
print("URL INDICATOR CHECKING")
print("==============================")

http_count = df.filter(col("body").contains("http://")).count()
https_count = df.filter(col("body").contains("https://")).count()
www_count = df.filter(col("body").contains("www.")).count()

print("Rows containing http:// :", http_count)
print("Rows containing https://:", https_count)
print("Rows containing www.    :", www_count)


# ============================================================
# 9. Cleaned Dataset Preview
# ============================================================
print("\n==============================")
print("CLEANED DATASET PREVIEW")
print("==============================")

df = df.withColumn("label", col("label").cast("int"))
cleaned_df = df.filter(col("label").isin([0, 1]))

cleaned_df = cleaned_df.filter(
    col("body").isNotNull() &
    (trim(col("body")) != "") &
    ~lower(trim(col("body"))).isin("nan", "none", "null")
)

cleaned_df = cleaned_df.dropDuplicates(["body"])

print("Cleaned records:", cleaned_df.count())

print("\nCleaned label distribution:")
cleaned_df.groupBy("label").count().orderBy("label").show()


# ============================================================
# 10. Stop Spark Session
# ============================================================
spark.stop()

print("\nDataset checking completed successfully.")