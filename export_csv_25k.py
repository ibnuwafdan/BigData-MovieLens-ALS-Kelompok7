import csv
from functools import reduce
from operator import and_
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.appName("ExportSample25kCSV").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

HDFS_BASE = "hdfs://namenode:9000/user/bigdata/movielens"
raw_train = spark.read.parquet(f"{HDFS_BASE}/train-00000-of-00001-8c8c7645a52d95e5.parquet")
raw_val = spark.read.parquet(f"{HDFS_BASE}/validation-00000-of-00001-609ec132d91847f9.parquet")

str_cols = ["imdbId", "tmdbId", "title", "genres", "posters"]
invalid_tokens = ["", "none", "null", "nan", "n/a", "(no genres listed)"]

def clean(df):
    conds = [F.col(c).isNotNull() & (~F.lower(F.trim(F.col(c))).isin(invalid_tokens)) for c in str_cols]
    num = (
        F.col("user_id").isNotNull() & (F.col("user_id") > 0) &
        F.col("movie_id").isNotNull() & (F.col("movie_id") > 0) &
        F.col("rating").isNotNull() & (~F.isnan("rating")) &
        (F.col("rating") >= 0.5) & (F.col("rating") <= 5.0)
    )
    return (
        df.filter(reduce(and_, conds) & num)
        .dropDuplicates(["user_id", "movie_id"])
        .withColumn("release_year", F.regexp_extract(F.col("title"), r"\((\d{4})\)", 1))
        .filter(F.col("release_year") != "")
    )

tr = clean(raw_train)
va = clean(raw_val)
active = tr.groupBy("user_id").count().filter(F.col("count") >= 5).select("user_id")
full_df = tr.join(active, "user_id").unionByName(va.join(active, "user_id"))

cols = ["user_id", "movie_id", "imdbId", "tmdbId", "rating", "title", "release_year", "genres", "posters"]
rows = full_df.select(*cols).limit(25000).collect()

out_file = "/tmp/sampel_data_bersih_25000.csv"
with open(out_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(cols)
    for r in rows:
        writer.writerow([r[c] for c in cols])

print(f"BERHASIL: {len(rows)} baris disimpan ke {out_file}")
spark.stop()
