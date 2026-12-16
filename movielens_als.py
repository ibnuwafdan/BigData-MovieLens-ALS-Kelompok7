import csv
from functools import reduce
import json
from operator import and_
import os
import sys
import time

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.functions import (
    avg,
    col,
    count,
    countDistinct,
    desc,
    explode,
    max as spark_max,
    min as spark_min,
    round as spark_round,
    row_number,
    stddev,
    sum as spark_sum,
    when,
)

HDFS_BASE_DIR = "hdfs://namenode:9000/user/bigdata/movielens"
TRAIN_PATH = f"{HDFS_BASE_DIR}/train-00000-of-00001-8c8c7645a52d95e5.parquet"
VAL_PATH = f"{HDFS_BASE_DIR}/validation-00000-of-00001-609ec132d91847f9.parquet"
OUTPUT_LOCAL_DIR = "/tmp/movielens_output"

# 5 kolom inti yang dipilih sesuai cakupan penelitian (mengabaikan imdbId, tmdbId, posters)
SELECTED_COLS = ["user_id", "movie_id", "rating", "title", "genres"]


def print_section(title: str) -> None:
    """Mencetak pembatas bagian pada output terminal."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def inspect_missing_values(train_sel, val_sel) -> None:
    """Memeriksa jumlah nilai kosong (NULL) pada 5 kolom terpilih dalam satu tabel."""
    print("\n--- Pemeriksaan Nilai Kosong (NULL) Awal pada 5 Kolom Terpilih ---")
    cols = train_sel.columns
    null_train = train_sel.select(
        F.lit("Train").alias("dataset"),
        *[spark_sum(when(col(c).isNull(), 1).otherwise(0)).alias(c) for c in cols],
    )
    null_val = val_sel.select(
        F.lit("Validation").alias("dataset"),
        *[spark_sum(when(col(c).isNull(), 1).otherwise(0)).alias(c) for c in cols],
    )
    null_total = train_sel.unionByName(val_sel).select(
        F.lit("Total").alias("dataset"),
        *[spark_sum(when(col(c).isNull(), 1).otherwise(0)).alias(c) for c in cols],
    )
    null_train.unionByName(null_val).unionByName(null_total).show(truncate=False)


def filter_complete_rows(df):
    """Memastikan seluruh 5 kolom terpilih terisi lengkap tanpa NULL, spasi kosong, atau placeholder."""
    str_cols = ["title", "genres"]
    invalid_tokens = ["", "none", "null", "nan", "n/a", "(no genres listed)"]

    str_conditions = [
        F.col(c).isNotNull() & (~F.lower(F.trim(F.col(c))).isin(invalid_tokens))
        for c in str_cols
    ]

    num_condition = (
        F.col("user_id").isNotNull()
        & (F.col("user_id") > 0)
        & F.col("movie_id").isNotNull()
        & (F.col("movie_id") > 0)
        & F.col("rating").isNotNull()
        & (~F.isnan("rating"))
        & (F.col("rating") >= 0.5)
        & (F.col("rating") <= 5.0)
    )

    return (
        df.filter(reduce(and_, str_conditions) & num_condition)
        .withColumn("user_id", F.col("user_id").cast("int"))
        .withColumn("movie_id", F.col("movie_id").cast("int"))
        .withColumn("rating", F.col("rating").cast("double"))
    )


def add_and_validate_features(df):
    """Mengekstrak tahun rilis dan memecah genre, serta memastikan tahun rilis valid."""
    return (
        df.withColumn("release_year", F.regexp_extract(F.col("title"), r"\((\d{4})\)", 1))
        .withColumn("genre_list", F.split(F.col("genres"), r"\|"))
        .filter(F.col("release_year") != "")
    )


def run_exploratory_analyses(spark: SparkSession, df) -> None:
    """Menjalankan empat analisis eksploratif menggunakan Spark SQL dan DataFrame API."""
    print_section("[TAHAP 4] ANALISIS DATA (SPARK SQL & DATAFRAME API)")
    df.createOrReplaceTempView("ratings_view")

    # Analisis 1: Statistik Deskriptif & Distribusi Rating (Spark SQL)
    print("\n--- Analisis 1: Statistik Deskriptif Rating ---")
    df.select(
        count("*").alias("total_ratings"),
        countDistinct("user_id").alias("unique_users"),
        countDistinct("movie_id").alias("unique_movies"),
        spark_round(avg("rating"), 4).alias("avg_rating"),
        spark_round(stddev("rating"), 4).alias("stddev_rating"),
        spark_min("rating").alias("min_rating"),
        spark_max("rating").alias("max_rating"),
    ).show(truncate=False)

    print("--- Distribusi Skor Rating (Spark SQL) ---")
    spark.sql(
        """
        SELECT
            rating,
            COUNT(*) AS jumlah_rating,
            ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS persentase
        FROM ratings_view
        GROUP BY rating
        ORDER BY rating ASC
        """
    ).show(20, truncate=False)

    # Analisis 2: Top 10 Film Terpopuler & Rating Tertinggi (min 100 ulasan)
    print("\n--- Analisis 2A: Top 10 Film dengan Jumlah Rating Terbanyak ---")
    spark.sql(
        """
        SELECT
            movie_id,
            title,
            COUNT(*) AS jumlah_rating,
            ROUND(AVG(rating), 3) AS rata_rata_rating
        FROM ratings_view
        GROUP BY movie_id, title
        ORDER BY jumlah_rating DESC
        LIMIT 10
        """
    ).show(truncate=False)

    print("--- Analisis 2B: Top 10 Film Rating Tertinggi (Minimal 100 Ulasan) ---")
    spark.sql(
        """
        SELECT
            movie_id,
            title,
            COUNT(*) AS jumlah_rating,
            ROUND(AVG(rating), 3) AS rata_rata_rating
        FROM ratings_view
        GROUP BY movie_id, title
        HAVING COUNT(*) >= 100
        ORDER BY rata_rata_rating DESC, jumlah_rating DESC
        LIMIT 10
        """
    ).show(truncate=False)

    # Analisis 3: Analisis Popularitas & Rating per Genre (DataFrame API)
    print("\n--- Analisis 3: Distribusi dan Rata-Rata Rating per Genre ---")
    genre_df = (
        df.withColumn("genre", explode(col("genre_list")))
        .filter((col("genre").isNotNull()) & (col("genre") != "(no genres listed)"))
        .groupBy("genre")
        .agg(
            count("*").alias("jumlah_rating"),
            countDistinct("movie_id").alias("jumlah_film"),
            spark_round(avg("rating"), 3).alias("rata_rata_rating"),
        )
        .orderBy(desc("jumlah_rating"))
    )
    genre_df.show(25, truncate=False)

    # Analisis 4: Aktivitas Pengguna (Spark SQL)
    print("\n--- Analisis 4: Top 10 Pengguna Paling Aktif ---")
    spark.sql(
        """
        SELECT
            user_id,
            COUNT(*) AS jumlah_film_dirating,
            ROUND(AVG(rating), 3) AS rata_rata_rating_diberikan,
            MIN(rating) AS rating_min,
            MAX(rating) AS rating_max
        FROM ratings_view
        GROUP BY user_id
        ORDER BY jumlah_film_dirating DESC
        LIMIT 10
        """
    ).show(truncate=False)


def train_and_evaluate_als(train_df, val_df, rank: int, max_iter: int, reg_param: float):
    """Melatih model ALS dan mengevaluasi RMSE, MAE, serta R2 (R-Squared) pada data validasi."""
    als = ALS(
        userCol="user_id",
        itemCol="movie_id",
        ratingCol="rating",
        rank=rank,
        maxIter=max_iter,
        regParam=reg_param,
        coldStartStrategy="drop",
        nonnegative=True,
        seed=42,
    )

    t0 = time.time()
    model = als.fit(train_df)
    train_time = time.time() - t0

    t1 = time.time()
    predictions = model.transform(val_df)
    rmse_eval = RegressionEvaluator(
        metricName="rmse", labelCol="rating", predictionCol="prediction"
    )
    mae_eval = RegressionEvaluator(
        metricName="mae", labelCol="rating", predictionCol="prediction"
    )
    r2_eval = RegressionEvaluator(
        metricName="r2", labelCol="rating", predictionCol="prediction"
    )
    rmse = rmse_eval.evaluate(predictions)
    mae = mae_eval.evaluate(predictions)
    r2 = r2_eval.evaluate(predictions)
    eval_time = time.time() - t1

    return model, {
        "rank": rank,
        "maxIter": max_iter,
        "regParam": reg_param,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "train_seconds": round(train_time, 2),
        "eval_seconds": round(eval_time, 2),
    }


def main() -> None:
    sys.stdout.reconfigure(line_buffering=True)
    print_section("PROYEK AKHIR BIG DATA: SISTEM REKOMENDASI FILM (HDFS + SPARK + ALS)")

    spark = (
        SparkSession.builder.appName("MovieLensALSRecommendation")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    # ==========================================================
    # TAHAP 1 & 2: Membaca Dataset Mentah dari HDFS
    # ==========================================================
    print_section("[TAHAP 1 & 2] MEMBACA DATASET PARQUET DARI HDFS")
    print(f"Train Path      : {TRAIN_PATH}")
    print(f"Validation Path : {VAL_PATH}")

    raw_train = spark.read.parquet(TRAIN_PATH)
    raw_val = spark.read.parquet(VAL_PATH)

    print("\n--- Skema Dataset Mentah (8 Kolom Asli) ---")
    raw_train.printSchema()

    raw_train_count = raw_train.count()
    raw_val_count = raw_val.count()
    total_raw = raw_train_count + raw_val_count
    print(f"Jumlah baris mentah (train)      : {raw_train_count:,}")
    print(f"Jumlah baris mentah (validation) : {raw_val_count:,}")
    print(f"Total baris mentah               : {total_raw:,}")

    # ==========================================================
    # TAHAP 3: Seleksi 5 Kolom Inti & Pembersihan Kualitas Data
    # ==========================================================
    print_section("[TAHAP 3] SELEKSI 5 KOLOM INTI & PEMBERSIHAN DATA")
    print("Kolom dipilih  : user_id, movie_id, rating, title, genres (5 kolom)")
    print("Kolom dibuang  : imdbId, tmdbId, posters (metadata eksternal tidak dipakai)")

    train_sel = raw_train.select(*SELECTED_COLS)
    val_sel = raw_val.select(*SELECTED_COLS)

    inspect_missing_values(train_sel, val_sel)

    # Langkah 1: Filter kelengkapan isi pada seluruh 5 kolom terpilih
    train_step1 = filter_complete_rows(train_sel)
    val_step1 = filter_complete_rows(val_sel)
    step1_count = train_step1.count() + val_step1.count()

    # Langkah 2: Hapus duplikat interaksi (user_id, movie_id)
    train_step2 = train_step1.dropDuplicates(["user_id", "movie_id"])
    val_step2 = val_step1.dropDuplicates(["user_id", "movie_id"])
    step2_count = train_step2.count() + val_step2.count()

    # Langkah 3: Ekstrak tahun rilis & pastikan tahun rilis (YYYY) terisi lengkap
    train_step3 = add_and_validate_features(train_step2)
    val_step3 = add_and_validate_features(val_step2)
    step3_count = train_step3.count() + val_step3.count()

    # Langkah 4: Filter pengguna aktif (minimal 5 rating di data train) untuk mengurangi sparsity
    active_users = (
        train_step3.groupBy("user_id")
        .agg(F.count("*").alias("user_rating_count"))
        .filter(F.col("user_rating_count") >= 5)
        .select("user_id")
    )

    train_df = train_step3.join(active_users, on="user_id", how="inner").cache()
    val_df = val_step3.join(active_users, on="user_id", how="inner").cache()
    full_df = train_df.unionByName(val_df)

    clean_train_count = train_df.count()
    clean_val_count = val_df.count()
    total_clean = clean_train_count + clean_val_count

    summary_rows = [
        (1, "Total data mentah (5 kolom terpilih)", int(total_raw), 0, 100.0),
        (
            2,
            "Lolos kelengkapan 5 kolom (tanpa kosong)",
            int(step1_count),
            int(-(total_raw - step1_count)),
            round(step1_count * 100.0 / total_raw, 2),
        ),
        (
            3,
            "Lolos deduplikasi (user_id, movie_id)",
            int(step2_count),
            int(-(step1_count - step2_count)),
            round(step2_count * 100.0 / total_raw, 2),
        ),
        (
            4,
            "Lolos kelengkapan tahun rilis judul",
            int(step3_count),
            int(-(step2_count - step3_count)),
            round(step3_count * 100.0 / total_raw, 2),
        ),
        (
            5,
            "Lolos filter user aktif (>= 5 rating)",
            int(total_clean),
            int(-(step3_count - total_clean)),
            round(total_clean * 100.0 / total_raw, 2),
        ),
    ]
    summary_df = spark.createDataFrame(
        summary_rows,
        ["no", "tahap_penyaringan", "jumlah_baris", "baris_dipangkas", "retensi_persen"],
    )
    print("\n--- Ringkasan Penyaringan Kualitas Data (5 Kolom Inti) ---")
    summary_df.show(truncate=False)
    print(f"Rincian akhir: Train = {clean_train_count:,} | Validation = {clean_val_count:,}")

    print("\n--- Sampel 20 Baris Data Bersih (5 Kolom Inti + Tahun Rilis) ---")
    full_df.select(
        "user_id", "movie_id", "rating", "title", "release_year", "genres"
    ).show(20, truncate=35)

    # Ekspor 25.000 baris sampel data bersih lengkap (5 kolom inti + release_year) ke CSV
    os.makedirs(OUTPUT_LOCAL_DIR, exist_ok=True)
    csv_cols = ["user_id", "movie_id", "rating", "title", "release_year", "genres"]
    sample_rows = full_df.select(*csv_cols).limit(25000).collect()
    sample_csv_path = os.path.join(OUTPUT_LOCAL_DIR, "sampel_data_bersih_25000.csv")
    with open(sample_csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(csv_cols)
        for row in sample_rows:
            writer.writerow([row[c] for c in csv_cols])
    print(f"Sampel {len(sample_rows):,} baris lengkap (6 kolom) diekspor ke: {sample_csv_path}")

    # ==========================================================
    # TAHAP 4: Analisis Data dengan Spark SQL & DataFrame API
    # ==========================================================
    run_exploratory_analyses(spark, full_df)

    # Simpan metadata film bersih sebelum cache DataFrame besar dilepas
    movies_meta = full_df.select("movie_id", "title", "genres").dropDuplicates(["movie_id"]).cache()

    # ==========================================================
    # TAHAP 5: Machine Learning (Spark MLlib ALS) & Eksperimen
    # ==========================================================
    print_section("[TAHAP 5A] EKSPERIMEN HYPERPARAMETER ALS (SPARK MLLIB)")
    train_als = train_df.select("user_id", "movie_id", "rating").coalesce(4).cache()
    val_als = val_df.select("user_id", "movie_id", "rating").coalesce(4).cache()

    # Bebaskan cache DataFrame lebar agar penggunaan memori tetap ringan
    train_df.unpersist()
    val_df.unpersist()

    param_grid = [
        {"rank": 10, "max_iter": 10, "reg_param": 0.1},
        {"rank": 20, "max_iter": 10, "reg_param": 0.1},
        {"rank": 20, "max_iter": 15, "reg_param": 0.05},
    ]

    tuning_results = []
    best_model = None
    best_metrics = None

    for cfg in param_grid:
        model, metrics = train_and_evaluate_als(
            train_als,
            val_als,
            rank=cfg["rank"],
            max_iter=cfg["max_iter"],
            reg_param=cfg["reg_param"],
        )
        tuning_results.append(metrics)
        print(
            f"Config rank={cfg['rank']}, maxIter={cfg['max_iter']}, regParam={cfg['reg_param']} "
            f"-> RMSE={metrics['rmse']}, MAE={metrics['mae']}, R2={metrics['r2']}, "
            f"TrainTime={metrics['train_seconds']}s"
        )
        if best_metrics is None or metrics["rmse"] < best_metrics["rmse"]:
            best_metrics = metrics
            best_model = model

    print(
        f"\nModel Terbaik: rank={best_metrics['rank']}, maxIter={best_metrics['maxIter']}, "
        f"regParam={best_metrics['regParam']} "
        f"(RMSE={best_metrics['rmse']}, MAE={best_metrics['mae']}, R2={best_metrics['r2']})"
    )

    # ==========================================================
    # TAHAP 5B: Eksperimen Skala Data (25%, 50%, 100%)
    # ==========================================================
    print_section("[TAHAP 5B] EKSPERIMEN SKALA DATA")
    scale_results = []
    for frac in [0.25, 0.50, 1.0]:
        sub_train = (
            train_als
            if frac == 1.0
            else train_als.sample(withReplacement=False, fraction=frac, seed=42)
        )
        sub_count = sub_train.count()
        _, s_metrics = train_and_evaluate_als(
            sub_train,
            val_als,
            rank=best_metrics["rank"],
            max_iter=best_metrics["maxIter"],
            reg_param=best_metrics["regParam"],
        )
        s_metrics["fraction"] = f"{int(frac * 100)}%"
        s_metrics["train_rows"] = sub_count
        scale_results.append(s_metrics)
        print(
            f"Skala {s_metrics['fraction']} ({sub_count:,} baris) "
            f"-> RMSE={s_metrics['rmse']}, MAE={s_metrics['mae']}, R2={s_metrics['r2']}, "
            f"TrainTime={s_metrics['train_seconds']}s"
        )

    # ==========================================================
    # TAHAP 6: Menghasilkan Top-5 Rekomendasi Film per Pengguna
    # ==========================================================
    print_section("[TAHAP 6] CONTOH HASIL TOP-5 REKOMENDASI FILM")
    sample_users = train_als.select("user_id").distinct().orderBy("user_id").limit(5)
    already_watched = (
        train_als.join(sample_users, on="user_id", how="inner")
        .select("user_id", "movie_id")
        .unionByName(
            val_als.join(sample_users, on="user_id", how="inner").select("user_id", "movie_id")
        )
    )

    candidates = sample_users.crossJoin(movies_meta.select("movie_id")).join(
        already_watched, on=["user_id", "movie_id"], how="left_anti"
    )
    preds = best_model.transform(candidates).filter(col("prediction").isNotNull())
    win = Window.partitionBy("user_id").orderBy(desc("prediction"))
    exploded_recs = (
        preds.withColumn("rank", row_number().over(win))
        .filter(col("rank") <= 5)
        .withColumn("predicted_rating", spark_round(col("prediction").cast("double"), 3))
        .join(movies_meta, on="movie_id", how="left")
        .select("user_id", "movie_id", "title", "genres", "predicted_rating")
        .orderBy("user_id", desc("predicted_rating"))
        .cache()
    )
    exploded_recs.show(25, truncate=False)
    rec_rows = [row.asDict() for row in exploded_recs.collect()]

    exploded_recs.unpersist()
    movies_meta.unpersist()
    train_als.unpersist()
    val_als.unpersist()

    # Simpan ringkasan eksperimen & rekomendasi ke file JSON lokal untuk dokumentasi
    summary = {
        "dataset_summary": {
            "selected_columns": SELECTED_COLS,
            "dropped_columns": ["imdbId", "tmdbId", "posters"],
            "raw_total_rows": total_raw,
            "clean_total_rows": total_clean,
            "clean_train_rows": clean_train_count,
            "clean_val_rows": clean_val_count,
            "removed_rows": total_raw - total_clean,
        },
        "best_model": best_metrics,
        "hyperparameter_experiments": tuning_results,
        "data_scale_experiments": scale_results,
        "sample_recommendations": rec_rows,
    }
    summary_path = os.path.join(OUTPUT_LOCAL_DIR, "als_experiment_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nRingkasan eksperimen & rekomendasi disimpan ke: {summary_path}")

    spark.stop()
    print_section("PROSES SELESAI")


if __name__ == "__main__":
    main()
