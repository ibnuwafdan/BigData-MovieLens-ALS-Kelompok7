# Sistem Rekomendasi Film Skala Besar (HDFS + Apache Spark MLlib ALS + MongoDB)

Proyek Akhir Mata Kuliah **Big Data** — Program Studi S1 Informatika, Fakultas Teknik, Universitas Negeri Surabaya.

## Anggota Kelompok 7
- Ahmad Hasbi Muzaky
- Muhammad Ibnu Wafdan
- Randika Arief Fadillah
- Muhammad Hasan Apini Maulana
- Muhammad Ilham Jazuli

## Deskripsi Singkat
Pipeline *end-to-end* untuk sistem rekomendasi film berbasis *Collaborative Filtering* menggunakan **Alternating Least Squares (ALS)** pada dataset **`ashraq/movielens_ratings`** (~990.425 baris interaksi rating).

**Arsitektur:**
`Dataset Parquet (Hugging Face) → Hadoop HDFS → Apache Spark (Preprocessing & 4 Analisis Spark SQL/DataFrame) → Spark MLlib (ALS + Eksperimen Skala Data) → MongoDB (NoSQL)`

## Daftar Kode Program
| Berkas | Fungsi |
| :--- | :--- |
| `movielens_als.py` | Program utama PySpark: baca Parquet dari HDFS, seleksi 5 kolom inti & 4 tahap pembersihan data, 4 analisis Spark SQL/DataFrame API, tuning & uji skala ALS (`RMSE`, `MAE`, `R²`), serta Top-5 rekomendasi. |
| `mongodb_nosql.js` | Skrip `mongosh` untuk menyimpan ringkasan eksperimen (`insertOne`) dan daftar Top-5 rekomendasi (`insertMany`) ke database `bigdata_uas_movielens`, serta membaca kembali data (`findOne` & `find`). |
| `export_csv_25k.py` | Skrip utilitas untuk mengekspor 25.000 baris sampel data bersih ke CSV. |
| `docker-compose.spark.yml` | Konfigurasi klaster Apache Spark 3.5.6 (*Standalone Mode*). |
| `run_pipeline.ps1` | Skrip otomasi PowerShell untuk menyalakan cluster, unggah dataset ke HDFS, menjalankan `spark-submit`, dan menyinkronkan ke MongoDB. |

## Sumber Dataset
- **Dataset:** [`ashraq/movielens_ratings`](https://huggingface.co/datasets/ashraq/movielens_ratings) (berbasis MovieLens — GroupLens Research untuk riset & pendidikan non-komersial).
- Unduh berkas `train-00000-of-00001-8c8c7645a52d95e5.parquet` dan `validation-00000-of-00001-609ec132d91847f9.parquet` ke direktori proyek sebelum menjalankan pipeline.

## Cara Menjalankan
1. Pastikan **Docker Desktop** berjalan dan container Hadoop (`namenode`, `datanode1`, `datanode2`), Spark (`spark-master`, `spark-worker1`), serta MongoDB (`mongodb-praktikum`) tersedia.
2. Jalankan di PowerShell:
   ```powershell
   .\run_pipeline.ps1
   ```
