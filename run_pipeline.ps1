$ErrorActionPreference = "Continue"

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$OutputDir = Join-Path $ProjectDir "output"

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

Write-Host "=== 1. Mengecek Docker Daemon ===" -ForegroundColor Cyan
docker info | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Docker daemon tidak aktif" }

Write-Host "=== 2. Menyalakan Container Hadoop (HDFS) & Apache Spark ===" -ForegroundColor Cyan
docker start namenode datanode1 datanode2 spark-master spark-worker1 | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Gagal menyalakan container Hadoop/Spark" }

Write-Host "Menunggu HDFS siap dan keluar dari safe mode..." -ForegroundColor Yellow
$ready = $false
for ($i = 0; $i -lt 30; $i++) {
    $status = (docker exec namenode /opt/hadoop/bin/hdfs dfsadmin -safemode get 2>&1) | Out-String
    if ($LASTEXITCODE -eq 0 -and ($status -match "Safe mode is OFF")) {
        $ready = $true
        Write-Host "HDFS siap! ($($status.Trim()))" -ForegroundColor Green
        break
    }
    Start-Sleep -Seconds 3
}
if (-not $ready) {
    Write-Host "Mencoba keluar dari safe mode secara eksplisit..." -ForegroundColor Yellow
    docker exec namenode /opt/hadoop/bin/hdfs dfsadmin -safemode leave
    if ($LASTEXITCODE -ne 0) { throw "HDFS gagal keluar dari safe mode" }
}

Write-Host "=== 3. Mengunggah Dataset Parquet ke HDFS ===" -ForegroundColor Cyan
$TrainFile = "train-00000-of-00001-8c8c7645a52d95e5.parquet"
$ValFile = "validation-00000-of-00001-609ec132d91847f9.parquet"

docker exec namenode /opt/hadoop/bin/hdfs dfs -mkdir -p /user/bigdata/movielens
if ($LASTEXITCODE -ne 0) { throw "Gagal membuat direktori HDFS" }

docker exec namenode /opt/hadoop/bin/hdfs dfs -test -e "/user/bigdata/movielens/$TrainFile"
if ($LASTEXITCODE -ne 0) {
    docker cp (Join-Path $ProjectDir $TrainFile) "namenode:/tmp/$TrainFile"
    if ($LASTEXITCODE -ne 0) { throw "Gagal menyalin $TrainFile ke container namenode" }
    docker exec namenode /opt/hadoop/bin/hdfs dfs -put -f "/tmp/$TrainFile" /user/bigdata/movielens/
    if ($LASTEXITCODE -ne 0) { throw "Gagal mengunggah $TrainFile ke HDFS" }
}

docker exec namenode /opt/hadoop/bin/hdfs dfs -test -e "/user/bigdata/movielens/$ValFile"
if ($LASTEXITCODE -ne 0) {
    docker cp (Join-Path $ProjectDir $ValFile) "namenode:/tmp/$ValFile"
    if ($LASTEXITCODE -ne 0) { throw "Gagal menyalin $ValFile ke container namenode" }
    docker exec namenode /opt/hadoop/bin/hdfs dfs -put -f "/tmp/$ValFile" /user/bigdata/movielens/
    if ($LASTEXITCODE -ne 0) { throw "Gagal mengunggah $ValFile ke HDFS" }
}

Write-Host "`n--- Bukti Penyimpanan HDFS (untuk Screenshot) ---" -ForegroundColor Green
$HdfsEvidence = docker exec namenode /opt/hadoop/bin/hdfs dfs -ls -h /user/bigdata/movielens
if ($LASTEXITCODE -ne 0) { throw "Gagal memverifikasi file di HDFS" }
$HdfsEvidence | Tee-Object -FilePath (Join-Path $OutputDir "hdfs_evidence.txt")

Write-Host "`n=== 4. Menjalankan Spark Job (movielens_als-v3.py) ===" -ForegroundColor Cyan
docker cp (Join-Path $ProjectDir "movielens_als-v3.py") "spark-master:/tmp/movielens_als-v3.py"
if ($LASTEXITCODE -ne 0) { throw "Gagal menyalin movielens_als-v3.py ke spark-master" }

docker exec spark-master bash -c "set -o pipefail; mkdir -p /tmp/movielens_output && /opt/spark/bin/spark-submit --master spark://spark-master:7077 --conf spark.cores.max=2 --conf spark.executor.cores=2 --executor-memory 1536m /tmp/movielens_als-v3.py | tee /tmp/movielens_output/spark_output.txt"
if ($LASTEXITCODE -ne 0) { throw "Spark job gagal" }

docker cp "spark-master:/tmp/movielens_output/spark_output.txt" (Join-Path $OutputDir "spark_output.txt")
docker cp "spark-master:/tmp/movielens_output/als_experiment_summary.json" (Join-Path $OutputDir "als_experiment_summary.json")
if ($LASTEXITCODE -ne 0) { throw "Gagal menyalin als_experiment_summary.json" }

Write-Host "`n=== 5. Menyimpan & Membaca Ringkasan/Rekomendasi ke MongoDB (NoSQL) ===" -ForegroundColor Cyan
docker start mongodb-praktikum | Out-Null
docker cp (Join-Path $OutputDir "als_experiment_summary.json") "mongodb-praktikum:/tmp/als_experiment_summary.json"
docker cp (Join-Path $ProjectDir "mongodb_nosql.js") "mongodb-praktikum:/tmp/mongodb_nosql.js"
docker exec mongodb-praktikum mongosh --quiet /tmp/mongodb_nosql.js | Tee-Object -FilePath (Join-Path $OutputDir "mongodb_evidence.txt")

Write-Host "`n=== SELESAI ===" -ForegroundColor Green
Write-Host "Output tersimpan di folder: $OutputDir"
