// mongodb_nosql.js — Operasi Penyimpanan & Pembacaan Hasil Spark MLlib ALS ke MongoDB
const fs = require("fs");

db = db.getSiblingDB("bigdata_uas_movielens");

const rawJson = fs.readFileSync("/tmp/als_experiment_summary.json", "utf8");
const summary = JSON.parse(rawJson);

// Reset koleksi agar eksekusi ulang selalu bersih
db.ringkasan_eksperimen.drop();
db.rekomendasi_film.drop();

print("============================================================");
print("1. OPERASI PENYIMPANAN DATA KE MONGODB (CREATE / INSERT)");
print("============================================================");

const resRingkasan = db.ringkasan_eksperimen.insertOne({
  topik: "Sistem Rekomendasi Film",
  dataset: "ashraq/movielens_ratings",
  model: "ALS",
  sumber: "Spark MLlib",
  best_model: summary.best_model,
  hyperparameter_experiments: summary.hyperparameter_experiments,
  data_scale_experiments: summary.data_scale_experiments,
  created_at: new Date()
});
print("--- insertOne ke koleksi 'ringkasan_eksperimen' ---");
printjson(resRingkasan);

const docsRekomendasi = summary.sample_recommendations.map((item) => ({
  user_id: item.user_id,
  movie_id: item.movie_id,
  title: item.title,
  genres: item.genres,
  predicted_rating: item.predicted_rating,
  model: "ALS",
  sumber: "Spark MLlib"
}));

const resRekomendasi = db.rekomendasi_film.insertMany(docsRekomendasi);
print("\n--- insertMany ke koleksi 'rekomendasi_film' ---");
printjson({
  acknowledged: resRekomendasi.acknowledged,
  insertedCount: Object.keys(resRekomendasi.insertedIds).length
});

print("\n============================================================");
print("2. OPERASI PEMBACAAN DATA DARI MONGODB (READ / FIND)");
print("============================================================");

print("--- Daftar Koleksi & Jumlah Dokumen ---");
printjson({
  database: db.getName(),
  collections: db.getCollectionNames(),
  total_ringkasan: db.ringkasan_eksperimen.countDocuments(),
  total_rekomendasi: db.rekomendasi_film.countDocuments()
});

print("\n--- Pembacaan Ringkasan Model Terbaik (findOne) ---");
printjson(
  db.ringkasan_eksperimen.findOne(
    {},
    { _id: 0, topik: 1, model: 1, sumber: 1, best_model: 1 }
  )
);

print("\n--- Pembacaan Top-5 Rekomendasi untuk user_id = 1 (find) ---");
printjson(
  db.rekomendasi_film
    .find({ user_id: 1 }, { _id: 0 })
    .sort({ predicted_rating: -1 })
    .toArray()
);
