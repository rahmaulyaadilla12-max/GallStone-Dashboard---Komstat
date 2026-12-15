# 🩺 GallStat Lab

**Dashboard interaktif seleksi variabel regresi logistik biner dengan Genetic Algorithm (GA), Simulated Annealing (SA), dan Hybrid GA-SA.**

Pelengkap laporan EAS Komputasi Statistika (Intensif), Topik B. Logika analisis sama dengan notebook `final-gallstone-ksi-eas-1.ipynb`: dengan pengaturan bawaan (seed 42), dashboard menghasilkan angka yang sama dengan notebook dan laporan.

Studi kasus: prediksi penyakit batu empedu (dataset UCI Gallstone) dari data demografi, bioimpedansi, dan laboratorium.

## Isi Folder

```
dashboard/
├── app.py                 # tampilan dashboard (Streamlit)
├── core.py                # logika: preprocessing, fitness, GA, SA, Hybrid, evaluasi, uji Wald (sama dengan notebook)
├── requirements.txt       # daftar library
├── .streamlit/config.toml # tema warna
├── assets/                # logo dan ikon
└── data/
    ├── dataset-uci.xlsx   # dataset bawaan (UCI Gallstone)
    ├── notebook_results.json # hasil notebook: perbandingan, uji stabilitas, analisis sensitivitas
    └── contoh_upload.csv  # contoh file untuk mencoba fitur unggah data
```

## Cara Menjalankan (Lokal)

1. Pastikan Python 3.10+ sudah terpasang.
2. Buka terminal di folder `dashboard`, lalu pasang library:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi:
   ```bash
   streamlit run app.py
   ```
4. Browser akan terbuka otomatis di `http://localhost:8501`.

## Deploy Online (Gratis, Streamlit Community Cloud)

1. Unggah folder ini ke repository GitHub.
2. Buka https://share.streamlit.io, login dengan GitHub, lalu klik **New app**.
3. Pilih repository, branch, dan file utama `app.py`, lalu klik **Deploy**.

## Halaman Dashboard

| Kelompok | Halaman | Isi |
|---|---|---|
| Data | Beranda | Model akhir notebook (LR+GA, 6 variabel), ringkasan data, penjelasan GA, SA, Hybrid GA-SA, dan fitness |
| Data | Data dan preprocessing | Dataset bawaan atau **unggah CSV/XLSX**; sakelar aturan pembersihan; baris/variabel yang dibuang; VIF sebelum-sesudah; unduh data bersih |
| Data | Eksplorasi data | Sebaran per variabel, perbedaan antarkelas, korelasi, scatter dua variabel, statistik deskriptif |
| Pemodelan | Seleksi variabel | Panel pengaturan (fitness, λ, algoritma, seed, parameter GA/SA/Hybrid) di kiri; **animasi langsung** di kanan: kurva konvergensi, populasi atau suhu, pita kromosom |
| Pemodelan | Perbandingan model | Model rekomendasi (aturan CV-AUC), tabel metrik, grafik, ROC, confusion matrix, variabel terpilih, uji Wald dan odds ratio |
| Pemodelan | Analisis parameter | Hasil notebook (uji stabilitas 10 seed, uji Friedman, analisis sensitivitas 3 seed) dan **enam percobaan siap pakai**: dengan vs tanpa GA/SA, efek mutasi, crossover, ukuran populasi, suhu awal, laju pendinginan |
| Klinik | Kalkulator risiko | Input data pasien (nilai awal = median data latih) → peluang, meteran risiko, klasifikasi, faktor pendorong |

## Pengaturan Bawaan (sama dengan notebook)

- Data: 319 × 38 → 300 × 29 setelah preprocessing; dibagi 70:30 terstratifikasi (`random_state=42`), lalu distandardisasi dengan `StandardScaler` yang di-*fit* pada data latih.
- Fitness F1: rata-rata AUC `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` dikurangi (λ/p)·k dengan λ = 0,1 dan p = 29. Kromosom tanpa variabel diberi fitness 0. F2 (CV-akurasi) dan F3 (AIC) tersedia sebagai pembanding.
- GA: populasi 40, maks. 60 generasi, uniform crossover 0,8, mutasi bit-flip 1/p, turnamen 3, elitisme 1, berhenti bila 15 generasi tanpa perbaikan, peluang gen aktif awal 0,4.
- SA: T₀ = 0,05, α = 0,95, T_min = 10⁻⁴, 15 langkah per suhu (122 tingkat suhu), balik 1 bit per langkah, peluang gen aktif awal 0,4.
- Hybrid GA-SA (sekuensial): fase GA (populasi 30, maks. 40 generasi, stagnasi 12), lalu fase SA dari solusi terbaik GA (T₀ = 0,01, α = 0,93, seed + 1).
- Model rekomendasi: CV-AUC ≥ maksimum − 0,01, lalu yang variabelnya paling sedikit (data uji tidak dipakai).
- Hasil seed 42: LR+GA 6 variabel (CV-AUC 0,8810), LR+SA 9 variabel (0,8905), LR+GA+SA 7 variabel (0,8873); model rekomendasi LR+GA.
- Waktu per algoritma dengan pengaturan bawaan: sekitar 30 sampai 45 detik.

## Catatan Data Unggahan

- Variabel respon harus biner; kolom teks dengan ≤ 10 kategori diubah menjadi dummy; kolom ID/teks lain dibuang; baris dengan missing value dihapus; variabel biner dengan separasi dibuang (opsional).

> ⚠️ Dashboard ini untuk keperluan edukasi statistika, bukan alat diagnosis medis.
