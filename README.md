# Sentiment Analysis Terhadap Komentar Media Sosial YouTube Menggunakan Fine-Tuned IndoBERT

**Tugas Akhir / Skripsi**  
* **Nama:** Rahelita Pasaribu  
* **NIM:** 2308561113  

---

## Deskripsi Proyek

Repositori ini berisi implementasi sistem klasifikasi sentimen multi-kelas (**Negatif**, **Netral**, dan **Positif**) pada komentar media sosial YouTube berbahasa Indonesia menggunakan model Transformer **IndoBERT** yang telah di-*fine-tune* (*Fine-Tuned IndoBERT*).

Sistem mencakup seluruh tahapan penelitian mulai dari pengumpulan data (*scraping*), pelabelan terprogram berbasis konsensus (*Weak Supervision / Multi-Source Consensus*), prapemrosesan teks bahasa gaul/tidak baku, pelatihan dan validasi silang (*5-Fold Stratified Cross-Validation*), hingga aplikasi web interaktif berbasis **Flask** untuk inferensi tunggal maupun *batch* (CSV/Excel).

---

## Fitur Utama

1. **Dashboard Evaluasi & Statistik Dataset:**
   * Menampilkan ringkasan kurasi 10.000 data komentar seimbang (8.500 *Development Set* & 1.500 *Test Set*).
   * Visualisasi interaktif distribusi kelas dan perbandingan performa model (**IndoBERT-base** vs **IndoBERTweet**).
2. **Analisis Komentar Tunggal (*Single Prediction*):**
   * Mendukung masukan teks komentar beserta konteks video (judul video dan komentar induk untuk balasan) menggunakan skema *sentence-pair classification*.
   * Menampilkan hasil prediksi kelas sentimen, tingkat keyakinan (*confidence score*), distribusi probabilitas *Softmax*, serta pratinjau hasil *text preprocessing*.
3. **Analisis Batch (*Batch Prediction*):**
   * Mendukung unggah berkas `.csv` atau `.xlsx` (hingga 1.000 baris per proses) untuk klasifikasi massal dan ekspor hasil prediksi ke format `.csv`.

---

## Metodologi & Arsitektur Model

* **Prapemrosesan Teks (`utils/preprocessing.py`):**
  * Normalisasi karakter Unicode (`NFKC`) & pembersihan entitas HTML, tautan URL, serta karakter tak terlihat.
  * Konversi emoji menjadi deskripsi teks (`emoji.demojize`) dan reduksi karakter berulang.
  * Normalisasi kata tidak baku/singkatan menggunakan kamus alay eksternal (`kamusalay.csv` — 4.196 entri).
* **Arsitektur Klasifikasi (`IndoBERTSentimentModel`):**
  * Menggunakan *backbone* `indobenchmark/indobert-base-p1`.
  * **Weighted Layer Pooling** pada 4 *hidden layer* terakhir dikombinasikan dengan **Mean-Max Pooling** dan *Classification Head* (`Linear` $\rightarrow$ `GELU` $\rightarrow$ `Dropout` $\rightarrow$ `Linear`).
  * Dilatih menggunakan *AdamW* dengan *Layer-wise Learning Rate Decay* (`0.92`), *Cosine Annealing Schedule*, dan *Label Smoothing* (`0.05`).

---

## Ringkasan Hasil Evaluasi (Test Set — 1.500 Komentar)

| Model | OOF Accuracy (5-Fold) | OOF Macro F1 | Test Accuracy | Test Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| **IndoBERT-base (`indobert-base-p1`)** | **91,78%** | **0,9175** | **92,93%** | **0,9298** |
| IndoBERTweet (`indobertweet-base-uncased`) | 89,60% | 0,8956 | 90,47% | 0,9050 |

### Laporan Klasifikasi Per Kelas (IndoBERT-base)

| Kelas Sentimen | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Negatif** | 0.9756 | 0.9796 | 0.9776 | 489 |
| **Netral** | 0.9259 | 0.8902 | 0.9077 | 519 |
| **Positif** | 0.8882 | 0.9207 | 0.9042 | 492 |

---

## Struktur Direktori

```text
fluffy-broccoli/
├── app.py                      # Server utama aplikasi web Flask & API endpoint
├── requirements.txt            # Daftar dependensi Python
├── README.md                   # Dokumentasi proyek
├── app/
│   └── 1.label_app.py          # Aplikasi Streamlit untuk validasi pelabelan manual
├── data/
│   ├── processed/              # Dataset hasil kurasi (dev_8500.csv, test_1500.csv)
│   └── raw/                    # Dataset mentah & kamus normalisasi (kamusalay.csv)
├── model/
│   └── indobert_sentiment.pt   # Bobot model Fine-Tuned IndoBERT (via Git LFS)
├── results/                    # Logits, confusion matrix, dan metrik hasil 5-Fold CV
├── src/                        # Skrip pipeline penelitian (scraping, labeling, training, export)
├── templates/
│   └── index.html              # Antarmuka pengguna web (Tailwind CSS + Chart.js)
└── utils/
    ├── __init__.py
    ├── preprocessing.py        # Modul pembersihan teks & normalisasi slang
    └── predictor.py            # Modul pemuatan model & inferensi PyTorch
```

---

## Cara Instalasi & Menjalankan Aplikasi

### 1. Prasyarat
* Python 3.10 atau lebih baru
* Git & Git LFS (untuk mengunduh bobot model `.pt`)

### 2. Clone Repositori & Unduh Model
```bash
git clone https://github.com/rahelitapasaribu/fluffy-broccoli.git
cd fluffy-broccoli
git lfs install
git lfs pull
```

### 3. Buat Virtual Environment & Install Dependensi
```bash
python -m venv .venv

# Aktivasi di Windows (PowerShell):
.venv\Scripts\Activate.ps1

# Aktivasi di Linux/macOS:
source .venv/bin/activate

# Install library yang dibutuhkan:
pip install flask torch transformers pandas openpyxl emoji scikit-learn
```

### 4. Jalankan Server Flask
```bash
python app.py
```
Buka peramban (*browser*) dan akses alamat **`http://127.0.0.1:5000`**.