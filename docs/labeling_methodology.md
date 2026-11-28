# Metodologi Kurasi dan Pelabelan Dataset Sentimen Komentar YouTube

Dokumen ini merangkum prosedur penyaringan data, acuan konseptual, arsitektur pelabelan terprogram (*programmatic labeling*), serta mekanisme validasi kualitas dataset yang digunakan dalam penelitian klasifikasi sentimen berbasis *fine-tuning* IndoBERT.

---

## 1. Alur Kurasi dan Seleksi Data (`3.curate_10k.py` & `4.auto_label.py`)

Dataset mentah dikumpulkan melalui YouTube Data API (`comments_raw.csv` dan `playlist_videos.csv`), kemudian disaring secara bertahap untuk menghilangkan *noise* sebelum proses pelatihan model:

1. **Data Mentah (*Raw Data*):** `56.795` baris komentar mentah.
2. **Penyaringan Kualitas (*Quality Filtering*):** Penghapusan duplikat teks persis, spam promosi/judi *online* berbasis pola *regular expression*, komentar terlalu pendek (`< 3` kata) yang minim konteks semantik, komentar terlalu panjang (`> 120` kata), serta teks tanpa karakter alfabet. Tahap ini menyisakan **`49.361` kandidat komentar bersih**.
3. **Evaluasi Konsensus & *Balanced Sampling*:** Sebanyak `22.000` kandidat acak dievaluasi menggunakan skema *multi-source consensus*, lalu diseleksi secara seimbang (*balanced sampling*) berdasarkan tingkat kesepakatan dan *confidence score* tertinggi menjadi **`10.000` data final**:
   * **Negatif:** `3.334` komentar
   * **Netral:** `3.333` komentar
   * **Positif:** `3.333` komentar
4. **Pembagian Dataset (*Data Splitting*):**
   * **`dev_8500.csv` (`8.500` baris):** Digunakan untuk pelatihan dan validasi silang (*5-Fold Stratified Cross-Validation*).
   * **`test_1500.csv` (`1.500` baris):** Data uji terpisah (*hold-out test set*) untuk evaluasi akhir performa model.

---

## 2. Acuan Konseptual dan Pedoman Kelas Sentimen

Kategorisasi sentimen menggunakan skema klasifikasi tiga kelas standar dalam pemrosesan bahasa alami (*Natural Language Processing*) bahasa Indonesia yang merujuk pada korpus *benchmark* **IndoNLU SMSA** (Wilie dkk., 2020) dan kerangka analisis sentimen **Bing Liu (2012)**, dengan penyesuaian aturan untuk karakteristik komentar YouTube:

| Kelas | Definisi Operasional | Aturan Batas & Penanganan Kasus Khusus | Contoh Komentar |
| :--- | :--- | :--- | :--- |
| **Positif** | Komentar yang mengekspresikan pujian, dukungan, apresiasi, rasa syukur, doa kebaikan bagi kreator, atau pengalaman hiburan yang menyenangkan. | Dukungan yang diikuti kecaman keras atau hujatan terhadap pihak lain tidak dimasukkan ke kelas Positif, melainkan dikategorikan sebagai Negatif. | *"Makasih banyak penjelasannya sangat membantu, sehat dan sukses terus kontennya!"* |
| **Negatif** | Komentar yang memuat kritik, kemarahan, kekecewaan, kesedihan/duka mendalam, ejekan, sarkasme mencela, atau keluhan. | **Aturan Sentimen Campuran (*Mixed Sentiment*):** Ekspresi duka cita atau harapan keadilan atas tragedi yang disertai kecaman/kesedihan tetap dikategorikan sebagai Negatif. | *"Sedih banget ngikutin beritanya, semoga orang-orang yang jahat segera dapat karmanya."* |
| **Netral** | Pertanyaan murni (*information-seeking*), pernyataan faktual/kronologis tanpa muatan emosi, kutipan isi video, atau opini dua sisi yang berimbang. | **Aturan Pemisahan Konteks (*Context Separation*):** Topik atau judul video yang bernuansa negatif tidak otomatis membuat komentar bertanya atau informatif dilabeli Negatif. | *"Ini kejadiannya di menit ke berapa ya?"* / *"Judul lagu latarnya apa?"* |

---

## 3. Acuan Teknis: *Weak Supervision (Multi-Source Consensus)*

Untuk menghindari inkonsistensi pelabelan manual skala besar akibat kelelahan anotator (*annotator fatigue*), penelitian ini menerapkan pendekatan *weak supervision* (Ratner dkk., 2017) melalui pemungutan suara berbobot (*weighted voting*) dari tiga penilai independen:

1. **Penilai 1 — `w11wo/indonesian-roberta-base-sentiment-classifier` (Bobot `1.2`):**
   Model berbasis arsitektur RoBERTa yang telah di-*fine-tune* pada korpus ulasan dan teks bahasa Indonesia untuk menangkap konteks semantik dan struktur kalimat.
2. **Penilai 2 — `mdhugol/indonesia-bert-sentiment-classification` (Bobot `1.2`):**
   Model berbasis arsitektur IndoBERT yang dilatih pada dataset IndoNLU SMSA untuk memberikan pembanding representasi kontekstual pada teks bahasa Indonesia.
3. **Penilai 3 — *Rule-Based Lexicon & Emoji Voter* (Bobot `0.8`):**
   Modul deterministik berbasis leksikon kata kunci sentimen positif dan negatif bahasa Indonesia, deteksi indikator pertanyaan murni (`?`), serta pemetaan polaritas karakter emoji menggunakan pustaka `emoji`.

**Kriteria Seleksi Label Final:**
* Setiap komentar memperoleh skor agregat dari ketiga penilai.
* Sistem memprioritaskan komentar dengan kesepakatan mayoritas (**minimal 2 dari 3 penilai sepakat**, `n_agree >= 2`) dan mengurutkannya berdasarkan rata-rata *confidence score* model tertinggi sebelum diambil kuota seimbang per kelas (`97,8%` dari 10.000 data final memenuhi kesepakatan `n_agree >= 2`).

---

## 4. Acuan Validasi Kualitas (*Human-in-the-Loop Spot Check*)

Untuk memverifikasi bahwa hasil pelabelan terprogram selaras dengan persepsi manusia, dilakukan audit manual pada sampel data uji menggunakan antarmuka anotasi lokal (`app/1.label_app.py`) dengan berpedoman pada tabel definisi kelas di Bagian 2.

Tingkat keselarasan antara label otomatis (`label_programmatic`) dan penilaian manusia (`label_manual`) diukur secara kuantitatif menggunakan dua metrik:
* **Persentase Kesepakatan (*Percentage Agreement*):** Proporsi baris yang memiliki label identik antara sistem dan anotator manusia.
* **Koefisien Cohen's Kappa ($\kappa$):** Pengukuran reliabilitas antar-penilai (*inter-rater reliability*) yang memperhitungkan faktor kebetulan (*chance agreement*), dengan interpretasi mengacu pada skala **Landis & Koch (1977)**:
  * `0,41 – 0,60`: Kesepakatan moderat (*Moderate agreement*)
  * `0,61 – 0,80`: Kesepakatan substansial (*Substantial agreement*)
  * `0,81 – 1,00`: Kesepakatan hampir sempurna (*Almost perfect agreement*)

---

## 5. Daftar Pustaka Acuan Metodologi

* **Landis, J. R., & Koch, G. G. (1977).** The measurement of observer agreement for categorical data. *Biometrics*, 33(1), 159–174.
* **Liu, B. (2012).** *Sentiment Analysis and Opinion Mining*. Morgan & Claypool Publishers.
* **Ratner, A., Bach, S. H., Ehrenberg, H., Fries, J., Wu, S., & Ré, C. (2017).** Snorkel: Rapid training data creation with weak supervision. *Proceedings of the VLDB Endowment*, 11(3), 269–282.
* **Wilie, B., Vincentio, K., Winata, G. I., Cahyawijaya, S., Li, X., Lim, Z. Y., ... & Purwarianti, A. (2020).** IndoNLU: Benchmark and resources for evaluating Indonesian natural language understanding. *Proceedings of the 1st Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics and the 10th International Joint Conference on Natural Language Processing (AACL-IJCNLP)*, 843–857.