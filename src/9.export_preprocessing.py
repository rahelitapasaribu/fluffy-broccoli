"""
Mengekspor hasil text preprocessing lengkap (NFKC, demojize, reduksi huruf,
dan normalisasi slang) untuk seluruh dataset CSV di folder data/processed/
ke folder baru data/preprocessed_output/ tanpa mengubah file asli.
"""

import os
import glob
import sys
import pandas as pd

# Memastikan root proyek terbaca saat skrip dijalankan dari folder mana saja
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.preprocessing import clean_text

IN_DIR = "data/processed"
OUT_DIR = "data/preprocessed_output"
os.makedirs(OUT_DIR, exist_ok=True)

csv_files = sorted(glob.glob(os.path.join(IN_DIR, "*.csv")))
if not csv_files:
    raise FileNotFoundError(f"Tidak ada file .csv ditemukan di {IN_DIR}")

for path in csv_files:
    filename = os.path.basename(path)
    df = pd.read_csv(path)

    # Prioritaskan comment_original agar sesuai dengan alur pada 5.train_cv.py
    text_col = "comment_original" if "comment_original" in df.columns else "clean_text"
    if text_col not in df.columns:
        print(f"[LEWATI] {filename}: kolom teks tidak ditemukan.")
        continue

    df["preprocessed_text"] = df[text_col].fillna("").map(clean_text)

    out_path = os.path.join(OUT_DIR, filename)
    df.to_csv(out_path, index=False)
    print(f"[SELESAI] {filename} ({len(df):,} baris) -&gt; {out_path}")

