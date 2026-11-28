""" 1. Membaca ~50.000 komentar mentah (comments_raw.csv) & judul video (playlist_videos.csv).
2. Membuang spam/iklan judol, duplikat teks, komentar terlalu pendek (<3 kata),
dan komentar terlalu panjang (>120 kata).
3. Mengambil tepat 10.000 komentar bersih secara proporsional per video.
4. Membagi 10.000 data menjadi 3 file siap pakai:
  - test_to_label_1500.csv (1.500 data uji emas - wajib validasi manual)
  - train_seed_1500.csv    (1.500 data latih awal - wajib validasi manual)
  - dev_pool_7000.csv      (7.000 sisa data latih - diproses lewat active learning)
"""
import os, re, html, unicodedata
import pandas as pd

RAW_COMMENTS = "data/raw/comments_raw.csv"
RAW_VIDEOS = "data/raw/playlist_videos.csv"
OUT_DIR = "data/processed"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(RAW_COMMENTS)
print(f"Total baris mentah: {len(df):,}")

# Gabungkan judul video jika kolom video_title belum ada di comments_raw.csv
if "video_title" not in df.columns and os.path.exists(RAW_VIDEOS) and "video_id" in df.columns:
    vids = pd.read_csv(RAW_VIDEOS)[["video_id", "title"]].drop_duplicates("video_id").rename(columns={"title": "video_title"})
    df = df.merge(vids, on="video_id", how="left")
elif "video_title" not in df.columns:
    df["video_title"] = ""

text_col = "comment" if "comment" in df.columns else [c for c in df.columns if "comment" in c or "text" in c][0]

def clean_for_filter(x):
    if pd.isna(x): return ""
    x = unicodedata.normalize("NFKC", html.unescape(str(x)))
    x = re.sub(r"https?://\S+|www\.\S+", " ", x)
    return re.sub(r"\s+", " ", x).strip()

df["clean_text"] = df[text_col].map(clean_for_filter)
df["word_count"] = df["clean_text"].str.split().str.len()

# 1. Filter kualitas komentar sebelum pemilihan 10.000 data
JUDOL_PAT = r"\b(slot|gacor|maxwin|scatter|jp|jackpot|wd|depo|deposit|togel|zeus|pragmatic|rtp|situs|link\s*bio|cek\s*profil|gampang\s*menang)\b"
is_judol = df["clean_text"].str.contains(JUDOL_PAT, case=False, regex=True)
is_dup = df.duplicated(subset=["clean_text"])
is_short = df["word_count"] < 3          # buang komentar 1-2 kata tanpa konteks
is_too_long = df["word_count"] > 120     # buang copas spam panjang
has_letters = df["clean_text"].str.contains(r"[a-zA-Z]{2,}", regex=True)

pool = df[~is_judol & ~is_dup & ~is_short & ~is_too_long & has_letters].copy()
print(f"Kandidat bersih setelah filter ketat: {len(pool):,} baris")

if len(pool) < 10000:
    raise ValueError(f"Kandidat bersih kurang dari 10.000 ({len(pool)}). Longgarkan filter word_count.")

# 2. Sampling proporsional per video agar topik merata dan tidak didominasi 1 video viral
if "video_id" in pool.columns:
    sample_10k = (
        pool.sample(frac=1.0, random_state=42)
        .groupby("video_id", group_keys=False)
        .apply(lambda g: g.head(max(1, int(round(len(g) / len(pool) * 10500)))))
        .sample(n=10000, random_state=42)
        .reset_index(drop=True)
    )
else:
    sample_10k = pool.sample(n=10000, random_state=42).reset_index(drop=True)

# 3. Sertakan teks komentar induk (parent) jika komentar berupa balasan
pmap = dict(zip(df["comment_id"].astype(str), df["clean_text"].str.slice(0, 160))) if "comment_id" in df.columns else {}
if "parent_id" in sample_10k.columns:
    sample_10k["parent_comment"] = sample_10k["parent_id"].astype(str).map(pmap).fillna("")
else:
    sample_10k["parent_comment"] = ""

keep_cols = [c for c in ["comment_id", "video_id", "video_title", "is_reply", "parent_comment", text_col, "clean_text"] if c in sample_10k.columns]
sample_10k = sample_10k[keep_cols].rename(columns={text_col: "comment_original"})
sample_10k["label_manual"] = ""

# 4. Bagi menjadi 1.500 Test + 1.500 Seed Train + 7.000 Dev Pool
shuffled = sample_10k.sample(frac=1.0, random_state=2026).reset_index(drop=True)
shuffled.iloc[:1500].to_csv(f"{OUT_DIR}/test_to_label_1500.csv", index=False)
shuffled.iloc[1500:3000].to_csv(f"{OUT_DIR}/train_seed_1500.csv", index=False)
shuffled.iloc[3000:].to_csv(f"{OUT_DIR}/dev_pool_7000.csv", index=False)

print("\nBerhasil membuat 3 file dataset baru:")
print(f"- {OUT_DIR}/test_to_label_1500.csv (1.500 baris)")
print(f"- {OUT_DIR}/train_seed_1500.csv    (1.500 baris)")
print(f"- {OUT_DIR}/dev_pool_7000.csv      (7.000 baris)")