"""
Pelabelan sentimen terprogram (Weak Supervision / Multi-Source Consensus)
menggunakan kombinasi dua model klasifikasi sentimen Indonesia dan aturan leksikon-emoji,
lalu menyeleksi 10.000 data dengan kesepakatan tertinggi secara seimbang.
"""
import os
import re
import html
import unicodedata
import emoji
import torch
import numpy as np
import pandas as pd
from transformers import pipeline

RAW_COMMENTS = "data/raw/comments_raw.csv"
RAW_VIDEOS = "data/raw/playlist_videos.csv"
OUT_DIR = "data/processed"
os.makedirs(OUT_DIR, exist_ok=True)

CANDIDATE_LIMIT = 22000
TARGET_TOTAL = 10000

POS_WORDS = {
    "bagus", "keren", "mantap", "hebat", "suka", "cinta", "sayang", "terbaik",
    "lucu", "ngakak", "seru", "semangat", "sukses", "sehat", "bahagia", "bangga",
    "salut", "setuju", "bermanfaat", "membantu", "edukatif", "inspiratif", "indah",
    "cantik", "ganteng", "ramah", "jujur", "amanah", "berkah", "alhamdulillah",
    "terima kasih", "makasih", "thanks", "love", "good", "best", "nice", "proud"
}

NEG_WORDS = {
    "jelek", "buruk", "parah", "benci", "muak", "jijik", "sampah", "bodoh",
    "goblok", "tolol", "idiot", "anjing", "bangsat", "babi", "tai", "sialan",
    "kecewa", "sedih", "kasihan", "miris", "prihatin", "menyesal", "hancur",
    "rusak", "gagal", "bohong", "hoax", "penipu", "munafik", "sombong", "egois",
    "jahat", "kejam", "dzalim", "zalim", "fitnah", "nyesel", "malu", "ribet",
    "mahal", "lemot", "error", "susah", "sulit", "capek", "lelah", "stres"
}

POS_EMOJI = {"smiling", "grinning", "heart", "thumbs_up", "clap", "fire", "star", "pray", "laugh", "joy"}
NEG_EMOJI = {"angry", "rage", "crying", "sob", "sad", "broken_heart", "thumbs_down", "face_vomiting", "weary", "pensive"}

def clean_text(x):
    if pd.isna(x):
        return ""
    x = unicodedata.normalize("NFKC", html.unescape(str(x)))
    x = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", x)
    x = re.sub(r"https?://\S+|www\.\S+", " ", x, flags=re.I)
    x = re.sub(r"</?[a-zA-Z][^>]*>", " ", x)
    return re.sub(r"\s+", " ", x).strip()

def lexicon_voter(text):
    demojized = emoji.demojize(text.lower(), delimiters=(" ", " "))
    tokens = set(re.findall(r"[a-z_]+", demojized))

    pos_score = len(tokens & POS_WORDS)
    neg_score = len(tokens & NEG_WORDS)

    for tok in tokens:
        if any(k in tok for k in POS_EMOJI):
            pos_score += 1
        if any(k in tok for k in NEG_EMOJI):
            neg_score += 1

    if "?" in text and pos_score == 0 and neg_score == 0:
        return "Netral", 0.75
    if pos_score > neg_score:
        return "Positif", min(0.65 + 0.1 * (pos_score - neg_score), 0.95)
    if neg_score > pos_score:
        return "Negatif", min(0.65 + 0.1 * (neg_score - pos_score), 0.95)
    return "Netral", 0.65

def normalize_pred_label(raw_lbl):
    s = str(raw_lbl).lower()
    if any(k in s for k in ["pos", "label_0"]):
        return "Positif"
    if any(k in s for k in ["neu", "net", "label_1"]):
        return "Netral"
    return "Negatif"

def main():
    df = pd.read_csv(RAW_COMMENTS)
    if "video_title" not in df.columns and os.path.exists(RAW_VIDEOS) and "video_id" in df.columns:
        vids = pd.read_csv(RAW_VIDEOS)[["video_id", "title"]].drop_duplicates("video_id").rename(columns={"title": "video_title"})
        df = df.merge(vids, on="video_id", how="left")
    elif "video_title" not in df.columns:
        df["video_title"] = ""

    text_col = "comment" if "comment" in df.columns else [c for c in df.columns if "comment" in c or "text" in c][0]
    df["clean_text"] = df[text_col].map(clean_text)
    df["word_count"] = df["clean_text"].str.split().str.len()

    judol_pat = r"\b(?:slot|gacor|maxwin|scatter|jp|jackpot|wd|depo|deposit|togel|zeus|pragmatic|rtp|situs|link\s*bio|cek\s*profil|gampang\s*menang)\b"
    is_judol = df["clean_text"].str.contains(judol_pat, case=False, regex=True)
    is_dup = df.duplicated(subset=["clean_text"])
    is_short = df["word_count"] < 3
    is_long = df["word_count"] > 120
    has_letters = df["clean_text"].str.contains(r"[a-zA-Z]{2,}", regex=True)

    pool = df[~is_judol & ~is_dup & ~is_short & ~is_long & has_letters].copy()
    pool = pool.sample(n=min(CANDIDATE_LIMIT, len(pool)), random_state=2026).reset_index(drop=True)
    print(f"Memproses pelabelan terprogram pada {len(pool):,} kandidat komentar bersih...")

    device = 0 if torch.cuda.is_available() else -1
    batch_size = 64 if device == 0 else 16
    print(f"Perangkat aktif: {'GPU' if device == 0 else 'CPU'} (batch_size={batch_size})")

    pipe_roberta = pipeline(
        "sentiment-analysis",
        model="w11wo/indonesian-roberta-base-sentiment-classifier",
        tokenizer="w11wo/indonesian-roberta-base-sentiment-classifier",
        device=device,
        truncation=True,
        max_length=128,
    )
    pipe_bert = pipeline(
        "sentiment-analysis",
        model="mdhugol/indonesia-bert-sentiment-classification",
        tokenizer="mdhugol/indonesia-bert-sentiment-classification",
        device=device,
        truncation=True,
        max_length=128,
    )

    texts = pool["clean_text"].tolist()
    res_rob = pipe_roberta(texts, batch_size=batch_size)
    res_brt = pipe_bert(texts, batch_size=batch_size)

    labels_final = []
    agreement_scores = []

    for txt, r1, r2 in zip(texts, res_rob, res_brt):
        l1, c1 = normalize_pred_label(r1["label"]), float(r1["score"])
        l2, c2 = normalize_pred_label(r2["label"]), float(r2["score"])
        l3, c3 = lexicon_voter(txt)

        votes = {}
        for lbl, conf in [(l1, c1 * 1.2), (l2, c2 * 1.2), (l3, c3 * 0.8)]:
            votes[lbl] = votes.get(lbl, 0.0) + conf

        best_lbl = max(votes, key=votes.get)
        n_agree = sum(1 for x in [l1, l2, l3] if x == best_lbl)
        mean_conf = (c1 + c2) / 2.0

        labels_final.append(best_lbl)
        agreement_scores.append((n_agree, mean_conf))

    pool["label_programmatic"] = labels_final
    pool["n_agree"] = [x[0] for x in agreement_scores]
    pool["model_conf"] = [x[1] for x in agreement_scores]

    # Prioritaskan komentar dengan kesepakatan minimal 2 dari 3 voter dan confidence tinggi
    high_conf = pool[pool["n_agree"] >= 2].sort_values(by=["n_agree", "model_conf"], ascending=[False, False])
    print("\nDistribusi kandidat konsensus tinggi (n_agree >= 2):")
    print(high_conf["label_programmatic"].value_counts())

    # Ambil seimbang ~3.334 per kelas hingga total 10.000 data
    quotas = {"Negatif": 3334, "Netral": 3333, "Positif": 3333}
    selected = []
    for lbl, q in quotas.items():
        sub = high_conf[high_conf["label_programmatic"] == lbl].head(q)
        if len(sub) < q:
            extra = pool[(pool["label_programmatic"] == lbl) & (~pool.index.isin(sub.index))].head(q - len(sub))
            sub = pd.concat([sub, extra])
        selected.append(sub)

    dataset_10k = pd.concat(selected, ignore_index=True).sample(frac=1.0, random_state=2026).reset_index(drop=True)

    pmap = dict(zip(df["comment_id"].astype(str), df["clean_text"].str.slice(0, 160))) if "comment_id" in df.columns else {}
    dataset_10k["parent_comment"] = dataset_10k["parent_id"].astype(str).map(pmap).fillna("") if "parent_id" in dataset_10k.columns else ""

    keep_cols = [c for c in ["comment_id", "video_id", "video_title", "is_reply", "parent_comment", text_col, "clean_text", "label_programmatic", "n_agree", "model_conf"] if c in dataset_10k.columns]
    dataset_10k = dataset_10k[keep_cols].rename(columns={text_col: "comment_original"})
    dataset_10k["label_manual"] = ""

    # Bagi menjadi 8.500 Dev (Train+Val) dan 1.500 Test
    dev_8500 = dataset_10k.iloc[:8500].copy()
    test_1500 = dataset_10k.iloc[8500:].copy()

    dataset_10k.to_csv(f"{OUT_DIR}/dataset_10k_programmatic.csv", index=False)
    dev_8500.to_csv(f"{OUT_DIR}/dev_8500.csv", index=False)
    test_1500.to_csv(f"{OUT_DIR}/test_1500.csv", index=False)

    print("\nSelesai! Dataset 10.000 baris tersimpan:")
    print(f"- {OUT_DIR}/dataset_10k_programmatic.csv (10.000 baris)")
    print(f"- {OUT_DIR}/dev_8500.csv                  (8.500 baris)")
    print(f"- {OUT_DIR}/test_1500.csv                 (1.500 baris)")
    print("\nDistribusi label final 10k:")
    print(dataset_10k["label_programmatic"].value_counts())

if __name__ == "__main__":
    main()