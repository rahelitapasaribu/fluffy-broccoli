import numpy as np
import pandas as pd

test_df = pd.read_csv("data/processed/test_1500.csv")
label_map = {0: "Negatif", 1: "Netral", 2: "Positif"}

logits_base = np.load("results/indobert_base/test_logits.npy")
probs_base = np.exp(logits_base) / np.exp(logits_base).sum(axis=1, keepdims=True)
test_df["pred_indobert_base"] = [label_map[i] for i in logits_base.argmax(axis=1)]
test_df["conf_indobert_base"] = probs_base.max(axis=1).round(4)

logits_tweet = np.load("results/indobertweet/test_logits.npy")
test_df["pred_indobertweet"] = [label_map[i] for i in logits_tweet.argmax(axis=1)]

# Sinkronkan 100% dengan evaluasi di 5.train_cv.py (kolom label_programmatic)
test_df.to_csv("results/semua_prediksi_test_1500.csv", index=False)
salah_df = test_df[test_df["label_programmatic"].str.strip() != test_df["pred_indobert_base"]]
salah_df.to_csv("results/error_analysis_indobert_base.csv", index=False)

print(f"Total salah prediksi IndoBERT-base: {len(salah_df)} dari 1.500 data ({len(salah_df)/15:.2f}%)")