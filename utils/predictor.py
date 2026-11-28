import os
import torch
import torch.nn as nn
import numpy as np
from transformers import AutoTokenizer, AutoModel
from utils.preprocessing import clean_text, format_context

class IndoBERTSentimentModel(nn.Module):
    def __init__(self, name="indobenchmark/indobert-base-p1", n_last=4, drop=0.2):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name, add_pooling_layer=False)
        H = self.enc.config.hidden_size
        self.nl = n_last
        self.lw = nn.Parameter(torch.zeros(n_last))
        self.norm = nn.LayerNorm(2 * H)
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(
            nn.Linear(2 * H, H),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(H, 3)
        )

    def forward(self, ids, att):
        hs = self.enc(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states[-self.nl:]
        w = torch.softmax(self.lw.float(), 0)
        x = sum(w[i] * hs[i].float() for i in range(self.nl))
        m = att.unsqueeze(-1).float()
        mean = (x * m).sum(1) / m.sum(1).clamp(min=1.0)
        mx = x.masked_fill(m == 0, -1e4).max(1).values
        z = self.norm(torch.cat([mean, mx], -1))
        return self.head(self.drop(z)).float()

class SentimentPredictor:
    def __init__(self, checkpoint_path="model/indobert_sentiment.pt"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.labels = ["Negatif", "Netral", "Positif"]
        self.max_len = 256
        self.model_name = "indobenchmark/indobert-base-p1"
        self.is_loaded = False

        if os.path.exists(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model_name = ckpt.get("model_name", self.model_name)
            self.labels = ckpt.get("labels", self.labels)
            self.max_len = ckpt.get("max_len", 256)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = IndoBERTSentimentModel(self.model_name)
            self.model.load_state_dict(ckpt["state_dict"])
            self.model.to(self.device)
            self.model.eval()
            self.is_loaded = True
        else:
            print(f"[PERINGATAN] File model {checkpoint_path} belum ditemukan!")

    @torch.no_grad()
    def predict_single(self, comment, video_title="", is_reply=False, parent_comment=""):
        cleaned = clean_text(comment)
        context = format_context(video_title, is_reply, parent_comment)

        if not self.is_loaded:
            raise RuntimeError("File model/indobert_sentiment.pt belum tersedia di folder model/.")

        enc = self.tokenizer(
            [cleaned],
            [context],
            truncation="only_second",
            max_length=self.max_len,
            padding=True,
            return_tensors="pt"
        )
        logits = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))

        return {
            "original_text": comment,
            "cleaned_text": cleaned,
            "context_used": context,
            "sentiment": self.labels[pred_idx],
            "confidence": round(float(probs[pred_idx]) * 100, 2),
            "probabilities": {
                "Negatif": round(float(probs[0]) * 100, 2),
                "Netral": round(float(probs[1]) * 100, 2),
                "Positif": round(float(probs[2]) * 100, 2),
            }
        }

    @torch.no_grad()
    def predict_batch(self, comments, video_titles=None, batch_size=32):
        if not self.is_loaded:
            raise RuntimeError("File model/indobert_sentiment.pt belum tersedia di folder model/.")

        n = len(comments)
        cleaned_list = [clean_text(c) for c in comments]
        if video_titles is None:
            context_list = ["Komentar Utama | Video: " for _ in range(n)]
        else:
            context_list = [format_context(t) for t in video_titles]

        all_probs = np.zeros((n, 3), dtype=np.float32)
        for i in range(0, n, batch_size):
            enc = self.tokenizer(
                cleaned_list[i:i+batch_size],
                context_list[i:i+batch_size],
                truncation="only_second",
                max_length=self.max_len,
                padding=True,
                return_tensors="pt"
            )
            logits = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
            all_probs[i:i+batch_size] = torch.softmax(logits, dim=-1).cpu().numpy()

        pred_indices = np.argmax(all_probs, axis=1)
        results = []
        for idx, p_idx in enumerate(pred_indices):
            results.append({
                "cleaned_text": cleaned_list[idx],
                "sentiment": self.labels[p_idx],
                "confidence": round(float(all_probs[idx, p_idx]) * 100, 2),
                "prob_negatif": round(float(all_probs[idx, 0]) * 100, 2),
                "prob_netral": round(float(all_probs[idx, 1]) * 100, 2),
                "prob_positif": round(float(all_probs[idx, 2]) * 100, 2),
            })
        return results