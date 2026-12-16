import os, json, math, random, unicodedata, html, re, emoji
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, get_cosine_schedule_with_warmup

SEED = 2026
MODEL_NAME = "indobenchmark/indobert-base-p1"
LABELS = ["Negatif", "Netral", "Positif"]
L2I = {l: i for i, l in enumerate(LABELS)}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = DEV == "cuda"

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

# 1. Load Kamus Alay & Fungsi Preprocessing Persis Seperti Training
SAFE_TWO_LETTER = {"yg", "dg", "ga", "gk", "tp", "jd", "lg", "sm", "sy", "dr", "kr", "bl"}
KEEP_AS_IS = {"wkwk", "wkwkwk", "haha", "hehe", "huhu", "anjir", "njir"}

def load_slang_dict(csv_path="data/raw/kamusalay.csv"):
    if not os.path.exists(csv_path): return {}
    df_slang = pd.read_csv(csv_path).dropna()
    slang_map = {}
    for raw, norm in zip(df_slang[df_slang.columns[0]], df_slang[df_slang.columns[1]]):
        k, v = str(raw).strip().lower(), str(norm).strip().lower()
        if not k or not v or k in KEEP_AS_IS or (len(k) <= 2 and k not in SAFE_TWO_LETTER): continue
        slang_map[k] = v
    return slang_map

SLANG_MAP = load_slang_dict()

def normalize_token(tok):
    m = re.match(r"^([^\w]*)([a-zA-Z]+)([^\w]*)$", tok)
    if not m: return tok
    pre, core, suf = m.groups()
    return f"{pre}{SLANG_MAP.get(core.lower(), core)}{suf}"

def clean_text(x):
    if pd.isna(x): return ""
    x = unicodedata.normalize("NFKC", html.unescape(str(x)))
    x = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", x)
    x = re.sub(r"https?://\S+|www\.\S+", " ", x, flags=re.I)
    x = re.sub(r"</?[a-zA-Z][^>]*>", " ", x)
    x = emoji.demojize(x, delimiters=(" ", " "))
    x = re.sub(r"([a-zA-Z0-9])_([a-zA-Z0-9])", r"\1 \2", x)
    x = re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", x)
    return re.sub(r"\s+", " ", " ".join(normalize_token(t) for t in x.split())).strip()

def ctx(r):
    title = clean_text(r.get("video_title", ""))
    pt_ = clean_text(r.get("parent_comment", ""))[:140]
    if pt_: return f"Balasan terhadap: {pt_} | Video: {title}"
    if str(r.get("is_reply", False)).lower() == "true": return f"Balasan | Video: {title}"
    return f"Komentar Utama | Video: {title}"

# 2. Arsitektur Model Persis Seperti 5.train_cv.py
class IndoBERTSentimentModel(nn.Module):
    def __init__(self, name=MODEL_NAME, n_last=4, drop=0.2):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name, add_pooling_layer=False)
        H = self.enc.config.hidden_size
        self.nl = n_last
        self.lw = nn.Parameter(torch.zeros(n_last))
        self.norm = nn.LayerNorm(2 * H)
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.Linear(2 * H, H), nn.GELU(), nn.Dropout(drop), nn.Linear(H, 3))

    def forward(self, ids, att):
        hs = self.enc(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states[-self.nl:]
        w = torch.softmax(self.lw.float(), 0)
        x = sum(w[i] * hs[i].float() for i in range(self.nl))
        m = att.unsqueeze(-1).float()
        mean = (x * m).sum(1) / m.sum(1).clamp(min=1.0)
        mx = x.masked_fill(m == 0, -1e4).max(1).values
        z = self.norm(torch.cat([mean, mx], -1))
        return self.head(self.drop(z)).float()

# 3. Latih pada Seluruh dev_8500 & Simpan ke /kaggle/working/indobert_sentiment.pt
dev = pd.read_csv("data/processed/dev_8500.csv")
y = dev["label_programmatic"].map(L2I).values.astype(int)
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
PAD = tok.pad_token_id

T = dev["comment_original"].fillna("").map(clean_text).tolist()
C = [ctx(r) for r in dev.to_dict("records")]
seqs = tok(T, C, truncation="only_second", max_length=256)["input_ids"]

model = IndoBERTSentimentModel(MODEL_NAME).to(DEV)

def param_groups(model, enc_lr=3e-5, head_lr=1.2e-4, layer_decay=0.92, wd=0.03):
    nl = model.enc.config.num_hidden_layers
    groups = {}
    nd = ("bias", "LayerNorm.weight", "LayerNorm.bias", "norm.weight")
    for n, q in model.named_parameters():
        if not q.requires_grad:
            continue
        if n.startswith("enc."):
            if ".encoder.layer." in n:
                d = int(n.split(".encoder.layer.")[1].split(".")[0])
                sc = layer_decay ** (nl - 1 - d)
            elif "embeddings" in n:
                sc = layer_decay ** nl
            else:
                sc = 1.0
            lr = enc_lr * sc
        else:
            lr = head_lr
        w = 0.0 if any(k in n for k in nd) else wd
        groups.setdefault((lr, w), []).append(q)
    return [dict(params=v, lr=k[0], weight_decay=k[1]) for k, v in groups.items()]

opt = torch.optim.AdamW(param_groups(model), betas=(0.9, 0.98), eps=1e-6)

bs = 32
spe = math.ceil(len(seqs) / bs)
total_steps = int(spe * 3.5) # Optimal epoch dari hasil CV (3.48)
sch = get_cosine_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
scaler = torch.amp.GradScaler(DEV, enabled=USE_AMP)

step = 0
for ep in range(4):
    model.train()
    perm = np.random.permutation(len(seqs))
    for i in range(0, len(perm), bs):
        if step >= total_steps: break
        idx = perm[i:i+bs]
        m = max(len(seqs[j]) for j in idx)
        ids = torch.full((len(idx), m), PAD, dtype=torch.long)
        att = torch.zeros((len(idx), m), dtype=torch.long)
        for r, j in enumerate(idx):
            ids[r, :len(seqs[j])] = torch.tensor(seqs[j])
            att[r, :len(seqs[j])] = 1
        with torch.autocast(device_type=DEV, dtype=torch.float16, enabled=USE_AMP):
            lg = model(ids.to(DEV), att.to(DEV))
        loss = F.cross_entropy(lg.float(), torch.tensor(y[idx]).to(DEV), label_smoothing=0.05)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sch.step()
        step += 1
    print(f"Epoch {ep+1} selesai (step {step}/{total_steps})")

out_path = "/kaggle/working/indobert_sentiment.pt"
torch.save({
    "model_name": MODEL_NAME,
    "labels": LABELS,
    "max_len": 256,
    "state_dict": model.cpu().state_dict()
}, out_path)
print(f"Berhasil! File model siap didownload di: {out_path} ({os.path.getsize(out_path)/(1024*1024):.1f} MB)")
