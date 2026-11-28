import os
import re
import html
import unicodedata
import emoji
import pandas as pd

SAFE_TWO_LETTER = {"yg", "dg", "ga", "gk", "tp", "jd", "lg", "sm", "sy", "dr", "kr", "bl"}
KEEP_AS_IS = {"wkwk", "wkwkwk", "haha", "hehe", "huhu", "anjir", "njir"}

def load_slang_dict(csv_path="data/raw/kamusalay.csv"):
    if not os.path.exists(csv_path):
        csv_path = "data/kamusalay.csv"
    if not os.path.exists(csv_path):
        return {}
    df_slang = pd.read_csv(csv_path).dropna()
    slang_col, formal_col = df_slang.columns[0], df_slang.columns[1]
    slang_map = {}
    for raw, norm in zip(df_slang[slang_col], df_slang[formal_col]):
        k = str(raw).strip().lower()
        v = str(norm).strip().lower()
        if not k or not v or k in KEEP_AS_IS:
            continue
        if len(k) <= 2 and k not in SAFE_TWO_LETTER:
            continue
        slang_map[k] = v
    return slang_map

SLANG_MAP = load_slang_dict()

def normalize_token(tok):
    if not SLANG_MAP:
        return tok
    match = re.match(r"^([^\w]*)([a-zA-Z]+)([^\w]*)$", tok)
    if not match:
        return tok
    prefix, core, suffix = match.groups()
    replaced = SLANG_MAP.get(core.lower(), core)
    return f"{prefix}{replaced}{suffix}"

def clean_text(x):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    x = unicodedata.normalize("NFKC", html.unescape(str(x)))
    x = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", x)
    x = re.sub(r"https?://\S+|www\.\S+", " ", x, flags=re.I)
    x = re.sub(r"</?[a-zA-Z][^>]*>", " ", x)
    x = emoji.demojize(x, delimiters=(" ", " "))
    x = re.sub(r"([a-zA-Z0-9])_([a-zA-Z0-9])", r"\1 \2", x)
    x = re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", x)
    tokens = [normalize_token(t) for t in x.split()]
    return re.sub(r"\s+", " ", " ".join(tokens)).strip()

def format_context(video_title="", is_reply=False, parent_comment=""):
    title = clean_text(video_title)
    pt_ = clean_text(parent_comment)[:140]
    if pt_:
        return f"Balasan terhadap: {pt_} | Video: {title}"
    if is_reply:
        return f"Balasan | Video: {title}"
    return f"Komentar Utama | Video: {title}"