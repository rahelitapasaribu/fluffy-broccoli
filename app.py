import pandas as pd
from flask import Flask, render_template, request, jsonify
from utils.predictor import SentimentPredictor

app = Flask(__name__)
predictor = SentimentPredictor("model/indobert_sentiment.pt")

EVALUATION_DATA = {
    "dataset": {
        "total": 10000,
        "dev": 8500,
        "test": 1500,
        "distribution": {"Negatif": 3334, "Netral": 3333, "Positif": 3333}
    },
    "models": {
        "indobert_base": {
            "name": "IndoBERT-base (indobenchmark/indobert-base-p1)",
            "oof_acc": 91.78,
            "oof_f1": 91.75,
            "test_acc": 92.93,
            "test_f1": 92.98,
            "per_class_f1": {"Negatif": 97.76, "Netral": 90.77, "Positif": 90.42},
            "report": [
                {"label": "Negatif", "precision": 0.9756, "recall": 0.9796, "f1": 0.9776, "support": 489},
                {"label": "Netral", "precision": 0.9259, "recall": 0.8902, "f1": 0.9077, "support": 519},
                {"label": "Positif", "precision": 0.8882, "recall": 0.9207, "f1": 0.9042, "support": 492},
            ]
        },
        "indobertweet": {
            "name": "IndoBERTweet (indolem/indobertweet-base-uncased)",
            "oof_acc": 89.60,
            "oof_f1": 89.56,
            "test_acc": 90.47,
            "test_f1": 90.50,
            "per_class_f1": {"Negatif": 94.81, "Netral": 89.13, "Positif": 87.56},
            "report": [
                {"label": "Negatif", "precision": 0.9433, "recall": 0.9530, "f1": 0.9481, "support": 489},
                {"label": "Netral", "precision": 0.9148, "recall": 0.8690, "f1": 0.8913, "support": 519},
                {"label": "Positif", "precision": 0.8577, "recall": 0.8943, "f1": 0.8756, "support": 492},
            ]
        }
    }
}

@app.route("/")
def index():
    return render_template("index.html", eval_data=EVALUATION_DATA, model_ready=predictor.is_loaded)

@app.route("/api/predict-single", methods=["POST"])
def api_predict_single():
    try:
        data = request.get_json()
        comment = data.get("comment", "").strip()
        if not comment:
            return jsonify({"error": "Teks komentar tidak boleh kosong."}), 400

        res = predictor.predict_single(
            comment=comment,
            video_title=data.get("video_title", ""),
            is_reply=bool(data.get("is_reply", False)),
            parent_comment=data.get("parent_comment", "")
        )
        return jsonify(res)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/predict-batch", methods=["POST"])
def api_predict_batch():
    try:
        if "file" not in request.files:
            return jsonify({"error": "File tidak ditemukan."}), 400
        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "Belum ada file yang dipilih."}), 400

        if file.filename.endswith(".csv"):
            df = pd.read_csv(file)
        elif file.filename.endswith((".xlsx", ".xls")):
            df = pd.read_excel(file)
        else:
            return jsonify({"error": "Format file harus .csv atau .xlsx"}), 400

        text_col = next((c for c in ["comment", "comment_original", "review", "text", "komentar"] if c in df.columns), None)
        if not text_col:
            return jsonify({"error": f"Kolom komentar tidak ditemukan. Gunakan nama kolom: comment, review, atau text. Kolom tersedia: {list(df.columns)}"}), 400

        df = df.dropna(subset=[text_col]).head(1000).reset_index(drop=True)
        titles = df["video_title"].fillna("").tolist() if "video_title" in df.columns else None
        preds = predictor.predict_batch(df[text_col].astype(str).tolist(), video_titles=titles)

        pred_df = pd.DataFrame(preds)
        out_df = pd.concat([df, pred_df], axis=1)

        counts = out_df["sentiment"].value_counts().to_dict()
        summary = {
            "total": len(out_df),
            "Positif": counts.get("Positif", 0),
            "Netral": counts.get("Netral", 0),
            "Negatif": counts.get("Negatif", 0),
        }

        csv_string = out_df.to_csv(index=False)
        preview = out_df[[text_col, "cleaned_text", "sentiment", "confidence"]].head(50).rename(columns={text_col: "comment"}).to_dict("records")

        return jsonify({
            "summary": summary,
            "preview": preview,
            "csv_data": csv_string
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, port=5000)