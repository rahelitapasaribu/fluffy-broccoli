import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

models = {
    "indobert_base": "Confusion Matrix - IndoBERT-base (Test Set 1.500)",
    "indobertweet": "Confusion Matrix - IndoBERTweet (Test Set 1.500)"
}
labels = ["Negatif", "Netral", "Positif"]

for folder, title in models.items():
    df_cm = pd.read_csv(f"results/{folder}/test_confusion_matrix.csv")
    if df_cm.shape[1] == 4:
        df_cm = df_cm.iloc[:, 1:]
    cm = df_cm.values

    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=True,
        annot_kws={"size": 13, "weight": "bold"}
    )
    plt.title(title, fontsize=12, fontweight="bold", pad=14)
    plt.xlabel("Label Prediksi", fontsize=11, fontweight="bold")
    plt.ylabel("Label Aktual", fontsize=11, fontweight="bold")
    plt.tight_layout()
    
    out_path = f"results/{folder}/confusion_matrix_{folder}.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Tersimpan: {out_path}")