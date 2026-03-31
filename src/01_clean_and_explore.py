from pathlib import Path
import re
import json
from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "raw" / "insurance_reviews_demo.csv"
OUT_DATA = BASE_DIR / "data" / "processed" / "reviews_clean.csv"
OUT_DIR = BASE_DIR / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DATA.parent.mkdir(parents=True, exist_ok=True)

# I kept the correction rules short on purpose.
# This is easy to explain in class and easy to adjust.
SPELLING_MAP = {
    "custmer": "customer",
    "custmoer": "customer",
    "servce": "service",
    "sevrice": "service",
    "insurence": "insurance",
    "recieve": "receive",
}

TRANSLATION_MAP = {
    "Le prix est trop élevé": "The price is too high",
    "La couverture est correcte": "The coverage is okay",
    "L'inscription était simple": "Enrollment was simple",
    "Le service client a été lent": "Customer service was slow",
    "Le remboursement a pris du temps": "The reimbursement took time",
    "La résiliation a été compliquée": "Cancellation was complicated",
}

def basic_clean(text: str) -> str:
    text = str(text)
    for bad, good in SPELLING_MAP.items():
        text = re.sub(rf"\b{re.escape(bad)}\b", good, text, flags=re.IGNORECASE)
    for fr, en in TRANSLATION_MAP.items():
        text = text.replace(fr, en)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def get_top_terms(texts, ngram_range=(1, 1), top_n=15):
    vec = CountVectorizer(stop_words="english", ngram_range=ngram_range)
    X = vec.fit_transform(texts)
    counts = X.sum(axis=0).A1
    words = vec.get_feature_names_out()
    pairs = sorted(zip(words, counts), key=lambda x: x[1], reverse=True)[:top_n]
    return pairs

def bar_plot(pairs, title, path):
    words = [p[0] for p in pairs][::-1]
    counts = [p[1] for p in pairs][::-1]
    plt.figure(figsize=(9, 5))
    plt.barh(words, counts)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

def main():
    df = pd.read_csv(DATA_FILE)

    df["clean_text"] = df["review_text"].astype(str).apply(basic_clean)
    df["translated_text"] = df["review_text"].astype(str)
    for fr, en in TRANSLATION_MAP.items():
        df["translated_text"] = df["translated_text"].str.replace(fr, en, regex=False)
    df["corrected_text"] = df["review_text"].astype(str)
    for bad, good in SPELLING_MAP.items():
        df["corrected_text"] = df["corrected_text"].str.replace(bad, good, regex=False)

    # A few lightweight exploration outputs
    df["char_count"] = df["clean_text"].str.len()
    df["word_count"] = df["clean_text"].str.split().str.len()

    unigrams = get_top_terms(df["clean_text"], (1, 1), 15)
    bigrams = get_top_terms(df["clean_text"], (2, 2), 15)

    bar_plot(unigrams, "Top unigrams", OUT_DIR / "top_unigrams.png")
    bar_plot(bigrams, "Top bigrams", OUT_DIR / "top_bigrams.png")

    plt.figure(figsize=(7, 4))
    df["stars"].value_counts().sort_index().plot(kind="bar")
    plt.title("Star distribution")
    plt.xlabel("Stars")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "star_distribution.png", dpi=160)
    plt.close()

    summary = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_values": df.isna().sum().to_dict(),
        "avg_review_length_words": round(float(df["word_count"].mean()), 2),
        "top_unigrams": [(w,int(c)) for w,c in unigrams],
        "top_bigrams": [(w,int(c)) for w,c in bigrams],
        "insurer_counts": {k:int(v) for k,v in df["insurer"].value_counts().to_dict().items()},
    }

    OUT_DATA.write_text(df.to_csv(index=False), encoding="utf-8")
    (BASE_DIR / "outputs" / "cleaning_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("Saved cleaned file to:", OUT_DATA)
    print("Saved figures to:", OUT_DIR)

if __name__ == "__main__":
    main()
