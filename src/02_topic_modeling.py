from pathlib import Path
import json
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "processed" / "reviews_clean.csv"
OUT_FILE = BASE_DIR / "outputs" / "topics.json"

def main():
    df = pd.read_csv(DATA_FILE)
    texts = df["clean_text"].fillna("").tolist()

    vec = CountVectorizer(stop_words="english", max_features=800)
    X = vec.fit_transform(texts)

    lda = LatentDirichletAllocation(n_components=6, random_state=42)
    lda.fit(X)

    vocab = vec.get_feature_names_out()
    topics = []
    for idx, topic in enumerate(lda.components_):
        top_ids = topic.argsort()[-10:][::-1]
        top_words = [vocab[i] for i in top_ids]
        topics.append({"topic_id": idx, "top_words": top_words})

    OUT_FILE.write_text(json.dumps(topics, indent=2), encoding="utf-8")
    print("Saved topics to:", OUT_FILE)
    for t in topics:
        print(f"Topic {t['topic_id']}: {', '.join(t['top_words'])}")

if __name__ == "__main__":
    main()
