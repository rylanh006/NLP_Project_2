from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "processed" / "reviews_clean.csv"
OUT_FILE = BASE_DIR / "outputs" / "embedding_neighbors.json"

# I used a tiny co-occurrence style embedding here.
# It is enough for the assignment demo and it keeps the code easy to explain.
def cosine(a, b):
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
    return float(np.dot(a, b) / denom)

def build_vectors(tokens, vocab):
    window = 2
    index = {w: i for i, w in enumerate(vocab)}
    M = np.zeros((len(vocab), len(vocab)), dtype=float)
    for sent in tokens:
        for i, word in enumerate(sent):
            if word not in index:
                continue
            left = max(0, i - window)
            right = min(len(sent), i + window + 1)
            context = sent[left:i] + sent[i+1:right]
            for c in context:
                if c in index:
                    M[index[word], index[c]] += 1.0
    return M

def main():
    df = pd.read_csv(DATA_FILE)
    tokens = [str(t).split() for t in df["clean_text"].fillna("")]
    freq = {}
    for sent in tokens:
        for tok in sent:
            if len(tok) > 2:
                freq[tok] = freq.get(tok, 0) + 1
    vocab = [w for w, c in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:80]]

    M = build_vectors(tokens, vocab)
    neighbors = {}
    for word in ["price", "coverage", "customer", "service", "claim", "cancel"]:
        if word not in vocab:
            continue
        wv = M[vocab.index(word)]
        sims = []
        for other in vocab:
            if other == word:
                continue
            ov = M[vocab.index(other)]
            sims.append((other, cosine(wv, ov)))
        sims = sorted(sims, key=lambda x: x[1], reverse=True)[:8]
        neighbors[word] = sims

    OUT_FILE.write_text(json.dumps(neighbors, indent=2), encoding="utf-8")
    print("Saved embedding neighbors to:", OUT_FILE)

if __name__ == "__main__":
    main()
