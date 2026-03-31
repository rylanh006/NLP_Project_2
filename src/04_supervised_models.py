from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "processed" / "reviews_clean.csv"
MODEL_DIR = BASE_DIR / "outputs" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def train_one(df, target_col, model_name):
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df[target_col], test_size=0.2, random_state=42, stratify=df[target_col]
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)),
        ("clf", LogisticRegression(max_iter=1200))
    ])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    report = classification_report(y_test, preds, output_dict=True)
    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds).tolist()

    joblib.dump(pipe, MODEL_DIR / f"{model_name}.joblib")
    return {
        "accuracy": round(float(acc), 4),
        "report": report,
        "confusion_matrix": cm
    }

def top_features(model_path, classes_to_show=3, top_n=10):
    pipe = joblib.load(model_path)
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    vocab = vec.get_feature_names_out()

    results = {}
    if len(clf.classes_) == 2:
        weights = clf.coef_[0]
        top_ids = weights.argsort()[-top_n:][::-1]
        bot_ids = weights.argsort()[:top_n]
        results["positive_side"] = [vocab[i] for i in top_ids]
        results["negative_side"] = [vocab[i] for i in bot_ids]
    else:
        for class_id, label in enumerate(clf.classes_[:classes_to_show]):
            weights = clf.coef_[class_id]
            top_ids = weights.argsort()[-top_n:][::-1]
            results[str(label)] = [vocab[i] for i in top_ids]
    return results

def main():
    df = pd.read_csv(DATA_FILE)

    metrics = {
        "stars_model": train_one(df, "stars", "stars_model"),
        "sentiment_model": train_one(df, "sentiment", "sentiment_model"),
        "subject_model": train_one(df, "subject", "subject_model"),
    }

    metrics["top_features"] = {
        "stars_model": top_features(MODEL_DIR / "stars_model.joblib"),
        "sentiment_model": top_features(MODEL_DIR / "sentiment_model.joblib"),
        "subject_model": top_features(MODEL_DIR / "subject_model.joblib"),
    }

    (BASE_DIR / "outputs" / "model_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print("Saved models to:", MODEL_DIR)
    print("Saved metrics to:", BASE_DIR / "outputs" / "model_metrics.json")

if __name__ == "__main__":
    main()
