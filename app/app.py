from pathlib import Path
import json
import pandas as pd
import streamlit as st
import joblib
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "processed" / "reviews_clean.csv"
MODEL_DIR = BASE_DIR / "outputs" / "models"

st.set_page_config(page_title="Insurance NLP Demo", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)

@st.cache_resource
def load_models():
    return {
        "stars": joblib.load(MODEL_DIR / "stars_model.joblib"),
        "sentiment": joblib.load(MODEL_DIR / "sentiment_model.joblib"),
        "subject": joblib.load(MODEL_DIR / "subject_model.joblib"),
    }

def explain_with_top_words(model, text, top_n=8):
    vec = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    X = vec.transform([text])
    features = vec.get_feature_names_out()
    scores = X.toarray()[0]
    active = scores.nonzero()[0]

    pred = model.predict([text])[0]
    pred_idx = list(clf.classes_).index(pred)
    weights = clf.coef_[pred_idx] if len(clf.classes_) > 2 else clf.coef_[0]
    contrib = []
    for idx in active:
        contrib.append((features[idx], float(scores[idx] * weights[idx])))
    contrib = sorted(contrib, key=lambda x: x[1], reverse=True)[:top_n]
    return pred, contrib

def answer_question(df, question):
    q = question.lower()
    if "best customer service" in q:
        tmp = df[df["subject"] == "Customer Service"].groupby("insurer")["stars"].mean().sort_values(ascending=False)
        name = tmp.index[0]
        return f"{name} has the highest average score for customer service in this dataset."
    if "best pricing" in q or "cheapest" in q:
        tmp = df[df["subject"] == "Pricing"].groupby("insurer")["stars"].mean().sort_values(ascending=False)
        return f"{tmp.index[0]} has the strongest pricing score in this dataset."
    if "worst claims" in q or "claims" in q:
        tmp = df[df["subject"] == "Claims Processing"].groupby("insurer")["stars"].mean().sort_values()
        return f"{tmp.index[0]} has the lowest claims score in this dataset."
    return "I could not map that question to a built-in template. Try asking about pricing, claims, or customer service."

def retrieve_examples(df, question, top_k=5):
    # Small lexical retriever
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(stop_words="english")
    docs = df["clean_text"].fillna("").tolist()
    X = vec.fit_transform(docs)
    qv = vec.transform([question])
    sims = cosine_similarity(qv, X).ravel()
    top_ids = sims.argsort()[-top_k:][::-1]
    return df.iloc[top_ids][["insurer", "stars", "subject", "review_text"]].assign(score=sims[top_ids])

df = load_data()
models = load_models()

st.title("Insurance Review NLP Demo")
st.write("This app predicts stars, sentiment, and review subject. It also shows basic explanations and insurer summaries.")

page = st.sidebar.radio(
    "Go to",
    ["Prediction", "Explanation", "Insurer Dashboard", "Review Search", "QA", "Light RAG"]
)

if page == "Prediction":
    text = st.text_area("Enter a review", height=160)
    if st.button("Predict"):
        if text.strip():
            st.metric("Predicted stars", models["stars"].predict([text])[0])
            st.metric("Predicted sentiment", models["sentiment"].predict([text])[0])
            st.metric("Predicted subject", models["subject"].predict([text])[0])
        else:
            st.warning("Please enter some text.")

elif page == "Explanation":
    text = st.text_area("Enter a review to explain", height=160, key="exp")
    if st.button("Explain"):
        if text.strip():
            pred, contrib = explain_with_top_words(models["subject"], text)
            st.write(f"Predicted subject: **{pred}**")
            st.write("Top words that pushed the model in that direction:")
            st.table(pd.DataFrame(contrib, columns=["word", "contribution"]))
        else:
            st.warning("Please enter some text.")

elif page == "Insurer Dashboard":
    st.subheader("Average ratings by insurer")
    avg = df.groupby("insurer")["stars"].mean().sort_values(ascending=False)
    st.bar_chart(avg)
    st.subheader("Average subject score by insurer")
    pivot = pd.pivot_table(df, values="stars", index="insurer", columns="subject", aggfunc="mean")
    st.dataframe(pivot.round(2), use_container_width=True)

elif page == "Review Search":
    keyword = st.text_input("Search keyword")
    star_filter = st.multiselect("Filter by stars", sorted(df["stars"].unique()))
    tmp = df.copy()
    if keyword:
        tmp = tmp[tmp["review_text"].str.contains(keyword, case=False, na=False)]
    if star_filter:
        tmp = tmp[tmp["stars"].isin(star_filter)]
    st.dataframe(tmp[["insurer", "stars", "subject", "review_text"]].head(50), use_container_width=True)

elif page == "QA":
    question = st.text_input("Ask a question like: Which insurer has best customer service?")
    if st.button("Answer"):
        st.write(answer_question(df, question))

elif page == "Light RAG":
    question = st.text_input("Ask and retrieve relevant reviews")
    if st.button("Retrieve"):
        results = retrieve_examples(df, question)
        st.dataframe(results, use_container_width=True)
