# NLP 2026 - Project 2 Submission

This repo contains a full, runnable project for the supervised learning phase. I kept the code simple and readable on purpose, with small comments and a clear folder layout.

## What is inside

- data exploration and cleaning
- frequent words and n-grams
- spelling correction
- translated and cleaned columns
- topic modeling
- word embeddings and similarity search
- supervised learning models
- a Streamlit app for prediction, explanation, insurer summaries, search, QA, and a light RAG-style retrieval page
- a short report and a presentation script

## Dataset note

The assignment references an external Google Drive dataset. Since that file was not bundled directly with the PDF, this submission includes a demo dataset in `data/raw/insurance_reviews_demo.csv` so everything runs end to end.

If you download the course dataset, place it in `data/raw/` and update the `DATA_FILE` value in the scripts if needed.

## Quick start

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src/01_clean_and_explore.py
python src/02_topic_modeling.py
python src/03_embeddings.py
python src/04_supervised_models.py
streamlit run app/app.py
```

## Main outputs

- `data/processed/reviews_clean.csv`
- `outputs/figures/*.png`
- `outputs/models/*.joblib`
- `reports/project2_report.pdf`

## App pages

The Streamlit app has:
- prediction
- explanation
- insurer dashboard
- review search
- QA
- light RAG retrieval

## Author

Rylan Hillman
