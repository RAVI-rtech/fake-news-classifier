# Fake News Detector

A Streamlit app that classifies English news text by **writing style** using TF-IDF and logistic
regression, and highlights the words behind each result. It does not fact-check.

## Features
- Verdict with a probability scale, including "not clear" and "not enough to judge" outcomes
- The pasted article marked up word by word
- Strongest terms on each side
- Method, test results and limitations inside the app

## Results (held-out 20%, 8,980 articles)
| Model | Accuracy |
|---|---|
| Logistic regression | 98.35% |
| Multinomial Naive Bayes | 94.34% |

## Run locally
Use Python 3.12.

    pip install -r requirements.txt
    streamlit run app.py

Tests: `pip install pytest` then `python -m pytest`

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload everything in this folder, including `.streamlit/`
   and both `.joblib` files.
2. Sign in at https://share.streamlit.io with GitHub and choose **Create app**.
3. Select the repository and branch, and set the main file to `app.py`.
4. Open **Advanced settings**, choose **Python 3.12**, then **Deploy**.

The Python version matters: the saved model needs scikit-learn 1.6.1.

## Project layout
    app.py                  interface
    classifier.py           cleaning, prediction, explanation
    model.joblib            trained logistic regression
    tfidf_vectorizer.joblib fitted vectorizer
    notebooks/              training notebook (needs Fake.csv and True.csv, not included)
    tests/                  automated tests

## Limitations
- A false claim written in a formal news style can score as real.
- "said", weekday names and "Reuters" weigh heavily towards real.
- The training cleanup removes everything up to "(Reuters) -", which also drops the headline of
  those real articles but keeps it for fake ones. The model may have learned from that difference,
  so the test accuracy is likely optimistic.
