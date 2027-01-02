"""Text cleaning, prediction and explanation logic (no UI code)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

ROOT = Path(__file__).parent
MIN_KNOWN_TERMS = 5              # below this there is too little evidence to judge
UNSURE_BAND = (0.35, 0.65)       # probability of "real" treated as inconclusive
DATELINE = re.compile(r"^.*?\(Reuters\)\s*-\s*")


@dataclass
class Result:
    verdict: str                          # "real", "fake", "unsure" or "insufficient"
    p_real: float
    known_terms: int
    contributions: dict[str, float]       # term -> push towards real (+) or fake (-)


class NewsClassifier:
    def __init__(self, model_dir: Path = ROOT):
        for resource in ("stopwords", "wordnet"):
            try:
                nltk.data.find(f"corpora/{resource}.zip")
            except LookupError:
                nltk.download(resource, quiet=True)
        self.model = joblib.load(model_dir / "model.joblib")
        self.vectorizer = joblib.load(model_dir / "tfidf_vectorizer.joblib")
        self.terms = self.vectorizer.get_feature_names_out()
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text: str) -> str:
        """Must stay identical to the cleaning used in the training notebook."""
        text = DATELINE.sub("", text)
        text = re.sub(r"http\S+|www\S+|<.*?>", "", text)
        text = re.sub(r"[^a-zA-Z\s]", "", text).lower()
        return " ".join(
            self.lemmatizer.lemmatize(w)
            for w in text.split()
            if w not in self.stop_words and len(w) > 2
        )

    def analyze(self, text: str) -> Result:
        vector = self.vectorizer.transform([self.clean_text(text)])
        p_real = float(self.model.predict_proba(vector)[0][1])
        coefs = self.model.coef_[0]
        contributions = {
            str(self.terms[i]): float(value * coefs[i])
            for i, value in zip(vector.indices, vector.data)
        }
        if len(contributions) < MIN_KNOWN_TERMS:
            verdict = "insufficient"
        elif UNSURE_BAND[0] <= p_real <= UNSURE_BAND[1]:
            verdict = "unsure"
        else:
            verdict = "real" if p_real > 0.5 else "fake"
        return Result(verdict, p_real, len(contributions), contributions)

    def word_weights(self, text: str, contributions: dict[str, float]):
        """Yield (original chunk, weight) pairs so the UI can mark up the text."""
        dateline = DATELINE.match(text)
        if dateline:
            yield dateline.group(0), None       # None = ignored by the model
            text = text[dateline.end():]
        for chunk in re.split(r"(\s+)", text):
            yield chunk, contributions.get(self.clean_text(chunk), 0.0)
