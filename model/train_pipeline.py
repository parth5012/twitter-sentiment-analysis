import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from model.preprocess import clean_text, resample

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "demonetization-tweets_data.csv"
MODEL_PATH = Path(__file__).resolve().parent / "pipeline.pkl"

_analyzer = None


def label_sentiment(text):
    global _analyzer
    if _analyzer is None:
        _analyzer = SentimentIntensityAnalyzer()
    compound = _analyzer.polarity_scores(str(text))["compound"]
    if compound > 0.05:
        return "positive"
    if compound < -0.05:
        return "negative"
    return "neutral"


def main():
    tweets = pd.read_csv(DATA_PATH, encoding="ISO-8859-1")

    tweets["processed_text"] = tweets["text"].fillna("").apply(clean_text)
    tweets["processed_text"] = tweets["processed_text"].replace("", np.nan)
    tweets = tweets.dropna(subset=["processed_text"]).reset_index(drop=True)

    tweets["polarity_encoded"] = tweets["text"].fillna("").apply(label_sentiment)

    df = tweets[["processed_text", "polarity_encoded"]].copy()
    df = df[df["processed_text"].str.len() > 0]

    X = df["processed_text"].astype(str).to_numpy()
    y = df["polarity_encoded"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=100, test_size=0.3
    )

    vectorizer = TfidfVectorizer(
        max_features=10000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True
    )
    X_train_idf = vectorizer.fit_transform(X_train)
    X_test_idf = vectorizer.transform(X_test)

    X_train_resampled, y_train_resampled = resample(X_train_idf, y_train)

    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(X_train_resampled, y_train_resampled)

    pipeline = Pipeline([("tfidf", vectorizer), ("clf", clf)])

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved pipeline to {MODEL_PATH}")


if __name__ == "__main__":
    main()
