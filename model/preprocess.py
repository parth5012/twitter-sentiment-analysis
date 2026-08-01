import re
import nltk
import pandas as pd
from imblearn.over_sampling import SMOTE
import numpy as np

nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

_STOPWORDS = set(stopwords.words("english"))
_NEGATION_WORDS = {
    "no", "not", "never", "nor", "none", "cannot", "without", "hardly", "barely", "n't",
}


def clean_text(text):
    if pd.isna(text):
        return ""
    tokens = word_tokenize(str(text))
    if len(tokens) >= 4 and tokens[0].lower() == "rt":
        tokens = tokens[4:]
    cleaned = " ".join(tokens)
    cleaned = re.sub(r"https\S*", "", cleaned)
    cleaned = re.sub(r"@[A-Za-z0-9_]+", "", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9\s]", " ", cleaned)
    words = cleaned.lower().split()
    result = []
    negate = False
    for word in words:
        if word in _NEGATION_WORDS:
            negate = True
            continue
        if negate:
            result.append("not_" + word)
            negate = False
        else:
            result.append(word)
    return " ".join(word for word in result if word not in _STOPWORDS)


def resample(X_train_idf,y_train):
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_idf, y_train)
    
    print(f"Original training set shape: {X_train_idf.shape}, {y_train.shape}")
    print(f"Resampled training set shape: {X_train_resampled.shape}, {y_train_resampled.shape}")
    
    # Check the new distribution of classes
    unique, counts = np.unique(y_train_resampled, return_counts=True)
    print("Class distribution after SMOTE:")
    for u, c in zip(unique, counts):
        print(f"{u}: {c}")

    return X_train_resampled, y_train_resampled