import re

import nltk
import pandas as pd

nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

_STOPWORDS = set(stopwords.words("english"))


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
    cleaned = " ".join(
        word for word in cleaned.lower().split() if word not in _STOPWORDS
    )
    return cleaned
