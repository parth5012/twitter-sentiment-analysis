import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import nltk
import string
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from textblob import TextBlob
from nltk.tokenize import TweetTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier

nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)

tweets = pd.read_csv("demonetization-tweets_data.csv", encoding="ISO-8859-1")
print(tweets.shape)
print("**************")
print(tweets.head())
print("**************")
print(tweets.isnull().sum())
print("**************")
print(tweets.duplicated().sum())
print("**************")
print(tweets.info())
print("**************")
print(tweets.columns)
print("**************")
print(tweets["retweeted"].value_counts())
print("**************")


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
        word for word in cleaned.lower().split()
        if word not in set(stopwords.words("english"))
    )
    return cleaned


tweets["cleaned_text"] = tweets["text"].fillna("").apply(clean_text)
print(tweets["text"].head())
print("**************")
print(tweets["cleaned_text"].head())
print("**************")

processed_features = []
for sentence in tweets["cleaned_text"]:
    processed_feature = re.sub(r"\s+", " ", str(sentence).strip().lower())
    processed_features.append(processed_feature)

tweets["processed_text"] = processed_features

tweets["processed_text"] = tweets["processed_text"].replace("", np.nan)
tweets = tweets.dropna(subset=["processed_text"]).reset_index(drop=True)

tweets["polarity"] = tweets["processed_text"].apply(lambda text: TextBlob(text).sentiment.polarity)
tweets["subjectivity"] = tweets["processed_text"].apply(lambda text: TextBlob(text).sentiment.subjectivity)

tweets["polarity_encoded"] = np.select(
    [tweets["polarity"] > 0, tweets["polarity"] < 0],
    ["positive", "negative"],
    default="neutral",
)

print(tweets["polarity_encoded"].value_counts())
print("The most positive tweet:", tweets.iloc[tweets["polarity"].idxmax()]["processed_text"])
print("The most negative tweet:", tweets.iloc[tweets["polarity"].idxmin()]["processed_text"])
print("The most subjective tweet:", tweets.iloc[tweets["subjectivity"].idxmax()]["processed_text"])
print("The most objective tweet:", tweets.iloc[tweets["subjectivity"].idxmin()]["processed_text"])

df = tweets[["processed_text", "polarity_encoded"]].copy()
df = df[df["processed_text"].str.len() > 0]
print(df.head())


def tokenize(text):
    tk = TweetTokenizer()
    return tk.tokenize(str(text))

vectorizer = TfidfVectorizer(max_features=1000, stop_words="english")
X = df["processed_text"].values
y = df["polarity_encoded"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=100, test_size=0.3)

X_train_idf = vectorizer.fit_transform(X_train)
X_test_idf = vectorizer.transform(X_test)

df_idf = pd.DataFrame(
    vectorizer.idf_,
    index=vectorizer.get_feature_names_out(),
    columns=["idf_weights"],
)
df_idf.sort_values(by=["idf_weights"], ascending=False).head()

mnb = MultinomialNB()
mnb.fit(X_train_idf, y_train)

pred_mnb = mnb.predict(X_test_idf)
acc = accuracy_score(y_test, pred_mnb)

results = pd.DataFrame([["Multinomial Naive Bayes", acc]], columns=["Model", "Accuracy"])

clf_rf = RandomForestClassifier()
clf_rf.fit(X_train_idf, y_train)

y_pred_rf = clf_rf.predict(X_test_idf)
acc = accuracy_score(y_test, y_pred_rf)

results = pd.concat(
    [results, pd.DataFrame([["Random Forest(Gini)", acc]], columns=["Model", "Accuracy"])],
    ignore_index=True,
)

clf_rf = RandomForestClassifier(criterion="entropy")
clf_rf.fit(X_train_idf, y_train)

y_pred_rf = clf_rf.predict(X_test_idf)
acc = accuracy_score(y_test, y_pred_rf)

results = pd.concat(
    [results, pd.DataFrame([["Random Forest(Entropy)", acc]], columns=["Model", "Accuracy"])],
    ignore_index=True,
)

print(results)

cf = confusion_matrix(y_test, y_pred_rf)
print(cf)
    