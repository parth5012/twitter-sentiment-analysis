# Twitter Sentiment Analysis

An end-to-end Python machine learning project that classifies the sentiment of tweets using Natural Language Processing (NLP) techniques, resampling for class imbalance, and a web-based Streamlit interface.

## Project Overview

This project uses a training pipeline that processes demonetization-related tweets, labels them using the NLTK VADER sentiment analyzer, handles class imbalance via SMOTE (Synthetic Minority Over-sampling Technique), and trains a Logistic Regression classifier on TF-IDF features. The trained model pipeline is serialized and served via an interactive Streamlit dashboard.

## Key Features

- **Text Processing & Negation Handling**: Normalizes text by removing tweet-specific syntax (retweet handles, usernames, URLs), symbols, and standard English stopwords. Handles negation by prefixing subsequent words with a `not_` prefix (e.g., "not good" becomes "not_good") to preserve semantic meaning under bag-of-words modeling.
- **SMOTE Class Resampling**: Balances class distributions using SMOTE over-sampling, ensuring robust classifier training.
- **Model Pipeline**: Combines TF-IDF feature extraction (uni-grams and bi-grams, up to 10k features) and a balanced Logistic Regression classifier into a single serialized Scikit-learn Pipeline.
- **Interactive UI**: A Streamlit web interface offering sentiment prediction, model confidence scoring across positive, neutral, and negative labels, example selections, and debug insights showing the cleaned output after preprocessing.

## Codebase Structure

```text
twitter-sentiment-analysis/
├── data/
│   └── demonetization-tweets_data.csv   # Raw input dataset
├── model/
│   ├── preprocess.py                    # Preprocessing utilities, cleaning functions, and SMOTE resampling
│   ├── train_pipeline.py                # Model training, evaluation, and serialization script
│   ├── inference.py                     # Wrapper functions to load the model and run predictions
│   └── pipeline.pkl                     # Serialized Scikit-learn model pipeline
├── main.py                              # Streamlit application entry point
├── pyproject.toml                       # Project metadata and dependencies
└── requirements.txt                     # Lockfile/dependencies specification
```

## Installation

Ensure you have Python 3.12 or newer installed. This project uses python dependencies specified in `pyproject.toml`.

To set up the project environment and install dependencies:

```bash
# Using uv (recommended)
uv sync

# Or using standard pip
pip install -r requirements.txt
```

## Usage

### 1. Train the Model

To run the training pipeline, clean the raw dataset, label the tweets, apply SMOTE, train the Logistic Regression model, print performance metrics, and serialize the pipeline to disk:

```bash
python model/train_pipeline.py
```

### 2. Launch the Streamlit Web Application

To run the interactive UI dashboard:

```bash
streamlit run main.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`) to interact with the application.
