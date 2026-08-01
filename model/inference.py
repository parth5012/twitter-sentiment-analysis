import joblib
from pathlib import Path

from model.preprocess import clean_text

MODEL_PATH = Path(__file__).resolve().parent / "pipeline.pkl"
_model = None


def load_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def predict(text):
    model = load_model()
    cleaned = clean_text(text)
    return model.predict([cleaned])[0]


def predict_proba(text):
    model = load_model()
    cleaned = clean_text(text)
    return model.predict_proba([cleaned])[0]


def get_classes():
    model = load_model()
    return list(model.classes_)
