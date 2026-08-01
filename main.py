import streamlit as st

from model import inference
from model.preprocess import clean_text

st.set_page_config(
    page_title="Twitter Sentiment Analysis",
    page_icon="🐦",
    layout="centered",
)

SENTIMENT_META = {
    "positive": ("Positive", "😊", "green"),
    "neutral": ("Neutral", "😐", "orange"),
    "negative": ("Negative", "😞", "red"),
}


@st.cache_resource
def load_model():
    return inference.load_model()


load_model()

st.title("🐦 Twitter Sentiment Analysis")
st.caption("Enter a tweet below and the model will predict its sentiment.")

examples = [
    "This new policy is absolutely amazing! Love it so much.",
    "Worst decision ever made. This is terrible.",
    "Just checking out what's happening today.",
]

selected = st.selectbox("Or try an example:", ["--", *examples])
tweet = st.text_area(
    "Tweet text",
    value="" if selected == "--" else selected,
    placeholder="Type or paste a tweet here...",
    height=120,
)

if st.button("Predict Sentiment", type="primary", use_container_width=True):
    tweet = tweet.strip()
    if not tweet:
        st.warning("Please enter a tweet to analyze.")
    else:
        with st.spinner("Analyzing sentiment..."):
            label = inference.predict(tweet)
            probs = inference.predict_proba(tweet)
            classes = inference.get_classes()

        name, emoji, color = SENTIMENT_META[label]
        st.markdown(
            f"<div style='font-size: 1.4rem; color: {color};'>"
            f"{emoji} Sentiment: <b>{name}</b></div>",
            unsafe_allow_html=True,
        )

        st.subheader("Model confidence")
        prob_map = dict(zip(classes, probs))
        for cls in SENTIMENT_META:
            _, _, c = SENTIMENT_META[cls]
            st.progress(float(prob_map.get(cls, 0.0)), text=f"{cls.capitalize()}: {prob_map.get(cls, 0.0):.2%}")

        with st.expander("Show cleaned text used by the model"):
            st.code(clean_text(tweet))
