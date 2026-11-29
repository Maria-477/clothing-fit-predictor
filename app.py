import os
import re

import joblib
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

st.set_page_config(page_title="Clothing Fit Predictor", page_icon="👗", layout="centered")

# ---- Pink boutique theme (colors also set in .streamlit/config.toml) ----
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(160deg, #FFF3F8 0%, #FFE0EE 55%, #FFD0E4 100%);
    }
    h1, h2, h3 { color: #C2185B !important; }
    h1 { text-align: center; letter-spacing: 0.5px; }
    .subtitle { text-align: center; color: #8A4A6A; font-size: 1.05rem; margin-bottom: 1.5rem; }
    div.stButton > button {
        background: linear-gradient(90deg, #F06292, #E0508C);
        color: white; border: none; border-radius: 999px;
        padding: 0.6rem 2.2rem; font-weight: 700;
        box-shadow: 0 4px 14px rgba(224, 80, 140, 0.35);
    }
    div.stButton > button:hover { transform: translateY(-1px); color: white; }
    textarea, div[data-baseweb="select"] > div {
        border-radius: 14px !important; border: 1.5px solid #F8BBD0 !important;
    }
    .result-card {
        background: white; border-radius: 22px; padding: 1.2rem 1.5rem; margin: 1rem 0;
        text-align: center; border: 2px solid #F8BBD0;
        box-shadow: 0 6px 20px rgba(224, 80, 140, 0.15);
    }
    .result-card .emoji { font-size: 2.6rem; }
    .result-card .label { font-size: 1.8rem; font-weight: 800; color: #C2185B; }
    .result-card .advice { color: #8A4A6A; margin-top: 0.3rem; }
    section[data-testid="stSidebar"] { background: #FFD6E7; }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- Text cleaning: must be EXACTLY the same as in the notebook (Step 3) ----
WORDS_TO_KEEP = {
    "not", "no", "nor", "too", "very", "much", "more", "less", "few",
    "most", "least", "enough", "really", "quite", "almost", "little",
    "bit", "down", "up", "out", "off", "over", "under", "above", "below",
    "cannot", "fully",
}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - WORDS_TO_KEEP


def clean_text(text: str) -> str:
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = text.lower()
    return " ".join(w for w in text.split() if w not in STOP_WORDS)


@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load(os.path.join(BASE_DIR, "tfidf_vectorizer.pkl"))
    model = joblib.load(os.path.join(BASE_DIR, "best_model.pkl"))
    return vectorizer, model


def get_probabilities(model, vec):
    """Return class probabilities (uses predict_proba, or a softmax of decision scores for Linear SVM)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(vec)[0]
    scores = model.decision_function(vec)[0]
    e = np.exp(scores - scores.max())
    return e / e.sum()


LABEL_TEXT = {
    "small": ("Runs Small", "Consider ordering a size up."),
    "fit": ("True to Size", "Your usual size should fit."),
    "large": ("Runs Large", "Consider ordering a size down."),
}
LABEL_EMOJI = {"small": "👚", "fit": "💖", "large": "👗"}

st.title("👗 Clothing Fit Predictor")
st.markdown(
    '<div class="subtitle">Paste a shopper\'s review and find out if the piece '
    '<b>runs small</b>, is <b>true to size</b>, or <b>runs large</b> 💕</div>',
    unsafe_allow_html=True,
)

try:
    vectorizer, model = load_artifacts()
except Exception as e:  # pragma: no cover
    st.error(f"Could not load the model files: {e}")
    st.stop()

EXAMPLES = {
    "Choose an example...": "",
    "Runs small": "Beautiful dress but it runs very small, I had to return it and order two sizes up.",
    "True to size": "Fits perfectly! True to size and very comfortable, the length was just right.",
    "Runs large": "Way too big on me, it was baggy and huge around the waist. Order a size down.",
}
choice = st.selectbox("Try an example review", list(EXAMPLES.keys()))
review = st.text_area("Customer review", value=EXAMPLES[choice], height=150,
                      placeholder="e.g. The top is too tight around the chest, I should have ordered a larger size...")

if st.button("✨ Predict Fit", type="primary"):
    if not review.strip():
        st.warning("Please enter a review first.")
    else:
        cleaned = clean_text(review)
        if not cleaned:
            st.warning("The review has no usable words after cleaning. Please write a longer review.")
        else:
            vec = vectorizer.transform([cleaned])
            pred = model.predict(vec)[0]
            probs = get_probabilities(model, vec)
            title, advice = LABEL_TEXT.get(pred, (pred, ""))

            st.markdown(
                f'<div class="result-card"><div class="emoji">{LABEL_EMOJI.get(pred, "👗")}</div>'
                f'<div class="label">{title}</div><div class="advice">{advice}</div></div>',
                unsafe_allow_html=True,
            )

            st.write("**Confidence for each class**")
            for cls, p in sorted(zip(model.classes_, probs), key=lambda t: -t[1]):
                st.progress(float(p), text=f"{LABEL_TEXT.get(cls, (cls,))[0]}: {p:.1%}")

            with st.expander("See the cleaned text given to the model"):
                st.code(cleaned)

with st.sidebar:
    st.header("About")
    st.write(
        "**Developer:** Maria Saeed\n\n"
        "**Roll No:** FA24-BSE-062\n\n"
        "**Project:** Assignment 4\n\n"
        "**Data:** ModCloth clothing fit reviews\n\n"
        "**Features:** TF-IDF (unigrams + bigrams)\n\n"
        f"**Model:** {type(model).__name__}"
    )