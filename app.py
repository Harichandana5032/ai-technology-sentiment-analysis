import re
import pickle
from pathlib import Path

import joblib
import nltk
import pandas as pd
import plotly.express as px
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="SentimentAI | AI & Technology Sentiment",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path(__file__).parent / "Model_Sentimental(1).pkl"


# ---------------------------------------------------------
# Styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
          radial-gradient(circle at 8% 2%, rgba(59,130,246,.12), transparent 28%),
          radial-gradient(circle at 92% 12%, rgba(139,92,246,.10), transparent 25%),
          #0b1020;
        color: #edf2ff;
    }
    [data-testid="stHeader"] { background: rgba(11,16,32,.78); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111a30 0%, #0d1426 100%);
        border-right: 1px solid rgba(148,163,184,.15);
    }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; }
    .hero {
        padding: 1.65rem 1.8rem;
        border: 1px solid rgba(148,163,184,.2);
        border-radius: 22px;
        background: linear-gradient(120deg, rgba(30,64,175,.30), rgba(109,40,217,.22));
        box-shadow: 0 18px 55px rgba(0,0,0,.22);
        margin-bottom: 1.3rem;
    }
    .eyebrow {
        color: #93c5fd; font-size: .78rem; font-weight: 700;
        letter-spacing: .14em; text-transform: uppercase;
    }
    .hero-title { font-size: clamp(2rem, 4vw, 3rem); font-weight: 700; margin: .35rem 0; }
    .hero-sub { color: #c4cee2; font-size: 1rem; max-width: 760px; }
    .panel {
        background: rgba(18,27,48,.88);
        border: 1px solid rgba(148,163,184,.17);
        border-radius: 18px;
        padding: 1.15rem 1.25rem;
    }
    .metric-card {
        background: linear-gradient(145deg, rgba(30,41,70,.95), rgba(18,27,48,.95));
        border: 1px solid rgba(148,163,184,.18);
        border-radius: 16px;
        padding: 1rem 1.1rem;
        min-height: 112px;
    }
    .metric-label { color: #9eacc5; font-size: .82rem; }
    .metric-value { color: #f8fafc; font-size: 1.55rem; font-weight: 700; margin-top: .25rem; }
    .result-positive { color: #4ade80; }
    .result-negative { color: #fb7185; }
    .result-neutral { color: #60a5fa; }
    .small-note { color: #9eacc5; font-size: .82rem; }
    div.stButton > button {
        border-radius: 12px; border: 1px solid rgba(147,197,253,.35);
        background: linear-gradient(90deg, #2563eb, #7c3aed);
        color: white; font-weight: 700; min-height: 2.8rem;
    }
    div.stButton > button:hover { border-color: #bfdbfe; color: white; }
    div[data-testid="stTextArea"] textarea {
        background: #101a30; color: #f1f5f9;
        border: 1px solid rgba(148,163,184,.3); border-radius: 13px;
    }
    [data-testid="stMetric"] {
        background: rgba(18,27,48,.88); padding: 1rem;
        border: 1px solid rgba(148,163,184,.17); border-radius: 14px;
    }
    hr { border-color: rgba(148,163,184,.16); }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# NLTK resources and model loading
# ---------------------------------------------------------
@st.cache_resource
def prepare_nltk():
    resources = {
        "tokenizers/punkt": "punkt",
        "tokenizers/punkt_tab": "punkt_tab",
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
        "corpora/omw-1.4": "omw-1.4",
    }
    for resource_path, package in resources.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package, quiet=True)

    stop_words = set(stopwords.words("english"))
    # Match the training notebook's negation-preserving stopword setup.
    stop_words = stop_words - {"not", "no", "nor", "don't", "never"}
    stop_words.discard("n't")
    return stop_words, WordNetLemmatizer()


@st.cache_resource
def load_model_bundle(model_path: str):
    # Only load pickle files that you trust and created yourself.
    bundle = joblib.load(model_path)
    required_keys = {"model", "vectorizer", "encoder"}
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle.keys()):
        raise ValueError(
            "The model file must contain 'model', 'vectorizer', and 'encoder'."
        )
    return bundle


def clean_text(text: str) -> str:
    """Reproduce the cleaning function used in the training notebook."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_text(text: str, stop_words, lemmatizer) -> str:
    """Clean, tokenize, remove stopwords, lemmatize, and rejoin tokens."""
    cleaned = clean_text(text)
    tokens = word_tokenize(cleaned)
    filtered_tokens = [word for word in tokens if word not in stop_words]
    lemma_tokens = [lemmatizer.lemmatize(word) for word in filtered_tokens]
    return " ".join(lemma_tokens)


# ---------------------------------------------------------
# Load assets
# ---------------------------------------------------------
st.sidebar.markdown("## 🧠 SentimentAI")
st.sidebar.caption("AI & Technology Sentiment Analyzer")
st.sidebar.markdown("---")
st.sidebar.markdown("### About this app")
st.sidebar.write(
    "Classifies text into Positive, Negative, or Neutral sentiment "
    "using your trained Logistic Regression model."
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Model details**")
st.sidebar.write("• Algorithm: Logistic Regression")
st.sidebar.write("• Text features: TF-IDF")
st.sidebar.write("• Vocabulary limit: 5,000 features")
st.sidebar.write("• Classes: 3")
st.sidebar.markdown("---")
st.sidebar.caption("Predictions are model estimates, not guaranteed facts.")

if not MODEL_PATH.exists():
    st.error(
        f"Model file not found: `{MODEL_PATH.name}`. "
        "Place the pickle file in the same folder as app.py."
    )
    st.stop()

try:
    bundle = load_model_bundle(str(MODEL_PATH))
    stop_words, lemmatizer = prepare_nltk()
    model = bundle["model"]
    vectorizer = bundle["vectorizer"]
    encoder = bundle["encoder"]
except Exception as exc:
    st.error(f"Could not load the model or NLP resources: {exc}")
    st.info(
        "Check your requirements and internet connection. "
        "NLTK may need to download its language resources the first time."
    )
    st.stop()


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Natural Language Processing · Machine Learning</div>
      <div class="hero-title">Understand the sentiment behind the text.</div>
      <div class="hero-sub">
        Explore how people feel about artificial intelligence and emerging
        technology. Enter a tweet, review, or opinion to see the model's
        sentiment prediction and class-probability breakdown.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Confirm model compatibility with expected classes and feature count.
expected_classes = list(encoder.classes_)
model_feature_count = getattr(model, "n_features_in_", None)
vectorizer_feature_count = len(vectorizer.get_feature_names_out())

if model_feature_count != vectorizer_feature_count:
    st.error(
        "The model and TF-IDF vectorizer do not agree on the number of features. "
        "Please provide the matching model bundle."
    )
    st.stop()

# ---------------------------------------------------------
# Input
# ---------------------------------------------------------
examples = {
    "Positive example": (
        "Artificial intelligence is making our work faster and more creative. "
        "I love how useful these new tools are!"
    ),
    "Negative example": (
        "This AI update is frustrating and unreliable. "
        "It keeps giving incorrect answers."
    ),
    "Neutral example": (
        "The company announced a new artificial intelligence product today."
    ),
}

left, right = st.columns([1.55, 1], gap="large")

with left:
    st.markdown("### ✍️ Enter text to analyze")
    selected_example = st.selectbox(
        "Try a sample text",
        ["Write my own text"] + list(examples.keys()),
        label_visibility="collapsed",
    )
    default_text = examples.get(selected_example, "")
    user_text = st.text_area(
        "Your text",
        value=default_text,
        height=175,
        placeholder="Paste an AI or technology-related tweet, comment, or opinion...",
        label_visibility="collapsed",
        max_chars=5000,
    )
    analyze = st.button("✨ Analyze sentiment", use_container_width=True)

with right:
    st.markdown("### 💡 How it works")
    st.markdown(
        """
        <div class="panel">
          <p><b>1 · Text preprocessing</b><br>
          <span class="small-note">Cleaning, tokenization, stopword removal and lemmatization.</span></p>
          <p><b>2 · TF-IDF transformation</b><br>
          <span class="small-note">Converts the processed text into the model's learned 5,000-feature space.</span></p>
          <p><b>3 · Sentiment prediction</b><br>
          <span class="small-note">Logistic Regression estimates a probability for each sentiment class.</span></p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Tip: Include the complete sentence so context and negation are preserved.")

# ---------------------------------------------------------
# Prediction
# ---------------------------------------------------------
if analyze:
    if not user_text.strip():
        st.warning("Please enter some text before analyzing.")
    else:
        try:
            with st.spinner("Analyzing the text..."):
                processed_text = preprocess_text(
                    user_text, stop_words, lemmatizer
                )
                if not processed_text.strip():
                    st.warning(
                        "The text became empty after preprocessing. "
                        "Please try a longer sentence with more meaningful words."
                    )
                    st.stop()

                text_features = vectorizer.transform([processed_text])
                predicted_encoded = model.predict(text_features)
                predicted_label = encoder.inverse_transform(
                    predicted_encoded.astype(int)
                )[0]

                probabilities = model.predict_proba(text_features)[0]
                encoded_classes = model.classes_.astype(int)
                probability_labels = encoder.inverse_transform(encoded_classes)

                probability_df = pd.DataFrame(
                    {
                        "Sentiment": probability_labels,
                        "Probability": probabilities,
                    }
                ).sort_values("Probability", ascending=False)

                confidence = float(probabilities.max())
                sentiment_key = str(predicted_label).lower()
                sentiment_display = {
                    "good": "Positive",
                    "bad": "Negative",
                    "neutral": "Neutral",
                }.get(sentiment_key, str(predicted_label).title())

                sentiment_color = {
                    "good": "#4ade80",
                    "bad": "#fb7185",
                    "neutral": "#60a5fa",
                }.get(sentiment_key, "#c4b5fd")

                sentiment_emoji = {
                    "good": "😊",
                    "bad": "😞",
                    "neutral": "😐",
                }.get(sentiment_key, "💬")

            st.markdown("---")
            st.markdown("## 📊 Analysis result")

            result_col, confidence_col, words_col = st.columns(3)
            with result_col:
                st.markdown(
                    f"""
                    <div class="metric-card">
                      <div class="metric-label">PREDICTED SENTIMENT</div>
                      <div class="metric-value" style="color:{sentiment_color}">
                        {sentiment_emoji} {sentiment_display}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with confidence_col:
                st.markdown(
                    f"""
                    <div class="metric-card">
                      <div class="metric-label">HIGHEST CLASS PROBABILITY</div>
                      <div class="metric-value">{confidence:.1%}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with words_col:
                st.markdown(
                    f"""
                    <div class="metric-card">
                      <div class="metric-label">TOKENS AFTER PREPROCESSING</div>
                      <div class="metric-value">{len(processed_text.split())}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            chart_col, detail_col = st.columns([1.25, 1], gap="large")

            with chart_col:
                st.markdown("### Sentiment probability distribution")
                color_map = {
                    "good": "#22c55e",
                    "bad": "#fb7185",
                    "neutral": "#60a5fa",
                }
                fig = px.bar(
                    probability_df,
                    x="Probability",
                    y="Sentiment",
                    orientation="h",
                    text=probability_df["Probability"].map(lambda x: f"{x:.1%}"),
                    color="Sentiment",
                    color_discrete_map=color_map,
                    category_orders={
                        "Sentiment": list(probability_df["Sentiment"][::-1])
                    },
                )
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    showlegend=False,
                    xaxis=dict(
                        range=[0, 1],
                        tickformat=".0%",
                        title="Predicted probability",
                        gridcolor="rgba(148,163,184,.15)",
                    ),
                    yaxis=dict(title="", gridcolor="rgba(0,0,0,0)"),
                    margin=dict(l=10, r=15, t=10, b=10),
                    height=280,
                )
                fig.update_traces(textposition="outside", cliponaxis=False)
                st.plotly_chart(fig, use_container_width=True)

            with detail_col:
                st.markdown("### Probability details")
                for _, row in probability_df.iterrows():
                    label = str(row["Sentiment"])
                    pct = float(row["Probability"])
                    st.markdown(
                        f"**{label.title()}** — {pct:.2%}"
                    )
                    st.progress(min(max(pct, 0.0), 1.0))
                st.markdown(
                    """
                    <div class="panel">
                      <b>How to read this</b>
                      <p class="small-note">
                      These percentages are the model's estimated class probabilities.
                      They are not a measure of guaranteed correctness and may not be
                      perfectly calibrated.
                      </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with st.expander("View preprocessed text"):
                st.write(processed_text)

            with st.expander("View probability table"):
                display_df = probability_df.copy()
                display_df["Probability"] = display_df["Probability"].map(
                    lambda value: f"{value:.2%}"
                )
                st.dataframe(display_df, hide_index=True, use_container_width=True)

        except LookupError as exc:
            st.error(f"An NLTK language resource is missing: {exc}")
            st.info(
                "Restart the app while connected to the internet so NLTK "
                "can download its tokenizer and WordNet resources."
            )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.caption(
                "If this is a preprocessing or version issue, share the full "
                "error message so the app can be adjusted to your training setup."
            )

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#8290aa;font-size:.82rem;'>"
    "SentimentAI · AI & Technology Sentiment Analysis · Built with Streamlit"
    "</div>",
    unsafe_allow_html=True,
)
