import re
import string
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Page Configuration
st.set_page_config(
    page_title="VeriNews AI | Fake News Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #1e3c72, #2a5298);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #555;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
        border-left: 5px solid #2a5298;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_nlp_tools():
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
    return set(stopwords.words('english')), WordNetLemmatizer()

@st.cache_resource
def load_models():
    tfidf = joblib.load('tfidf_vectorizer.pkl')
    ensemble = joblib.load('fake_news_ensemble.pkl')
    lr_explainer = joblib.load('lr_explainer.pkl')
    return tfidf, ensemble, lr_explainer

stop_words, lemmatizer = load_nlp_tools()
tfidf, ensemble, lr_explainer = load_models()

def remove_dateline_leakage(text):
    text = str(text)
    text = re.sub(r'^.*?\(Reuters\)\s*-\s*', '', text)
    text = re.sub(r'\b(reuters|washington|21st century wire)\b', '', text, flags=re.IGNORECASE)
    return text

def clean_and_lemmatize(text):
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), ' ', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = [
        lemmatizer.lemmatize(word)
        for word in text.split()
        if word not in stop_words and len(word) > 2
    ]
    return " ".join(tokens)

def explain_prediction(vec, top_n=6):
    feature_names = np.array(tfidf.get_feature_names_out())
    coefs = lr_explainer.coef_[0]
    non_zero_idx = vec.nonzero()[1]
    if len(non_zero_idx) == 0:
        return [], []
    contributions = [(feature_names[i], vec[0, i] * coefs[i]) for i in non_zero_idx]
    fake_signals = sorted([x for x in contributions if x[1] < 0], key=lambda x: x[1])[:top_n]
    real_signals = sorted([x for x in contributions if x[1] > 0], key=lambda x: x[1], reverse=True)[:top_n]
    return fake_signals, real_signals

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/news.png", width=70)
    st.title("VeriNews AI")
    st.markdown("**Final Year Machine Learning Project**")
    st.info(
        "Powered by a **Soft-Voting Ensemble** (Logistic Regression + Random Forest + XGBoost) "
        "trained on 31,650+ cleaned news articles with TF-IDF Unigram & Bigram features."
    )
    st.markdown("---")
    st.subheader("Pipeline Highlights")
    st.markdown("""
    - **Leakage-Free NLP**: Strips wire datelines (`Reuters`, etc.)
    - **Feature Extraction**: 15,000 TF-IDF (1,2)-grams
    - **Ensemble Test Accuracy**: **98.89%**
    - **Explainable AI**: Token-level signal attribution
    """)

# Main UI
st.markdown('<div class="main-header">🛡️ Fake News Detection & Credibility Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Analyze news headlines and article bodies using Ensemble Machine Learning and Explainable NLP.</div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔍 Live Article Analyzer", "🧪 Test with Sample Dataset", "📊 Model Benchmarks"])

with tab1:
    col1, col2 = st.columns([2, 1])
    with col1:
        news_title = st.text_input("News Headline / Title", placeholder="Enter the headline of the news article...")
        news_body = st.text_area("Full Article Content", height=240, placeholder="Paste the full news article text here...")
        analyze_btn = st.button("🚀 Analyze Credibility", type="primary", use_container_width=True)

    with col2:
        st.markdown("### How It Works")
        st.markdown("""
        1. **Text Normalization**: Removes URLs, HTML tags, punctuation, and wire-service datelines.
        2. **Lemmatization**: Reduces words to root dictionary forms via NLTK WordNet.
        3. **TF-IDF Vectorization**: Extracts unigram & bigram weights.
        4. **Soft-Voting Classification**: Aggregates probability scores from Logistic Regression, Random Forest, and XGBoost.
        """)

    if analyze_btn:
        if not news_title.strip() and not news_body.strip():
            st.warning("Please enter a news headline or article body to analyze.")
        else:
            with st.spinner("Running NLP preprocessing and Ensemble inference..."):
                cleaned_raw = remove_dateline_leakage(news_body)
                full_text = f"{news_title} {cleaned_raw}"
                processed = clean_and_lemmatize(full_text)
                vec = tfidf.transform([processed])

                pred = ensemble.predict(vec)[0]
                proba = ensemble.predict_proba(vec)[0]
                fake_prob = round(proba[0] * 100, 2)
                real_prob = round(proba[1] * 100, 2)

                st.markdown("---")
                res_col1, res_col2, res_col3 = st.columns([1.4, 1, 1])

                with res_col1:
                    if pred == 1:
                        st.success(f"### ✅ VERDICT: REAL / CREDIBLE NEWS")
                    else:
                        st.error(f"### 🚨 VERDICT: LIKELY FAKE NEWS")

                with res_col2:
                    st.metric("Real News Probability", f"{real_prob}%")
                with res_col3:
                    st.metric("Fake News Probability", f"{fake_prob}%")

                # Explainability Section
                fake_signals, real_signals = explain_prediction(vec)
                st.subheader("🔎 Explainable AI: Key Linguistic Signals Detected")
                sig_col1, sig_col2 = st.columns(2)
                with sig_col1:
                    st.markdown("**🚩 Words/Phrases Pushing Toward FAKE:**")
                    if fake_signals:
                        for word, score in fake_signals:
                            st.write(f"- `{word}` (impact: {abs(score):.3f})")
                    else:
                        st.write("No strong fake-news indicators detected.")
                with sig_col2:
                    st.markdown("**🛡️ Words/Phrases Pushing Toward REAL:**")
                    if real_signals:
                        for word, score in real_signals:
                            st.write(f"- `{word}` (impact: {score:.3f})")
                    else:
                        st.write("No strong real-news indicators detected.")

with tab2:
    st.subheader("Test on Unseen Holdout Articles")
    try:
        sample_df = pd.read_csv("manual_testing.csv")
        selected_idx = st.selectbox(
            "Choose an unseen test article:",
            options=sample_df.index,
            format_func=lambda i: f"[{'REAL' if sample_df.loc[i, 'label']==1 else 'FAKE'}] {sample_df.loc[i, 'title'][:85]}..."
        )
        selected_row = sample_df.loc[selected_idx]
        st.text_input("Selected Title", value=selected_row['title'], disabled=True)
        st.text_area("Selected Text", value=selected_row['text'], height=180, disabled=True)

        if st.button("Run Prediction on Sample Article"):
            cleaned_raw = remove_dateline_leakage(selected_row['text'])
            processed = clean_and_lemmatize(f"{selected_row['title']} {cleaned_raw}")
            vec = tfidf.transform([processed])
            pred = ensemble.predict(vec)[0]
            proba = ensemble.predict_proba(vec)[0]
            st.info(f"**Model Prediction:** {'REAL NEWS' if pred == 1 else 'FAKE NEWS'} ({proba[pred]*100:.2f}% confidence) | **Ground Truth:** {'REAL NEWS' if selected_row['label'] == 1 else 'FAKE NEWS'}")
    except FileNotFoundError:
        st.warning("`manual_testing.csv` not found in repository.")

with tab3:
    st.subheader("Model Performance Evaluation (Test Set)")
    try:
        bench_df = pd.read_csv("model_comparison.csv")
        st.dataframe(bench_df, use_container_width=True)
        st.bar_chart(bench_df.set_index("Model")[["Accuracy (%)", "F1-Score (%)"]])
    except FileNotFoundError:
        st.warning("`model_comparison.csv` not found in repository.")
