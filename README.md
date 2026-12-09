# 🛡️ Fake News Detection System using Ensemble Machine Learning & NLP

An end-to-end **Fake News Detection & Credibility Analyzer** built as a Final Year Project using Python, Scikit-Learn, XGBoost, NLTK, and Streamlit.

## 🚀 Key Features
- **Data Leakage Prevention**: Strips source/wire datelines (such as `Reuters` city prefixes) so models learn genuine linguistic and stylistic patterns rather than publisher tags.
- **Advanced NLP Pipeline**: Combines article headlines and body text, normalizes noise/URLs, removes stopwords, and applies WordNet Lemmatization.
- **TF-IDF N-Gram Representation**: Extracts 15,000 unigram and bigram features with sublinear TF scaling.
- **Soft-Voting Ensemble Classifier**: Combines **Logistic Regression**, **Random Forest**, and **XGBoost**, achieving **98.89% accuracy** and **0.9995 ROC-AUC**.
- **Explainable AI (XAI)**: Displays token-level feature contributions explaining why an article is classified as Fake or Real.

## 📁 Repository Structure
- `app.py` — Interactive Streamlit web application
- `fake_news_ensemble.pkl` — Serialized Soft-Voting Ensemble model
- `tfidf_vectorizer.pkl` — Fitted TF-IDF (1,2)-gram vectorizer
- `lr_explainer.pkl` — Logistic Regression weights for token-level explainability
- `manual_testing.csv` — 20 unseen holdout articles for live demo testing
- `model_comparison.csv` — Evaluation metrics across 6 classifiers
- `requirements.txt` — Python dependencies for Streamlit Community Cloud

## 🌐 Live Deployment
Deploy directly from this GitHub repository using [Streamlit Community Cloud](https://share.streamlit.io/) with `app.py` as the main file path.


https://gaztvp2zuctvmilkwzxgmu.streamlit.app/
