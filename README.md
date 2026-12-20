# FAKE NEWS DETECTOR

AI-powered News Analysis using Natural Language Processing and Machine Learning.

> **Important Disclaimer:** This is a statistical text-classification system, **not** an independent fact-verification or truth-checking system. Predictions reflect patterns learned from the training dataset and must not be treated as definitive proof of truth or falsehood.

---

## 1. Project Introduction & Problem Statement

The rapid spread of online misinformation makes automated linguistic screening tools useful for flagging suspicious news content. This project frames fake news detection as a supervised binary text classification problem (`REAL` vs. `FAKE`) built with clean, modular software architecture, reproducible ML experiments, and a dark-themed interactive Streamlit dashboard.

---

## 2. Key Features

- **Automated Dataset Management:** Supports single CSVs or ISOT `True.csv` + `Fake.csv` splits, with schema validation, missing-value handling, duplicate removal, label normalization, and corpus statistics.
- **Consistent Artifact-Free NLP Preprocessing:** Reusable `TextPreprocessor` Scikit-learn transformer performing HTML/URL/email/handle removal, typographic quote normalization, wire-service dateline & publisher boilerplate stripping (preventing source-identity shortcuts like `(Reuters)` or `Getty Images`), Unicode accent folding, lowercase normalization, tokenization, stopword removal, and WordNet lemmatization.
- **Leakage-Free TF-IDF Feature Extraction:** `TfidfVectorizer` (unigrams & bigrams, sublinear TF scaling) fitted strictly on training splits inside a Scikit-learn `Pipeline`.
- **Multi-Model Comparison:** Trains and compares **Logistic Regression**, **Multinomial Naive Bayes**, and **Linear Support Vector Machine (LinearSVC)** on identical stratified train/test splits (`random_state=42`), dynamically selecting and persisting the best model via `joblib` with SHA-256 integrity verification.
- **Comprehensive Evaluation:** Computes Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix, and generates dark-themed evaluation charts (`class_distribution.png`, `model_comparison.png`, `confusion_matrix_best.png`, `roc_curve.png`).
- **Live 10-Source Trusted Web Screening Agent:** Concurrently queries **10 predefined authoritative outlets** (Reuters, AP News, BBC News, The Guardian, NPR, Variety, The Hollywood Reporter, IGN, The Verge, and Snopes) via site-scoped RSS + `BeautifulSoup` excerpt extraction, evaluates relevance and negation/debunk stance, and rectifies standalone ML false positives or false negatives.
- **Website-Grade Hybrid Streamlit UI:** Query-first dark-themed verification interface (`Verify News`, `Trusted Sources (10)`, `Model & Evaluation`, `About`) with one-click example queries, a 10-source live status matrix, clickable trusted evidence cards, and transparent ML decision-score + n-gram explanations.

---

## 3. Technology Stack

- **Core:** Python 3, Pandas, NumPy
- **NLP & ML:** NLTK, Scikit-learn, Joblib
- **Visualization:** Matplotlib, Seaborn
- **Web UI & Live Screening:** Streamlit, Requests, BeautifulSoup4
- **Testing:** Pytest

---

## 4. Project Architecture

```text
Fake nerws detector/
│
├── .streamlit/
│   └── config.toml                # Streamlit dark theme configuration
├── .vscode/
│   └── settings.json              # VS Code Python & pytest settings
├── app.py                         # Streamlit dashboard entry point
├── config.py                      # Centralized paths, hyperparameters, constants
├── requirements.txt               # Project dependencies
├── README.md                      # Project documentation
│
├── data/
│   ├── raw/                       # Raw dataset CSVs (True.csv, Fake.csv)
│   ├── processed/                 # Cleaned CSV & dataset_stats.json
│   └── nltk_data/                 # Local NLTK corpora (stopwords, wordnet, punkt_tab)
│
├── models/
│   ├── fake_news_model.pkl        # Persisted best sklearn Pipeline
│   ├── fake_news_model.pkl.sha256 # SHA-256 checksum for integrity verification
│   └── model_metadata.json        # Training metadata & measured metrics
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py             # Dataset loading, validation, cleaning, stats
│   ├── download_dataset.py        # Public ISOT dataset downloader
│   ├── preprocessing.py           # NLP cleaning & TextPreprocessor transformer
│   ├── feature_extraction.py      # Configurable TF-IDF vectorizer builder
│   ├── train.py                   # Training, comparison, & model persistence
│   ├── evaluation.py              # Metrics, plots, JSON & Markdown reports
│   ├── predict.py                 # Safe model loading, input validation, inference
│   ├── web_verifier.py            # 10-source trusted web screening & BeautifulSoup scraper
│   └── hybrid_analyzer.py         # Hybrid ML + trusted-source verdict fusion engine
│
├── dashboard/
│   ├── __init__.py
│   └── components.py              # Dark-themed UI cards, badges, & helpers
│
├── notebooks/
│   └── experimentation.ipynb      # Reproducible experimentation notebook
│
├── tests/
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_training.py
│   ├── test_prediction.py
│   └── test_web_verifier.py
│
└── reports/
    └── evaluation/                # Generated evaluation charts & reports
```

---

## 5. Dataset Source

This project uses the **WELFake Multi-Publisher Fake News Dataset** (Verma et al., *IEEE Transactions on Computational Social Systems*, 2021 — 72,134 articles merging **Kaggle, McIntire, Reuters/ISOT, and BuzzFeed Political** to prevent single-publisher bias):
- Official Zenodo release: https://zenodo.org/records/4561253
- Fast Parquet mirror used by `src/download_dataset.py`: https://huggingface.co/datasets/davanstrien/WELFake (labels explicitly verified during download and normalized to canonical `REAL` / `FAKE` strings in `data/raw/fake_news_dataset.csv`)
- `src/data_loader.py` also supports ISOT `True.csv` + `Fake.csv` or any custom CSV via `--dataset`.

---

## 6. Installation & Environment Setup (Windows PowerShell)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. Download and verify the WELFake multi-publisher dataset into data/raw/
python -m src.download_dataset
```

---

## 7. Training & Evaluation

Run the reproducible training, model comparison, and evaluation pipeline:

```powershell
python -m src.train
```

This will:
1. Load and deduplicate the dataset into `data/processed/cleaned_news.csv`.
2. Perform a stratified 80/20 train/test split (`random_state=42`).
3. Fit TF-IDF strictly on training data and train Logistic Regression, Multinomial Naive Bayes, and Linear SVM.
4. Save the best-performing `Pipeline` to `models/fake_news_model.pkl`, its SHA-256 digest to `models/fake_news_model.pkl.sha256`, and training metadata to `models/model_metadata.json`.
5. Generate evaluation charts and reports in `reports/evaluation/`.

---

## 8. Running the Application

Start the Streamlit dashboard:

```powershell
streamlit run app.py
```

---

## 9. Running Tests

Execute the automated `pytest` suite:

```powershell
python -m pytest -v
```

---

## 10. Model Evaluation Methodology & Measured Results

Models are evaluated on the held-out stratified 20% test split (12,736 articles from 63,676 deduplicated WELFake articles; 8,458 duplicates/empty records removed before splitting) using Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix. Wire-service datelines, publisher suffixes, and scraper boilerplate are stripped in preprocessing, and linear models use `fit_intercept=False` on L2-normalized TF-IDF vectors to prevent negative intercept bias against shorter or out-of-domain real articles.

### Reproducible Test-Set Comparison (`python -m src.train`)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.9343 | 0.9350 | 0.9454 | 0.9402 | 0.9839 |
| Multinomial Naive Bayes | 0.8657 | 0.8952 | 0.8543 | 0.8742 | 0.9358 |
| **Linear Support Vector Machine** *(Selected)* | **0.9437** | **0.9452** | **0.9521** | **0.9487** | **0.9873** |

**Selected Model Confusion Matrix (12,736 test articles):**
- True Negatives (FAKE → FAKE): `5,394`
- False Positives (FAKE → REAL): `384`
- False Negatives (REAL → FAKE): `333`
- True Positives (REAL → REAL): `6,625`

### Error Analysis Considerations
- **False Positives (FAKE predicted as REAL):** Misleading or fabricated content is presented as likely authentic, risking misinformation spread.
- **False Negatives (REAL predicted as FAKE):** Legitimate journalism is wrongly flagged as fake. In automated moderation or news-ranking systems, false negatives can cause wrongful suppression of factual reporting and erode public trust in both credible news outlets and the detection tool.

---

## 11. Screenshots & Evaluation Visualizations

The dark-themed Streamlit dashboard (`streamlit run app.py`) includes four sections:
1. **Home Dashboard:** Live system status, corpus counts, class distribution chart, selected model, and test-set metrics loaded directly from `models/model_metadata.json`.
2. **News Analysis:** Headline + article input, `Analyze News` / `Clear` controls, color-coded REAL (green) / FAKE (red) prediction card, honest probability or SVM decision margin score, top contributing TF-IDF n-grams, and fact-checking disclaimer.
3. **Model Performance:** Multi-model comparison table and chart, confusion matrix heatmap, ROC curves, detailed classification reports, and false-positive/false-negative error analysis.
4. **About Project:** Problem statement, NLP pipeline, ML algorithms, and explicit limitations.

### Generated Evaluation Charts

![Dataset Class Distribution](reports/evaluation/class_distribution.png)

![Classifier Performance Comparison](reports/evaluation/model_comparison.png)

![Confusion Matrix — Best Model](reports/evaluation/confusion_matrix_best.png)

![ROC Curves](reports/evaluation/roc_curve.png)

---

## 12. Limitations & Future Improvements

### Limitations
- **Style vs. Factuality:** TF-IDF + linear models learn lexical and stylistic patterns, not factual truth.
- **Domain & Temporal Drift:** Trained on the multi-publisher WELFake corpus; performance may still degrade on unseen topics, satire, or newer writing styles.

### Future Improvements
- Cross-dataset evaluation (e.g., WELFake, LIAR) for stronger domain generalization.
- Probability calibration (`CalibratedClassifierCV`) when Linear SVM is selected.
- Transformer-based embeddings or retrieval-augmented fact-checking integration.

