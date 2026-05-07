# Phishing Email Detection — ML Baselines

Binary classification (ham = 0, spam = 1) on the SpamAssassin public corpus.  
Compares four classical TF-IDF models against a fine-tuned DistilBERT, tracked with MLflow.

## Dataset

[SpamAssassin Public Corpus](https://spamassassin.apache.org/old/publiccorpus/)

| Split | Count |
|-------|-------|
| easy_ham | 2,501 |
| hard_ham | 249 |
| spam | 473 |
| **Total** | **3,223** |

Download the three archives and extract them into `data/` before running:

```bash
curl -o data/20030228_easy_ham.tar.bz2 https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham.tar.bz2
curl -o data/20030228_hard_ham.tar.bz2 https://spamassassin.apache.org/old/publiccorpus/20030228_hard_ham.tar.bz2
curl -o data/20030228_spam.tar.bz2     https://spamassassin.apache.org/old/publiccorpus/20030228_spam.tar.bz2
tar -xjf data/20030228_easy_ham.tar.bz2 -C data/
tar -xjf data/20030228_hard_ham.tar.bz2 -C data/
tar -xjf data/20030228_spam.tar.bz2    -C data/
```

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install torch transformers scikit-learn pandas numpy tqdm requests beautifulsoup4 mlflow
```

## Scripts

| Script | What it does |
|--------|-------------|
| `preprocess.py` | Parses raw emails, strips headers, saves `data/emails.csv` |
| `baselines.py` | TF-IDF + 4 classical models → `results/classical_results.csv` |
| `distilbert_baseline.py` | Fine-tunes DistilBERT → `results/distilbert_results.csv` |
| `baselines_mlflow.py` | All 5 models in one script, every run logged to MLflow |
| `compare_results.py` | Prints final comparison table from saved CSVs |

## Run order

```bash
python preprocess.py
python baselines_mlflow.py      # logs all 5 models to MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open http://127.0.0.1:5000 to explore runs.

## Results

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|----|
| Logistic Regression | 0.9628 | 0.9637 | 0.9628 | 0.9607 |
| SVM (Linear) | 0.9752 | 0.9749 | 0.9752 | 0.9749 |
| Random Forest | 0.9752 | 0.9759 | 0.9752 | 0.9742 |
| Gradient Boosting | 0.9736 | 0.9735 | 0.9736 | 0.9730 |
| **DistilBERT** | **0.9829** | **0.9830** | **0.9829** | **0.9830** |

80/20 stratified split · random_state=42 · weighted metrics · MPS (Apple Silicon M2)
