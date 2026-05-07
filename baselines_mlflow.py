import os
import tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay
)
from tqdm import tqdm

EXPERIMENT_NAME = "phishing-detection-baselines"


# ── helpers ──────────────────────────────────────────────────────────────────

def save_confusion_matrix(y_true, y_pred, model_name):
    """Save a confusion-matrix PNG to a temp dir and return the path."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Ham", "Spam"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    tmp_dir = tempfile.mkdtemp()
    path = os.path.join(tmp_dir, "confusion_matrix.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return tmp_dir  # log the whole dir so the PNG is visible in the artifact browser


def compute_metrics(y_true, y_pred):
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall":    recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1":        f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


# ── classical models ──────────────────────────────────────────────────────────

def run_classical(model, params: dict, model_name: str,
                  X_train, X_test, y_train, y_test):
    print(f"\n[MLflow] Starting run: {model_name}")
    with mlflow.start_run(run_name=model_name):
        mlflow.set_tag("model_name", model_name)
        mlflow.set_tag("model_type", "classical")

        mlflow.log_params(params)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        metrics = compute_metrics(y_test, y_pred)
        mlflow.log_metrics(metrics)

        artifact_dir = save_confusion_matrix(y_test, y_pred, model_name)
        mlflow.log_artifacts(artifact_dir, artifact_path="confusion_matrix")

        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1:        {metrics['f1']:.4f}")

    return {**{"Model": model_name}, **metrics}


# ── DistilBERT ────────────────────────────────────────────────────────────────

class EmailDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            str(self.texts[idx]),
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels":         torch.tensor(self.labels[idx], dtype=torch.long),
        }


def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="  Training", leave=False):
        optimizer.zero_grad()
        out = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            labels=batch["labels"].to(device),
        )
        out.loss.backward()
        optimizer.step()
        total_loss += out.loss.item()
    return total_loss / len(loader)


def eval_distilbert(model, loader, device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="  Evaluating", leave=False):
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            trues.extend(batch["labels"].numpy())
    return trues, preds


def run_distilbert(X_train, X_test, y_train, y_test, device):
    model_name = "DistilBERT"
    hparams = {
        "model": "distilbert-base-uncased",
        "epochs": 3,
        "batch_size": 16,
        "learning_rate": 2e-5,
        "max_length": 256,
    }

    print(f"\n[MLflow] Starting run: {model_name}  (device={device})")
    with mlflow.start_run(run_name=model_name):
        mlflow.set_tag("model_name", model_name)
        mlflow.set_tag("model_type", "transformer")
        mlflow.set_tag("device", str(device))
        mlflow.log_params(hparams)

        tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
        model = DistilBertForSequenceClassification.from_pretrained(
            "distilbert-base-uncased", num_labels=2
        ).to(device)

        train_loader = DataLoader(
            EmailDataset(X_train, y_train, tokenizer, 256), batch_size=16, shuffle=True
        )
        test_loader = DataLoader(
            EmailDataset(X_test, y_test, tokenizer, 256), batch_size=16, shuffle=False
        )

        optimizer = AdamW(model.parameters(), lr=2e-5)

        for epoch in range(hparams["epochs"]):
            loss = train_epoch(model, train_loader, optimizer, device)
            mlflow.log_metric("train_loss", loss, step=epoch + 1)
            print(f"  Epoch {epoch+1}/3 — loss: {loss:.4f}")

        y_true, y_pred = eval_distilbert(model, test_loader, device)
        metrics = compute_metrics(y_true, y_pred)
        mlflow.log_metrics(metrics)

        artifact_dir = save_confusion_matrix(y_true, y_pred, model_name)
        mlflow.log_artifacts(artifact_dir, artifact_path="confusion_matrix")

        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1:        {metrics['f1']:.4f}")

    return {**{"Model": model_name}, **metrics}


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 65)
    print("PHISHING DETECTION — MLflow Experiment")
    print("=" * 65)

    mlflow.set_experiment(EXPERIMENT_NAME)

    print("\nLoading data/emails.csv ...")
    df = pd.read_csv("data/emails.csv")
    X, y = df["text"].tolist(), df["label"].tolist()
    print(f"  Samples: {len(df)}  |  Ham: {y.count(0)}  |  Spam: {y.count(1)}")

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"  Train: {len(X_train_raw)}  |  Test: {len(X_test_raw)}")

    print("\nBuilding TF-IDF features (max_features=10 000) ...")
    vec = TfidfVectorizer(max_features=10_000)
    X_train_tfidf = vec.fit_transform(X_train_raw)
    X_test_tfidf  = vec.transform(X_test_raw)

    tfidf_base = {
        "vectorizer": "tfidf",
        "max_features": 10_000,
        "train_size": len(X_train_raw),
        "test_size": len(X_test_raw),
        "random_state": 42,
    }

    classical_configs = [
        (
            LogisticRegression(max_iter=1000, random_state=42),
            {**tfidf_base, "max_iter": 1000, "solver": "lbfgs"},
            "Logistic Regression",
        ),
        (
            LinearSVC(random_state=42),
            {**tfidf_base, "kernel": "linear", "C": 1.0},
            "SVM (Linear)",
        ),
        (
            RandomForestClassifier(n_estimators=100, random_state=42),
            {**tfidf_base, "n_estimators": 100, "max_features": "sqrt"},
            "Random Forest",
        ),
        (
            GradientBoostingClassifier(n_estimators=100, random_state=42),
            {**tfidf_base, "n_estimators": 100, "learning_rate": 0.1},
            "Gradient Boosting",
        ),
    ]

    print("\n" + "=" * 65)
    print("CLASSICAL MODELS")
    print("=" * 65)
    all_results = []
    for model_obj, params, name in classical_configs:
        result = run_classical(
            model_obj, params, name,
            X_train_tfidf, X_test_tfidf, y_train, y_test,
        )
        all_results.append(result)

    print("\n" + "=" * 65)
    print("DISTILBERT")
    print("=" * 65)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"  Device: {device}")
    result = run_distilbert(X_train_raw, X_test_raw, y_train, y_test, device)
    all_results.append(result)

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)
    summary = pd.DataFrame(all_results)
    for col in ["accuracy", "precision", "recall", "f1"]:
        summary[col] = summary[col].map(lambda x: f"{x:.4f}")
    print(summary.to_string(index=False))

    os.makedirs("results", exist_ok=True)
    summary.to_csv("results/mlflow_all_results.csv", index=False)
    print("\nAll results saved to results/mlflow_all_results.csv")
    print(f"MLflow tracking URI: {mlflow.get_tracking_uri()}")
    print("=" * 65)


if __name__ == "__main__":
    main()
