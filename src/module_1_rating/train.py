"""
Module 1: Rating prediction training.
TF-IDF + Linear classifier for 5-class (or 3-class) star rating prediction.
"""
import argparse
import json
import pickle
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt


def load_data(input_path: str) -> pd.DataFrame:
    """Load processed data."""
    return pd.read_parquet(input_path)


def prepare_labels(df: pd.DataFrame, num_classes: int = 5) -> pd.Series:
    """Prepare labels for classification."""
    if num_classes == 5:
        return df["overall"].astype(int)
    elif num_classes == 3:
        return df["overall"].apply(lambda x: 0 if x <= 2 else (1 if x == 3 else 2))
    else:
        raise ValueError(f"num_classes must be 3 or 5, got {num_classes}")


def create_feature_matrix(texts, vectorizer=None, fit=True, max_features=10000, ngram_range=(1, 2)):
    """Create TF-IDF feature matrix."""
    if vectorizer is None:
        vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, stop_words="english")
    
    if fit:
        X = vectorizer.fit_transform(texts)
    else:
        X = vectorizer.transform(texts)
    
    return X, vectorizer


def train_model(X_train, y_train, seed=42, use_smote=False, use_undersample=False):
    """Train logistic regression classifier with optional SMOTE."""
    
    if use_smote:
        from imblearn.over_sampling import SMOTE
        print("Applying SMOTE oversampling...")
        smote = SMOTE(random_state=seed)
        X_train, y_train = smote.fit_resample(X_train, y_train)
        print(f"After SMOTE: {X_train.shape[0]} samples")
    
    if use_undersample:
        from imblearn.under_sampling import RandomUnderSampler
        print("Applying undersampling...")
        rus = RandomUnderSampler(random_state=seed)
        X_train, y_train = rus.fit_resample(X_train, y_train)
        print(f"After undersample: {X_train.shape[0]} samples")
    
    model = LogisticRegression(max_iter=1000, random_state=seed, class_weight="balanced")
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X, y) -> dict:
    """Evaluate model and return metrics."""
    y_pred = model.predict(X)
    return {
        "accuracy": accuracy_score(y, y_pred),
        "macro_f1": f1_score(y, y_pred, average="macro"),
        "weighted_f1": f1_score(y, y_pred, average="weighted"),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist()
    }


def save_confusion_matrix_plot(cm, labels, path):
    """Save confusion matrix as image."""
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i][j], ha="center", va="center")
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def run_training(input_path, outdir, num_classes=5, max_features=10000, seed=42, sample_size=None, use_smote=False, use_undersample=False):
    """Run full training pipeline."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading data from {input_path}")
    df = load_data(input_path)
    
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=seed)
        print(f"Sampled {sample_size} rows")
    
    y = prepare_labels(df, num_classes)
    texts = df["text"]
    
    X_train_text, X_temp_text, y_train, y_temp = train_test_split(texts, y, test_size=0.2, random_state=seed, stratify=y)
    X_val_text, X_test_text, y_val, y_test = train_test_split(X_temp_text, y_temp, test_size=0.5, random_state=seed, stratify=y_temp)
    
    print(f"Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}")
    
    print("Creating TF-IDF features...")
    X_train, vectorizer = create_feature_matrix(X_train_text, max_features=max_features)
    X_val, _ = create_feature_matrix(X_val_text, vectorizer=vectorizer, fit=False)
    X_test, _ = create_feature_matrix(X_test_text, vectorizer=vectorizer, fit=False)
    
    print("Training model...")
    model = train_model(X_train, y_train, seed, use_smote=use_smote, use_undersample=use_undersample)
    
    print("Evaluating...")
    train_metrics = evaluate_model(model, X_train, y_train)
    val_metrics = evaluate_model(model, X_val, y_val)
    test_metrics = evaluate_model(model, X_test, y_test)
    
    print(f"Train Accuracy: {train_metrics['accuracy']:.4f}, Macro-F1: {train_metrics['macro_f1']:.4f}")
    print(f"Val   Accuracy: {val_metrics['accuracy']:.4f}, Macro-F1: {val_metrics['macro_f1']:.4f}")
    print(f"Test  Accuracy: {test_metrics['accuracy']:.4f}, Macro-F1: {test_metrics['macro_f1']:.4f}")
    
    config = {"input_path": str(input_path), "num_classes": num_classes, "max_features": max_features, "seed": seed, "sample_size": sample_size, "use_smote": use_smote, "use_undersample": use_undersample, "timestamp": datetime.now().isoformat()}
    with open(outdir / "run_config.json", "w") as f:
        json.dump(config, f, indent=2)
    
    metrics = {"train": train_metrics, "val": val_metrics, "test": test_metrics}
    with open(outdir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    labels = list(range(1, num_classes + 1)) if num_classes == 5 else ["Neg", "Neu", "Pos"]
    save_confusion_matrix_plot(test_metrics["confusion_matrix"], labels, outdir / "confusion_matrix.png")
    
    with open(outdir / "model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(outdir / "vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    
    print(f"Results saved to {outdir}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--num_classes", type=int, default=5)
    parser.add_argument("--max_features", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample_size", type=int, default=None)
    parser.add_argument("--use_smote", action="store_true")
    parser.add_argument("--use_undersample", action="store_true")
    args = parser.parse_args()
    run_training(args.input, args.outdir, args.num_classes, args.max_features, args.seed, args.sample_size, args.use_smote, args.use_undersample)
