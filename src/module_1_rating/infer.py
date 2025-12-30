"""
Module 1: Rating prediction inference.
"""
import argparse
import pickle
from pathlib import Path


def load_model(model_path, vectorizer_path=None):
    """Load trained model and vectorizer."""
    model_path = Path(model_path)
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    
    if vectorizer_path is None:
        vectorizer_path = model_path.parent / "vectorizer.pkl"
    with open(vectorizer_path, "rb") as f:
        vectorizer = pickle.load(f)
    
    return model, vectorizer


def predict(text, model, vectorizer):
    """Predict rating for a single text."""
    X = vectorizer.transform([text])
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    return {"text": text, "predicted_rating": int(pred), "probabilities": {i+1: float(p) for i, p in enumerate(proba)}}


def predict_batch(texts, model, vectorizer):
    """Predict ratings for multiple texts."""
    X = vectorizer.transform(texts)
    preds = model.predict(X)
    probas = model.predict_proba(X)
    
    results = []
    for text, pred, proba in zip(texts, preds, probas):
        results.append({"text": text[:100], "predicted_rating": int(pred), "probabilities": {i+1: float(p) for i, p in enumerate(proba)}})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    parser.add_argument("--model_path", required=True)
    args = parser.parse_args()
    
    model, vectorizer = load_model(args.model_path)
    result = predict(args.text, model, vectorizer)
    print(f"Predicted Rating: {result['predicted_rating']}")
    for rating, prob in result['probabilities'].items():
        print(f"  {rating}: {prob:.4f}")
