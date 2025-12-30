"""
Module 3: Build review and product embeddings.
"""
import argparse
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


def build_review_embeddings(texts, max_features=10000, n_components=256):
    """Build TF-IDF + SVD embeddings for reviews."""
    print(f"Building TF-IDF matrix (max_features={max_features})...")
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)
    
    print(f"Reducing to {n_components} dimensions with SVD...")
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    embeddings = svd.fit_transform(tfidf_matrix)
    
    # Normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1
    embeddings = embeddings / norms
    
    print(f"Embeddings shape: {embeddings.shape}")
    return embeddings, vectorizer, svd


def build_product_embeddings(df, review_embeddings, weighting="uniform", alpha=1.0, beta=0.5):
    """
    Aggregate review embeddings to product level.
    
    Args:
        df: DataFrame with asin, verified, log_vote columns
        review_embeddings: numpy array of review embeddings
        weighting: "uniform" or "weighted"
        alpha: weight for verified flag
        beta: weight for log_vote
    """
    df = df.copy()
    df["emb_idx"] = range(len(df))
    
    product_embeddings = {}
    asin_to_idx = {}
    
    for asin, group in df.groupby("asin"):
        indices = group["emb_idx"].values
        embs = review_embeddings[indices]
        
        if weighting == "weighted":
            weights = 1 + alpha * group["verified"].values + beta * group["log_vote"].values
            weights = weights / weights.sum()
            product_emb = np.average(embs, axis=0, weights=weights)
        else:
            product_emb = embs.mean(axis=0)
        
        # Normalize
        norm = np.linalg.norm(product_emb)
        if norm > 0:
            product_emb = product_emb / norm
        
        idx = len(product_embeddings)
        product_embeddings[asin] = product_emb
        asin_to_idx[asin] = idx
    
    # Convert to array
    n_products = len(product_embeddings)
    dim = review_embeddings.shape[1]
    product_matrix = np.zeros((n_products, dim))
    idx_to_asin = {}
    
    for asin, idx in asin_to_idx.items():
        product_matrix[idx] = product_embeddings[asin]
        idx_to_asin[idx] = asin
    
    print(f"Product embeddings: {n_products} products, {dim} dimensions")
    return product_matrix, asin_to_idx, idx_to_asin


def run_build_embeddings(input_path, outdir, n_components=256, max_features=10000, weighting="uniform", sample_size=None):
    """Build and save embeddings."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading data from {input_path}")
    df = pd.read_parquet(input_path)
    
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
        print(f"Sampled {sample_size} rows")
    
    # Build review embeddings
    review_embeddings, vectorizer, svd = build_review_embeddings(df["text"], max_features, n_components)
    
    # Build product embeddings
    product_matrix, asin_to_idx, idx_to_asin = build_product_embeddings(df, review_embeddings, weighting)
    
    # Save
    np.save(outdir / "review_embeddings.npy", review_embeddings)
    np.save(outdir / "product_embeddings.npy", product_matrix)
    
    with open(outdir / "asin_maps.json", "w") as f:
        json.dump({"asin_to_idx": asin_to_idx, "idx_to_asin": {str(k): v for k, v in idx_to_asin.items()}}, f)
    
    df[["review_id", "asin"]].to_parquet(outdir / "review_asin_map.parquet")
    
    config = {"input_path": str(input_path), "n_components": n_components, "max_features": max_features, "weighting": weighting, "n_reviews": len(df), "n_products": len(asin_to_idx), "timestamp": datetime.now().isoformat()}
    with open(outdir / "embedding_config.json", "w") as f:
        json.dump(config, f, indent=2)
    
    print(f"Saved embeddings to {outdir}")
    return review_embeddings, product_matrix


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n_components", type=int, default=256)
    parser.add_argument("--max_features", type=int, default=10000)
    parser.add_argument("--weighting", default="uniform", choices=["uniform", "weighted"])
    parser.add_argument("--sample_size", type=int, default=None)
    args = parser.parse_args()
    run_build_embeddings(args.input, args.outdir, args.n_components, args.max_features, args.weighting, args.sample_size)
