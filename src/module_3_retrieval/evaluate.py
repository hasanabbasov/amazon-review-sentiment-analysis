"""
Module 3: Evaluate retrieval performance.
"""
import argparse
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd


def compute_recall_at_k(ranks, k):
    """Compute Recall@K: fraction of queries where correct item is in top-K."""
    return np.mean([1 if r <= k else 0 for r in ranks])


def compute_mrr(ranks):
    """Compute Mean Reciprocal Rank."""
    return np.mean([1.0 / r for r in ranks])


def run_evaluation(input_path, index_dir, outdir, sample_size=None):
    """
    Self-retrieval evaluation: For each review, check if its product (ASIN)
    appears in top-K results when querying with the review embedding.
    """
    import faiss
    
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    index_dir = Path(index_dir)
    
    print(f"Loading data from {input_path}")
    df = pd.read_parquet(input_path)
    
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
        print(f"Sampled {sample_size} rows for evaluation")
    
    print("Loading embeddings and index...")
    review_embeddings = np.load(index_dir / "review_embeddings.npy")
    
    with open(index_dir / "asin_maps.json") as f:
        maps = json.load(f)
    asin_to_idx = maps["asin_to_idx"]
    idx_to_asin = {int(k): v for k, v in maps["idx_to_asin"].items()}
    
    index = faiss.read_index(str(index_dir / "index.faiss"))
    
    # Ensure we have matching data
    if len(df) > len(review_embeddings):
        df = df.iloc[:len(review_embeddings)]
    
    print(f"Running self-retrieval evaluation on {len(df)} reviews...")
    
    K_values = [1, 5, 10, 20]
    ranks = []
    
    for i, row in df.iterrows():
        if i >= len(review_embeddings):
            break
        
        query_vec = review_embeddings[i:i+1].astype(np.float32)
        true_asin = row["asin"]
        
        if true_asin not in asin_to_idx:
            continue
        
        true_idx = asin_to_idx[true_asin]
        
        # Search more to find rank
        distances, indices = index.search(query_vec, min(100, index.ntotal))
        
        try:
            rank = list(indices[0]).index(true_idx) + 1
        except ValueError:
            rank = 101  # Not found in top 100
        
        ranks.append(rank)
        
        if (i + 1) % 10000 == 0:
            print(f"  Processed {i + 1} reviews...")
    
    # Compute metrics
    metrics = {
        "n_evaluated": len(ranks),
        "mrr": compute_mrr(ranks)
    }
    
    for k in K_values:
        metrics[f"recall@{k}"] = compute_recall_at_k(ranks, k)
    
    metrics["timestamp"] = datetime.now().isoformat()
    
    print("\nRetrieval Metrics:")
    for k, v in metrics.items():
        if k != "timestamp":
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    
    with open(outdir / "retrieval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    print(f"Saved metrics to {outdir}/retrieval_metrics.json")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--index_dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--sample_size", type=int, default=None)
    args = parser.parse_args()
    run_evaluation(args.input, args.index_dir, args.outdir, args.sample_size)
