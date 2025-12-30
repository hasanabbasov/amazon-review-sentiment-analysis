"""
Module 3: Query functions for retrieval.
"""
import argparse
import json
import pickle
import numpy as np
from pathlib import Path


def load_query_resources(index_dir):
    """Load all resources needed for querying."""
    import faiss
    
    index_dir = Path(index_dir)
    
    index = faiss.read_index(str(index_dir / "index.faiss"))
    
    with open(index_dir / "asin_maps.json") as f:
        maps = json.load(f)
    
    asin_to_idx = maps["asin_to_idx"]
    idx_to_asin = {int(k): v for k, v in maps["idx_to_asin"].items()}
    
    product_embeddings = np.load(index_dir / "product_embeddings.npy")
    
    return index, asin_to_idx, idx_to_asin, product_embeddings


def query_by_asin(asin, index, asin_to_idx, idx_to_asin, product_embeddings, top_k=10):
    """Find similar products by ASIN."""
    if asin not in asin_to_idx:
        return {"error": f"ASIN {asin} not found"}
    
    idx = asin_to_idx[asin]
    query_vec = product_embeddings[idx:idx+1].astype(np.float32)
    
    distances, indices = index.search(query_vec, top_k + 1)
    
    results = []
    for dist, i in zip(distances[0], indices[0]):
        if i != idx:  # Exclude self
            results.append({"asin": idx_to_asin[i], "score": float(dist)})
    
    return {"query_asin": asin, "similar_products": results[:top_k]}


def query_by_text(text, vectorizer_path, svd_path, index, idx_to_asin, top_k=10):
    """Find products by text query (requires vectorizer and SVD model)."""
    with open(vectorizer_path, "rb") as f:
        vectorizer = pickle.load(f)
    with open(svd_path, "rb") as f:
        svd = pickle.load(f)
    
    tfidf = vectorizer.transform([text])
    query_vec = svd.transform(tfidf).astype(np.float32)
    
    # Normalize
    norm = np.linalg.norm(query_vec)
    if norm > 0:
        query_vec = query_vec / norm
    
    distances, indices = index.search(query_vec, top_k)
    
    results = []
    for dist, i in zip(distances[0], indices[0]):
        results.append({"asin": idx_to_asin[i], "score": float(dist)})
    
    return {"query_text": text[:100], "matching_products": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--asin", help="Query by ASIN")
    parser.add_argument("--text", help="Query by text")
    parser.add_argument("--index_dir", required=True)
    parser.add_argument("--top_k", type=int, default=10)
    args = parser.parse_args()
    
    index, asin_to_idx, idx_to_asin, product_embeddings = load_query_resources(args.index_dir)
    
    if args.asin:
        result = query_by_asin(args.asin, index, asin_to_idx, idx_to_asin, product_embeddings, args.top_k)
        print(json.dumps(result, indent=2))
    elif args.text:
        print("Text query requires vectorizer and SVD paths. Use evaluate.py for full text search.")
