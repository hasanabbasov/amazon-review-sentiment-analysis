"""
Module 3: Build FAISS index for fast similarity search.
"""
import argparse
import numpy as np
from pathlib import Path


def build_faiss_index(embeddings, index_type="flat"):
    """Build FAISS index from embeddings."""
    import faiss
    
    dim = embeddings.shape[1]
    
    if index_type == "flat":
        index = faiss.IndexFlatIP(dim)  # Inner product (cosine for normalized vectors)
    else:
        raise ValueError(f"Unknown index type: {index_type}")
    
    # Ensure float32
    embeddings = embeddings.astype(np.float32)
    index.add(embeddings)
    
    print(f"Built FAISS index with {index.ntotal} vectors, dim={dim}")
    return index


def save_index(index, path):
    """Save FAISS index to file."""
    import faiss
    faiss.write_index(index, str(path))
    print(f"Saved index to {path}")


def load_index(path):
    """Load FAISS index from file."""
    import faiss
    return faiss.read_index(str(path))


def run_build_index(emb_path, outdir):
    """Build and save FAISS index."""
    outdir = Path(outdir)
    
    print(f"Loading embeddings from {emb_path}")
    embeddings = np.load(emb_path)
    
    index = build_faiss_index(embeddings)
    save_index(index, outdir / "index.faiss")
    
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb", required=True, help="Path to product_embeddings.npy")
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()
    run_build_index(args.emb, args.outdir)
