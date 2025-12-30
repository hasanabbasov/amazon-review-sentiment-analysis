"""
Duplicate detection: exact and near-duplicate.
"""
import hashlib
import pandas as pd
from collections import Counter


def compute_text_hash(text: str) -> str:
    """Compute MD5 hash of text."""
    return hashlib.md5(text.encode('utf-8')).hexdigest()


def add_text_hash(df: pd.DataFrame) -> pd.DataFrame:
    """Add hash column for text_norm."""
    df = df.copy()
    df["text_hash"] = df["text_norm"].apply(compute_text_hash)
    return df


def mark_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Mark exact duplicates based on text_hash."""
    df = df.copy()
    
    # Count occurrences of each hash
    hash_counts = Counter(df["text_hash"])
    df["dup_count"] = df["text_hash"].map(hash_counts)
    
    # Mark duplicates (keep first occurrence as non-duplicate)
    df["is_exact_dup"] = df.duplicated(subset=["text_hash"], keep="first").astype(int)
    
    return df


def find_near_duplicates_lsh(df: pd.DataFrame, threshold: float = 0.8, num_perm: int = 128) -> pd.DataFrame:
    """
    Find near-duplicates using MinHash LSH.
    
    Args:
        df: DataFrame with text_norm column
        threshold: Jaccard similarity threshold
        num_perm: Number of permutations for MinHash
    
    Returns:
        DataFrame with near_dup_group column
    """
    from datasketch import MinHash, MinHashLSH
    
    df = df.copy()
    
    # Create LSH index
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    minhashes = {}
    
    for idx, text in zip(df.index, df["text_norm"]):
        mh = MinHash(num_perm=num_perm)
        for word in text.split():
            mh.update(word.encode('utf-8'))
        minhashes[idx] = mh
        lsh.insert(str(idx), mh)
    
    # Find clusters
    visited = set()
    group_id = 0
    groups = {}
    
    for idx in df.index:
        if idx in visited:
            continue
        
        result = lsh.query(minhashes[idx])
        cluster = [int(r) for r in result]
        
        if len(cluster) > 1:
            for member in cluster:
                if member not in visited:
                    groups[member] = group_id
                    visited.add(member)
            group_id += 1
        else:
            visited.add(idx)
    
    df["near_dup_group"] = df.index.map(lambda x: groups.get(x, -1))
    
    return df


def run_dedup(df: pd.DataFrame, use_lsh: bool = True) -> pd.DataFrame:
    """Run full deduplication pipeline."""
    df = add_text_hash(df)
    df = mark_exact_duplicates(df)
    
    if use_lsh:
        df = find_near_duplicates_lsh(df)
    else:
        df["near_dup_group"] = -1
    
    return df


def get_dedup_stats(df: pd.DataFrame) -> dict:
    """Get deduplication statistics."""
    return {
        "total_reviews": len(df),
        "exact_duplicates": int(df["is_exact_dup"].sum()),
        "exact_dup_rate": float(df["is_exact_dup"].mean()),
        "near_dup_groups": int(df[df["near_dup_group"] >= 0]["near_dup_group"].nunique()),
        "near_dup_reviews": int((df["near_dup_group"] >= 0).sum()),
    }


if __name__ == "__main__":
    from src.pipeline.data_io import read_raw_json
    from src.pipeline.preprocess import run_preprocessing
    from src.config.settings import RAW_DATA_PATH
    
    df = read_raw_json(RAW_DATA_PATH, nrows=5000)
    df = run_preprocessing(df)
    df = run_dedup(df, use_lsh=True)
    
    stats = get_dedup_stats(df)
    for k, v in stats.items():
        print(f"{k}: {v}")
