"""
Module 2: Quality Control - duplicate/anomaly detection.
"""
import argparse
import json
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np


def compute_short_text_flag(df: pd.DataFrame, min_words: int = 5) -> pd.DataFrame:
    """Flag very short reviews."""
    df = df.copy()
    df["is_short"] = (df["len_words"] < min_words).astype(int)
    return df


def compute_mismatch_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flag potential rating-text mismatches.
    Very short text with extreme ratings (1 or 5) might be suspicious.
    """
    df = df.copy()
    extreme_rating = df["overall"].isin([1, 5])
    short_text = df["len_words"] < 10
    df["is_mismatch"] = (extreme_rating & short_text).astype(int)
    return df


def compute_qc_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute overall QC score (higher = more suspicious).
    Score = is_short + is_mismatch + is_exact_dup + (near_dup_group >= 0)
    """
    df = df.copy()
    
    near_dup_flag = (df["near_dup_group"] >= 0).astype(int) if "near_dup_group" in df.columns else 0
    exact_dup_flag = df["is_exact_dup"] if "is_exact_dup" in df.columns else 0
    
    df["qc_score"] = (
        df.get("is_short", 0) + 
        df.get("is_mismatch", 0) + 
        exact_dup_flag + 
        near_dup_flag
    )
    return df


def run_qc(input_path: str, outdir: str):
    """Run QC analysis and save results."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading data from {input_path}")
    df = pd.read_parquet(input_path)
    
    print("Computing QC flags...")
    df = compute_short_text_flag(df)
    df = compute_mismatch_flag(df)
    df = compute_qc_score(df)
    
    # Statistics
    stats = {
        "total_reviews": len(df),
        "short_reviews": int(df["is_short"].sum()),
        "mismatch_reviews": int(df["is_mismatch"].sum()),
        "exact_duplicates": int(df.get("is_exact_dup", pd.Series([0])).sum()),
        "near_duplicates": int((df.get("near_dup_group", pd.Series([-1])) >= 0).sum()),
        "high_qc_score": int((df["qc_score"] >= 2).sum()),
        "timestamp": datetime.now().isoformat()
    }
    
    print("QC Statistics:")
    for k, v in stats.items():
        if k != "timestamp":
            print(f"  {k}: {v}")
    
    # Save results
    df[["review_id", "is_short", "is_mismatch", "qc_score"]].to_parquet(outdir / "qc_scores.parquet")
    
    with open(outdir / "summary.json", "w") as f:
        json.dump(stats, f, indent=2)
    
    # Save suspicious examples
    suspicious = df[df["qc_score"] >= 2].head(100)
    suspicious[["review_id", "text", "overall", "qc_score"]].to_csv(outdir / "suspicious_examples.csv", index=False)
    
    print(f"Results saved to {outdir}")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()
    run_qc(args.input, args.outdir)
