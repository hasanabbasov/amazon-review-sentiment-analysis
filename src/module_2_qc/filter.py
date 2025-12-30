"""
Module 2: Filter data based on QC scores.
"""
import argparse
from pathlib import Path
import pandas as pd


def filter_data(input_path: str, qc_path: str, output_path: str, max_qc_score: int = 1):
    """
    Filter reviews based on QC score.
    
    Args:
        input_path: Path to full dataset
        qc_path: Path to QC scores parquet
        output_path: Output path for filtered data
        max_qc_score: Maximum acceptable QC score (reviews with higher scores are removed)
    """
    print(f"Loading data from {input_path}")
    df = pd.read_parquet(input_path)
    
    print(f"Loading QC scores from {qc_path}")
    qc_df = pd.read_parquet(qc_path)
    
    # Merge
    df = df.merge(qc_df[["review_id", "qc_score"]], on="review_id", how="left")
    df["qc_score"] = df["qc_score"].fillna(0)
    
    # Filter
    original_size = len(df)
    df_filtered = df[df["qc_score"] <= max_qc_score].copy()
    removed = original_size - len(df_filtered)
    
    print(f"Removed {removed} reviews ({removed/original_size*100:.2f}%)")
    print(f"Remaining: {len(df_filtered)} reviews")
    
    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_filtered.to_parquet(output_path, index=False)
    print(f"Saved to {output_path}")
    
    return df_filtered


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--qc", required=True, help="Path to qc_scores.parquet")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max_qc_score", type=int, default=1)
    args = parser.parse_args()
    filter_data(args.input, args.qc, args.output, args.max_qc_score)
