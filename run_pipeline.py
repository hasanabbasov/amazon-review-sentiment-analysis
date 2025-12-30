"""
Run the full data pipeline: read -> preprocess -> dedup -> save.
"""
import argparse
from pathlib import Path

from src.pipeline.data_io import read_raw_json, save_parquet
from src.pipeline.preprocess import run_preprocessing
from src.pipeline.dedup import run_dedup, get_dedup_stats


def run_pipeline(input_path: str, output_dir: str, nrows: int = None, use_lsh: bool = True):
    """Run full data pipeline."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Read raw data
    print("=" * 50)
    print("Step 1: Reading raw data...")
    df = read_raw_json(input_path, nrows=nrows)
    print(f"Columns: {df.columns.tolist()}")
    
    # Step 2: Preprocess
    print("=" * 50)
    print("Step 2: Preprocessing...")
    df = run_preprocessing(df)
    print(f"Added columns: text, text_norm, len_words, len_chars, log_vote, review_id")
    
    # Step 3: Deduplication
    print("=" * 50)
    print("Step 3: Deduplication...")
    df = run_dedup(df, use_lsh=use_lsh)
    stats = get_dedup_stats(df)
    print("Dedup stats:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    
    # Step 4: Save
    print("=" * 50)
    print("Step 4: Saving processed data...")
    save_parquet(df, output_dir / "reviews_dedup.parquet")
    
    print("=" * 50)
    print("Pipeline complete!")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run data processing pipeline")
    parser.add_argument("--input", required=True, help="Path to raw JSON file")
    parser.add_argument("--output", required=True, help="Output directory for processed data")
    parser.add_argument("--nrows", type=int, default=None, help="Number of rows to process (for testing)")
    parser.add_argument("--no_lsh", action="store_true", help="Skip LSH near-duplicate detection")
    
    args = parser.parse_args()
    run_pipeline(args.input, args.output, args.nrows, not args.no_lsh)
