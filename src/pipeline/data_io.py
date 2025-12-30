"""
Data I/O functions for reading raw JSON data.
"""
import json
import pandas as pd
from pathlib import Path


def read_raw_json(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    """
    Read Amazon review JSON lines file.
    
    Args:
        path: Path to JSON lines file
        nrows: Number of rows to read (None for all)
    
    Returns:
        DataFrame with raw review data
    """
    records = []
    error_count = 0
    
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if nrows is not None and i >= nrows:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            records.append(row)
    
    if error_count > 0:
        print(f"Skipped {error_count} malformed lines")
    
    df = pd.DataFrame(records)
    print(f"Loaded {len(df)} reviews")
    return df


def save_parquet(df: pd.DataFrame, path: str | Path) -> None:
    """Save DataFrame to parquet format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    print(f"Saved {len(df)} rows to {path}")


def load_parquet(path: str | Path) -> pd.DataFrame:
    """Load DataFrame from parquet format."""
    return pd.read_parquet(path)


if __name__ == "__main__":
    from src.config.settings import RAW_DATA_PATH
    
    df = read_raw_json(RAW_DATA_PATH, nrows=1000)
    print(df.columns.tolist())
    print(df.head())
