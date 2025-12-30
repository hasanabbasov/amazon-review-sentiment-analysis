"""
Text preprocessing and feature engineering.
"""
import re
import numpy as np
import pandas as pd


def create_text_column(df: pd.DataFrame) -> pd.DataFrame:
    """Combine summary and reviewText into single text column."""
    df = df.copy()
    summary = df["summary"].fillna("")
    review_text = df["reviewText"].fillna("")
    df["text"] = (summary + " " + review_text).str.strip()
    return df


def normalize_text(text: str) -> str:
    """Normalize text for deduplication: lowercase, strip, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    return text


def add_text_norm(df: pd.DataFrame) -> pd.DataFrame:
    """Add normalized text column."""
    df = df.copy()
    df["text_norm"] = df["text"].apply(normalize_text)
    return df


def convert_types(df: pd.DataFrame) -> pd.DataFrame:
    """Convert columns to proper types."""
    df = df.copy()
    
    # overall -> int
    df["overall"] = df["overall"].astype(int)
    
    # verified -> 0/1
    df["verified"] = df["verified"].astype(int)
    
    # vote -> int (handle missing and string format)
    if "vote" in df.columns:
        df["vote"] = df["vote"].fillna("0").astype(str).str.replace(",", "").astype(int)
    else:
        df["vote"] = 0
    
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add computed features."""
    df = df.copy()
    
    # Length features
    df["len_chars"] = df["text"].str.len()
    df["len_words"] = df["text"].str.split().str.len()
    
    # Log vote
    df["log_vote"] = np.log1p(df["vote"])
    
    return df


def add_review_id(df: pd.DataFrame) -> pd.DataFrame:
    """Add unique review ID."""
    df = df.copy()
    df["review_id"] = range(len(df))
    return df


def run_preprocessing(df: pd.DataFrame) -> pd.DataFrame:
    """Run full preprocessing pipeline."""
    df = create_text_column(df)
    df = add_text_norm(df)
    df = convert_types(df)
    df = add_features(df)
    df = add_review_id(df)
    return df


if __name__ == "__main__":
    from src.pipeline.data_io import read_raw_json
    from src.config.settings import RAW_DATA_PATH
    
    df = read_raw_json(RAW_DATA_PATH, nrows=1000)
    df = run_preprocessing(df)
    print(df.columns.tolist())
    print(df[["text", "overall", "verified", "vote", "len_words"]].head())
