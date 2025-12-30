"""
Unit tests for pipeline functions.
"""
import pytest
import pandas as pd
import numpy as np
from src.pipeline.preprocess import create_text_column, normalize_text, convert_types, add_features
from src.pipeline.dedup import compute_text_hash, mark_exact_duplicates


class TestPreprocess:
    def test_create_text_column(self):
        df = pd.DataFrame({
            "summary": ["Great product", None],
            "reviewText": ["Works well", "Nice"]
        })
        result = create_text_column(df)
        assert "text" in result.columns
        assert result["text"].iloc[0] == "Great product Works well"
        assert result["text"].iloc[1] == "Nice"
    
    def test_normalize_text(self):
        assert normalize_text("  HELLO   World  ") == "hello world"
        assert normalize_text(None) == ""
        assert normalize_text(123) == ""
    
    def test_convert_types(self):
        df = pd.DataFrame({
            "overall": [5.0, 3.0],
            "verified": [True, False],
            "vote": ["100", None]
        })
        result = convert_types(df)
        assert result["overall"].dtype == int
        assert result["verified"].dtype == int
        assert result["vote"].iloc[0] == 100
        assert result["vote"].iloc[1] == 0
    
    def test_add_features(self):
        df = pd.DataFrame({
            "text": ["hello world", "a b c d e"],
            "vote": [10, 0]
        })
        result = add_features(df)
        assert "len_words" in result.columns
        assert "len_chars" in result.columns
        assert "log_vote" in result.columns
        assert result["len_words"].iloc[0] == 2
        assert result["log_vote"].iloc[0] == np.log1p(10)


class TestDedup:
    def test_compute_text_hash(self):
        hash1 = compute_text_hash("hello world")
        hash2 = compute_text_hash("hello world")
        hash3 = compute_text_hash("different text")
        assert hash1 == hash2
        assert hash1 != hash3
    
    def test_mark_exact_duplicates(self):
        df = pd.DataFrame({
            "text_norm": ["hello", "world", "hello", "hello"]
        })
        df["text_hash"] = df["text_norm"].apply(compute_text_hash)
        result = mark_exact_duplicates(df)
        
        assert "is_exact_dup" in result.columns
        assert "dup_count" in result.columns
        assert result["dup_count"].iloc[0] == 3  # "hello" appears 3 times
        assert result["is_exact_dup"].iloc[0] == 0  # First occurrence
        assert result["is_exact_dup"].iloc[2] == 1  # Duplicate


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
