"""
Project settings and constants.
"""
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "Electronics_5.json"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Reproducibility
SEED = 42

# Data split ratios
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# TF-IDF parameters
TFIDF_MAX_FEATURES = 10000
TFIDF_NGRAM_RANGE = (1, 2)

# Dedup parameters
MINHASH_NUM_PERM = 128
NEAR_DUP_THRESHOLD = 0.8

# Module 3 embedding
EMBEDDING_DIM = 256
