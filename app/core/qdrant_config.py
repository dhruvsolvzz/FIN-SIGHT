from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

QDRANT_STORAGE_PATH = PROJECT_ROOT / "data" / "qdrant"

COLLECTION_NAME = "finsight_financial_chunks"

VECTOR_SIZE = 384

DISTANCE_METRIC = "Cosine"