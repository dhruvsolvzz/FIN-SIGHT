import json
from pathlib import Path


CHUNKED_DIR = Path("data/chunked")

files = list(CHUNKED_DIR.glob("*_chunks.json"))

if not files:
    raise FileNotFoundError("No chunked JSON file found.")

if len(files) > 1:
    raise RuntimeError("Multiple files found. Select one explicitly.")

with files[0].open("r", encoding="utf-8") as file:
    document = json.load(file)

chunks = document["chunks"]

print("=" * 80)
print("CHUNKS NEEDING REVIEW")
print("=" * 80)

flagged = [
    chunk for chunk in chunks
    if chunk.get("needs_review")
]

for chunk in flagged:
    print(f"\nChunk ID: {chunk['chunk_id']}")
    print(f"Type: {chunk['chunk_type']}")
    print(f"Content: {chunk['content']}")
    print(f"Reasons: {chunk.get('review_reasons', [])}")
    print(f"Source: {chunk.get('source', {})}")

print("\n" + "=" * 80)
print("SAMPLE NORMAL TABLE CHUNKS")
print("=" * 80)

normal = [
    chunk for chunk in chunks
    if not chunk.get("needs_review")
    and chunk["chunk_type"] == "financial_table_row"
]

for chunk in normal[:5]:
    print(f"\nContent: {chunk['content']}")
    print(f"Context: {chunk.get('table_context')}")
    print(f"Values: {chunk.get('column_values')}")

print("\nInspection complete.")