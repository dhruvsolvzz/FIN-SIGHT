
import json
from pathlib import Path
from uuid import UUID

from app.ingestion.chunk_validator import (
    validate_chunks,
    save_validation_results,
)


CHUNKS_DIR = Path("data/processed/chunks")


def get_latest_raw_chunks() -> Path:

    excluded_suffixes = (
        ".validated.json",
        ".review.json",
        ".validation_report.json",
    )

    candidates = [
        path
        for path in CHUNKS_DIR.glob("*.json")
        if not path.name.endswith(excluded_suffixes)
    ]

    if not candidates:
        raise FileNotFoundError(
            "No raw chunk JSON files found."
        )

    return max(
        candidates,
        key=lambda path: path.stat().st_mtime
    )


def main():

    # 1. Find the latest generated raw chunks
    raw_path = get_latest_raw_chunks()

    document_id = UUID(raw_path.stem)

    print(f"Loading chunks: {raw_path}")

    # 2. Load existing chunks
    chunks = json.loads(
        raw_path.read_text(encoding="utf-8")
    )

    # 3. Validate chunks
    result = validate_chunks(chunks)

    # 4. Save validation artifacts
    paths = save_validation_results(
        document_id=document_id,
        result=result,
    )

    # 5. Print summary
    print("\n" + "=" * 60)
    print("CHUNK VALIDATION COMPLETED")
    print("=" * 60)

    for key, value in result["summary"].items():
        print(f"{key}: {value}")

    # 6. Display review chunks
    print("\n--- CHUNKS NEEDING REVIEW ---")

    for chunk in result["review_chunks"]:

        print("\n" + "-" * 50)

        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Pages: {chunk['page_numbers']}")
        print(f"Tokens: {chunk['token_count']}")

        print(
            f"Flags: {chunk['quality_flags']}"
        )

        print("\nContent:")
        print(chunk["content"][:500])

    # 7. Display discarded chunks
    print("\n--- DISCARDED CHUNKS ---")

    for chunk in result["discarded_chunks"]:

        print(
            chunk["chunk_id"],
            chunk["discard_reason"]
        )

    # 8. Display saved files
    print("\n--- SAVED ARTIFACTS ---")

    for key, path in paths.items():
        print(f"{key}: {path}")


if __name__ == "__main__":
    main()
