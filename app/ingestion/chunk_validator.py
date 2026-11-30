
import json
import re
from pathlib import Path
from uuid import UUID
from typing import Any

from app.core.config import get_settings
from app.core.logging import get_logger

from app.ingestion.chunker import (
    MAX_CHUNK_TOKENS,
    get_chunker,
)


logger = get_logger(__name__)


# --------------------------------------------------
# Patterns
# --------------------------------------------------

IMAGE_PLACEHOLDER_PATTERN = re.compile(
    r"<!--\s*image\s*-->",
    flags=re.IGNORECASE
)

HTML_COMMENT_PATTERN = re.compile(
    r"<!--.*?-->",
    flags=re.DOTALL
)

TABLE_SEPARATOR_PATTERN = re.compile(
    r"^\|\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)+\|$"
)

FINANCIAL_AMOUNT_PATTERN = re.compile(
    r"(?<![A-Za-z])"
    r"(?:[$₹€£]\s*)?"
    r"\(?-?\d[\d,]*(?:\.\d+)?\)?"
)


# --------------------------------------------------
# Content Cleaning
# --------------------------------------------------

def clean_chunk_content(content: str) -> str:

    # Remove meaningless image placeholders from
    # the text intended for embedding.
    content = IMAGE_PLACEHOLDER_PATTERN.sub(
        "",
        content
    )

    # Remove remaining HTML comments.
    content = HTML_COMMENT_PATTERN.sub(
        "",
        content
    )

    # Normalize excessive whitespace.
    content = re.sub(
        r"\n{3,}",
        "\n\n",
        content
    )

    return content.strip()


def has_meaningful_content(content: str) -> bool:

    # Markdown table separators and whitespace
    # alone are not meaningful text.
    normalized = re.sub(
        r"[\s|:_\-]+",
        "",
        content
    )

    return bool(
        re.search(r"[A-Za-z0-9]", normalized)
    )


# --------------------------------------------------
# Table Detection
# --------------------------------------------------

def inspect_table_content(content: str) -> dict[str, Any]:

    table_lines = [
        line.strip()
        for line in content.splitlines()
        if line.strip().startswith("|")
        and line.strip().endswith("|")
    ]

    if not table_lines:

        return {
            "has_table": False,
            "table_line_count": 0,
            "data_row_count": 0,
            "possible_fragment": False,
        }

    non_separator_lines = [
        line
        for line in table_lines
        if not TABLE_SEPARATOR_PATTERN.match(line)
    ]

    # In Markdown, the first non-separator row
    # usually contains the table header.
    data_row_count = max(
        0,
        len(non_separator_lines) - 1
    )

    # This is a warning, not proof of a broken table.
    possible_fragment = data_row_count <= 1

    return {
        "has_table": True,
        "table_line_count": len(table_lines),
        "data_row_count": data_row_count,
        "possible_fragment": possible_fragment,
    }


# --------------------------------------------------
# Financial Fragment Detection
# --------------------------------------------------

def detect_orphaned_financial_values(
    content: str,
    headings: list[str],
) -> bool:

    # Remove contextual headings before inspecting
    # the actual chunk body.
    body = content

    for heading in headings:

        if heading:
            body = body.replace(
                heading,
                "",
                1
            )

    # Ignore Markdown table content here.
    body_without_tables = "\n".join(
        line
        for line in body.splitlines()
        if not line.strip().startswith("|")
    )

    amount_matches = FINANCIAL_AMOUNT_PATTERN.findall(
        body_without_tables
    )

    meaningful_words = re.findall(
        r"\b[A-Za-z]{3,}\b",
        body_without_tables
    )

    # Several financial values with practically no
    # descriptive labels may indicate an orphaned row.
    return (
        len(amount_matches) >= 2
        and len(meaningful_words) < 3
    )


# --------------------------------------------------
# Main Validation
# --------------------------------------------------

def validate_chunks(
    chunks: list[dict],
) -> dict[str, Any]:

    # Use the tokenizer associated with BGE.
    _, tokenizer = get_chunker()

    ready_chunks = []
    review_chunks = []
    discarded_chunks = []

    issues = []

    for original_chunk in chunks:

        chunk = dict(original_chunk)

        chunk_id = chunk.get("chunk_id", "unknown")

        content = chunk.get("content", "")

        headings = chunk.get("headings") or []

        page_numbers = chunk.get("page_numbers") or []

        warnings = []
        review_reasons = []

        # 1. Clean meaningless image placeholders.
        cleaned_content = clean_chunk_content(content)

        # 2. Discard only content with no meaningful text.
        if not has_meaningful_content(cleaned_content):

            discarded_chunks.append({
                **chunk,
                "discard_reason": "NO_MEANINGFUL_TEXT"
            })

            issues.append({
                "chunk_id": chunk_id,
                "status": "discarded",
                "reasons": ["NO_MEANINGFUL_TEXT"],
            })

            continue

        chunk["content"] = cleaned_content

        # 3. Recalculate token count using BGE tokenizer.
        actual_token_count = tokenizer.count_tokens(
            cleaned_content
        )

        chunk["token_count"] = actual_token_count

        # 4. Validate token budget.
        if actual_token_count > MAX_CHUNK_TOKENS:

            review_reasons.append(
                "TOKEN_LIMIT_EXCEEDED"
            )

        # 5. Validate headings.
        if not headings:

            warnings.append(
                "MISSING_SECTION_HEADINGS"
            )

        # 6. Validate source provenance.
        if not page_numbers:

            review_reasons.append(
                "MISSING_PAGE_PROVENANCE"
            )

        # 7. Inspect table structure.
        table_info = inspect_table_content(
            cleaned_content
        )

        if table_info["possible_fragment"]:

            review_reasons.append(
                "POSSIBLE_TABLE_FRAGMENT"
            )

        # 8. Inspect financial values.
        if detect_orphaned_financial_values(
            cleaned_content,
            headings,
        ):

            review_reasons.append(
                "POSSIBLE_ORPHANED_FINANCIAL_VALUES"
            )

        # Attach quality information.
        chunk["quality_flags"] = warnings + review_reasons

        chunk["quality_status"] = (
            "needs_review"
            if review_reasons
            else "ready"
        )

        chunk["table_info"] = table_info

        # 9. Categorize the chunk.
        if review_reasons:

            review_chunks.append(chunk)

            issues.append({
                "chunk_id": chunk_id,
                "status": "needs_review",
                "reasons": review_reasons,
                "warnings": warnings,
                "page_numbers": page_numbers,
            })

        else:

            ready_chunks.append(chunk)

            if warnings:

                issues.append({
                    "chunk_id": chunk_id,
                    "status": "ready_with_warnings",
                    "warnings": warnings,
                    "page_numbers": page_numbers,
                })

    summary = {
        "total_input_chunks": len(chunks),
        "ready_chunks": len(ready_chunks),
        "review_chunks": len(review_chunks),
        "discarded_chunks": len(discarded_chunks),
    }

    logger.info(
        "Chunk validation completed | total=%s | ready=%s | review=%s | discarded=%s",
        summary["total_input_chunks"],
        summary["ready_chunks"],
        summary["review_chunks"],
        summary["discarded_chunks"],
    )

    return {
        "summary": summary,
        "ready_chunks": ready_chunks,
        "review_chunks": review_chunks,
        "discarded_chunks": discarded_chunks,
        "issues": issues,
    }


# --------------------------------------------------
# Persist Validation Results
# --------------------------------------------------

def _write_json_atomically(
    path: Path,
    data: Any,
) -> None:

    temp_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    try:

        temp_path.write_text(
            json.dumps(
                data,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8"
        )

        temp_path.replace(path)

    except Exception:

        temp_path.unlink(missing_ok=True)

        raise


def save_validation_results(
    document_id: UUID,
    result: dict,
) -> dict[str, Path]:

    settings = get_settings()

    output_dir = settings.processed_dir / "chunks"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    ready_path = (
        output_dir /
        f"{document_id}.validated.json"
    )

    review_path = (
        output_dir /
        f"{document_id}.review.json"
    )

    report_path = (
        output_dir /
        f"{document_id}.validation_report.json"
    )

    # Keep original raw chunk file untouched.
    _write_json_atomically(
        ready_path,
        result["ready_chunks"]
    )

    _write_json_atomically(
        review_path,
        {
            "review_chunks": result["review_chunks"],
            "discarded_chunks": result["discarded_chunks"],
        }
    )

    _write_json_atomically(
        report_path,
        {
            "document_id": str(document_id),
            "summary": result["summary"],
            "issues": result["issues"],
        }
    )

    logger.info(
        "Validation artifacts saved | document_id=%s",
        document_id
    )

    return {
        "ready": ready_path,
        "review": review_path,
        "report": report_path,
    }
