
import json
from functools import lru_cache
from pathlib import Path
from threading import Lock
from uuid import UUID
from typing import Any

from transformers import AutoTokenizer

from docling_core.transforms.chunker.hybrid_chunker import HybridChunker

from docling_core.transforms.chunker.tokenizer.huggingface import (
    HuggingFaceTokenizer,
)

from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingDocSerializer,
    ChunkingSerializerProvider,
)

from docling_core.transforms.serializer.markdown import (
    MarkdownParams,
    MarkdownTableSerializer,
)

from docling_core.types.doc.document import DoclingDocument

from app.core.config import get_settings
from app.core.logging import get_logger


logger = get_logger(__name__)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

MAX_CHUNK_TOKENS = 450


# --------------------------------------------------
# Custom Markdown Table Serializer
# --------------------------------------------------

class MarkdownTableSerializerProvider(ChunkingSerializerProvider):

    def get_serializer(self, doc: DoclingDocument):

        return ChunkingDocSerializer(
            doc=doc,

            table_serializer=MarkdownTableSerializer(),

            params=MarkdownParams(
                compact_tables=True
            ),
        )


# --------------------------------------------------
# Chunker Initialization
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_chunker() -> tuple[HybridChunker, HuggingFaceTokenizer]:

    logger.info("Initializing FinSight document chunker")

    # Load the same tokenizer used by our embedding model
    hf_tokenizer = AutoTokenizer.from_pretrained(
        EMBEDDING_MODEL
    )

    tokenizer = HuggingFaceTokenizer(
        tokenizer=hf_tokenizer,
        max_tokens=MAX_CHUNK_TOKENS,
    )

    chunker = HybridChunker(
        tokenizer=tokenizer,

        merge_peers=True,

        repeat_table_header=True,

        serializer_provider=MarkdownTableSerializerProvider(),
    )

    logger.info(
        "Document chunker initialized | max_tokens=%s",
        MAX_CHUNK_TOKENS
    )

    return chunker, tokenizer


# --------------------------------------------------
# Metadata Extraction
# --------------------------------------------------

def extract_page_numbers(chunk: Any) -> list[int]:

    page_numbers = set()

    for doc_item in getattr(chunk.meta, "doc_items", []):

        for provenance in getattr(doc_item, "prov", []):

            page_number = getattr(
                provenance,
                "page_no",
                None
            )

            if page_number is not None:
                page_numbers.add(page_number)

    return sorted(page_numbers)


# --------------------------------------------------
# Document Chunking
# --------------------------------------------------

def build_chunks(
    document: DoclingDocument,
    document_id: UUID,
) -> list[dict]:

    chunker, tokenizer = get_chunker()

    logger.info(
        "Starting document chunking | document_id=%s",
        document_id
    )

    chunk_iterator = chunker.chunk(
        dl_doc=document
    )

    chunks = []

    for index, chunk in enumerate(chunk_iterator):

        # Include headings and captions in the content
        content = chunker.contextualize(
            chunk=chunk
        ).strip()

        if not content:
            continue

        # Extract document hierarchy
        headings = (
            getattr(chunk.meta, "headings", None) or []
        )

        # Extract source page numbers
        page_numbers = extract_page_numbers(chunk)

        # Count tokens using BGE's tokenizer
        token_count = tokenizer.count_tokens(content)

        chunk_data = {
            "chunk_id": f"{document_id}:{index}",

            "document_id": str(document_id),

            "chunk_index": index,

            "content": content,

            "token_count": token_count,

            "headings": headings,

            "page_numbers": page_numbers,
        }

        chunks.append(chunk_data)

    logger.info(
        "Document chunking completed | document_id=%s | total_chunks=%s",
        document_id,
        len(chunks)
    )

    return chunks


# --------------------------------------------------
# Save Chunk Artifacts
# --------------------------------------------------

def save_chunks(
    document_id: UUID,
    chunks: list[dict],
) -> Path:

    settings = get_settings()

    chunks_dir = settings.processed_dir / "chunks"

    chunks_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = chunks_dir / f"{document_id}.json"

    temp_path = chunks_dir / f"{document_id}.json.tmp"

    try:

        temp_path.write_text(
            json.dumps(
                chunks,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        # Atomic replacement of the previous artifact
        temp_path.replace(output_path)

    except Exception:

        temp_path.unlink(missing_ok=True)

        logger.exception(
            "Failed to save chunks | document_id=%s",
            document_id
        )

        raise

    logger.info(
        "Chunks saved successfully | document_id=%s | path=%s",
        document_id,
        output_path
    )

    return output_path
