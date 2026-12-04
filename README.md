# FinSight

**Evidence-grounded financial document intelligence and RAG**

FinSight extracts financial reports from PDF documents, preserves table and page provenance, retrieves relevant evidence with dense vector search, and generates answer claims that are validated for citations and factual faithfulness.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#prerequisites)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Search-DC244C)](https://qdrant.tech/)
[![Docling](https://img.shields.io/badge/Docling-PDF%20Parsing-111827)](https://docling-project.github.io/docling/)

---

## Highlights

- **PDF-native ingestion** - Docling extracts text, tables, pages, and structured document data.
- **Financial-aware chunking** - Normalizes table values and creates table-row and standalone financial-text chunks.
- **Review-aware retrieval** - Chunks with unresolved financial-review concerns can be excluded by default.
- **Hybrid query ranking** - Runs dense retrieval for the original and normalized query, then combines ranks with reciprocal rank fusion.
- **Metadata filtering** - Filter retrieval by document, table, section, page, chunk type, and review status.
- **Citation validation** - Every generated claim must cite evidence IDs that exist in the supplied context.
- **Faithfulness verification** - Unsupported or uncertain claims are rejected before the final answer is returned.
- **Persistent local vectors** - Qdrant uses local storage under `data/qdrant`.
- **Evaluation suite** - Retrieval, citation quality, faithfulness, adversarial faithfulness, and live RAG scripts are included.

---

## How it works

```mermaid
flowchart LR
    PDF[Financial PDF] --> UPLOAD[Upload API]
    UPLOAD --> DOCLING[Docling parsing]
    DOCLING --> NORMALIZE[Table and text normalization]
    NORMALIZE --> CHUNK[Financial-aware chunking]
    CHUNK --> EMBED[BGE embeddings]
    EMBED --> QDRANT[(Persistent local Qdrant)]

    QUESTION[User question] --> RETRIEVAL[Query embedding + filters]
    QDRANT --> RETRIEVAL
    RETRIEVAL --> CONTEXT[Evidence context]
    CONTEXT --> ANSWER[Groq structured answer]
    ANSWER --> CITATION[Citation validation]
    CITATION --> FAITHFULNESS[Faithfulness verification]
    FAITHFULNESS --> RESPONSE[Traceable RAG response]
```

### RAG pipeline

1. A PDF is uploaded and assigned a UUID.
2. Docling converts the PDF to Markdown and structured JSON.
3. Financial tables and standalone text are normalized and chunked.
4. `BAAI/bge-small-en-v1.5` creates 384-dimensional, normalized embeddings.
5. Vectors and provenance payloads are stored in the `finsight_financial_chunks` Qdrant collection.
6. A question is embedded with a BGE retrieval instruction.
7. Original and normalized query variants are fused with RRF.
8. An answer is generated as independent claims with evidence citations.
9. Citations and every claim are checked before the answer is returned.

---

## Tech stack

| Layer | Technology |
| --- | --- |
| API | FastAPI, Pydantic |
| PDF extraction | Docling |
| Text parsing | Markdown and structured Docling JSON |
| Embeddings | Sentence Transformers, `BAAI/bge-small-en-v1.5` |
| Vector store | Qdrant local persistent mode |
| Answer and verification models | Groq via LangChain |
| Evaluation | pytest and purpose-built Python scripts |

---

## Repository layout

```text
app/
  api/routes/          Upload, parsing, and question-answering endpoints
  core/                Settings, logging, exceptions, and Qdrant configuration
  ingestion/           Chunking helpers and chunk validation
  schemas/             API and evaluation models
  services/            Parsing, normalization, embeddings, retrieval, and RAG
scripts/               Retrieval and answer-quality evaluation commands
tests/                 Unit and integration tests
data/
  uploads/             Uploaded PDF files
  processed/           Parsed Markdown and structured JSON
  normalized/          Normalized tables and financial text
  chunked/             Financial chunk JSON
  embedded/            Compressed embedding artifacts
  qdrant/              Persistent local vector database
  evaluation/          Retrieval and quality datasets/results
```

---

## Prerequisites

- Python 3.10 or newer
- A Groq API key
- Enough disk space for PDF extraction and embedding models
- CPU by default; CUDA is optional for embedding generation

---

## Installation

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/dhruvsolvzz/FIN-SIGHT.git
cd FIN-SIGHT

python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS or Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install numpy qdrant-client sentence-transformers langchain-groq pytest
```

The additional packages above are imported by the embedding, vector-store, answer-generation, and testing components.

### 3. Configure environment variables

Create a `.env` file:

```dotenv
GROQ_API_KEY=gsk_your_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | Yes | - | Authenticates answer and faithfulness model calls |
| `GROQ_MODEL` | No | `openai/gpt-oss-120b` | Groq model used for answer generation and verification |

---

## Run the API

```bash
uvicorn app.main:app --reload
```

Open:

- API documentation: <http://127.0.0.1:8000/docs>
- Alternative docs: <http://127.0.0.1:8000/redoc>
- Health check: <http://127.0.0.1:8000/health>

---

## API

All application routes are prefixed with `/api/v1`.

### Upload a PDF

```bash
curl.exe -X POST "http://127.0.0.1:8000/api/v1/documents/upload" ^
  -F "file=@C:\path\to\annual-report.pdf"
```

Response:

```json
{
  "document_id": "25ad5689-6cd4-4fea-ba66-61f7596197ea",
  "filename": "annual-report.pdf",
  "media_type": "application/pdf",
  "size_bytes": 123456,
  "status": "uploaded"
}
```

### Parse the PDF

```bash
curl.exe -X POST "http://127.0.0.1:8000/api/v1/documents/25ad5689-6cd4-4fea-ba66-61f7596197ea/parse"
```

### Ask a question

```bash
curl.exe -X POST "http://127.0.0.1:8000/api/v1/qa/ask" ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"What were total assets in 1997?\",\"top_k\":5,\"include_review\":false}"
```

Example response shape:

```json
{
  "answer": "Total assets were $27,275,300 【E1】",
  "citations": ["E1"],
  "insufficient_evidence": false,
  "citation_valid": true,
  "citation_errors": [],
  "faithfulness_verified": true,
  "faithfulness_verifications": [],
  "faithfulness_errors": [],
  "evidence": [],
  "retrieval_count": 5
}
```

### QA request options

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `question` | string | required | Question between 1 and 4,000 characters |
| `document_id` | UUID | null | Restrict retrieval to one document |
| `top_k` | integer | `5` | Retrieval count, between 1 and 20 |
| `table_index` | integer | null | Filter by table index |
| `section` | string | null | Filter by section label |
| `page_number` | integer | null | Filter by page number |
| `chunk_type` | string | null | `financial_table_row` or `standalone_financial_text` |
| `include_review` | boolean | `false` | Include chunks marked for financial review |

---

## Offline ingestion pipeline

The API parses documents, but chunking, embeddings, and vector ingestion run as separate Python stages.

```bash
# 1. Normalize a parsed Docling document
python app/services/table_normalizer.py

# 2. Create financial chunks
python app/services/financial_chunker.py

# 3. Generate normalized 384-dimensional embeddings
python app/services/embedding_pipeline.py

# 4. Upload embeddings to persistent local Qdrant
python app/services/vector_ingestion.py
```

Each stage can accept explicit input and output paths:

```bash
python app/services/table_normalizer.py ^
  --input data/processed/<document-id>.json ^
  --output data/normalized/<document-id>_tables.json

python app/services/financial_chunker.py ^
  --input data/normalized/<document-id>_tables.json ^
  --output data/chunked/<document-id>_chunks.json

python app/services/embedding_pipeline.py ^
  --input data/chunked/<document-id>_chunks.json ^
  --output data/embedded/<document-id>_embeddings.npz ^
  --device cpu

python app/services/vector_ingestion.py ^
  --input data/embedded/<document-id>_embeddings.npz
```

> Without `--input`, each pipeline stage discovers the only matching artifact in its default data directory. Use explicit paths when multiple documents are present.

---

## Evaluation

Run unit and integration tests:

```bash
python -m pytest
```

Run retrieval evaluation:

```bash
python scripts/evaluate_retrieval.py
```

Run the live RAG scenario suite:

```bash
python scripts/evaluate_rag_live.py
```

Additional evaluation commands:

```bash
python scripts/evaluate_citation_quality.py
python scripts/evaluate_faithfulness.py
python scripts/evaluate_faithfulness_adversarial.py
python scripts/test_retrieval.py
python scripts/test_ambiguity_retrieval.py
```

Evaluation artifacts are stored in `data/evaluation/`.

---

## Storage and data lifecycle

| Artifact | Location |
| --- | --- |
| Uploaded PDFs | `data/uploads/` |
| Parsed Markdown and JSON | `data/processed/` |
| Normalized document data | `data/normalized/` |
| Chunked document data | `data/chunked/` |
| Embedding NPZ artifacts | `data/embedded/` |
| Persistent Qdrant database | `data/qdrant/` |
| Evaluation datasets and reports | `data/evaluation/` |

Uploads are excluded from Git by default. Review generated artifacts before committing, especially financial source data.

---

## Configuration

Core defaults are in `app/core/config.py`:

- Max PDF pages: `300`
- Document timeout: `120` seconds
- Max upload size: `20 MB`
- Processed directory: `data/processed`
- Upload directory: `data/uploads`

Vector defaults are in `app/core/qdrant_config.py`:

- Collection: `finsight_financial_chunks`
- Vector size: `384`
- Distance: Cosine

---

## Failure behavior

FinSight is designed to fail closed when evidence cannot be verified:

- Invalid or empty questions are rejected.
- Citations must reference supplied evidence IDs.
- Insufficient evidence returns `insufficient_evidence: true`.
- Unsupported or uncertain claim verification rejects the generated answer.
- Verification exceptions return an explicit faithfulness failure.
- PDF conversion failures preserve structured API error codes.

---

## Contributing

1. Create a focused branch.
2. Add or update tests for behavior changes.
3. Run the smallest relevant pytest selection, then the full suite where practical.
4. Keep financial artifacts and environment variables out of commits.
5. Open a pull request with expected and observed behavior.

---

## Security

- Never commit `.env`, API keys, or uploaded financial documents.
- Keep uploaded reports and evaluation datasets private when they contain confidential information.
- Treat extracted PDF content as untrusted evidence.
- Use private storage and access controls before deploying to a shared environment.

---

## License

No license is currently specified in this repository.
