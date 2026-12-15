# Enterprise Document Intelligence & RAG Assistant

An enterprise-grade Retrieval-Augmented Generation (RAG) system for searching internal company documents and generating answers grounded in retrieved evidence.

## Key Features

- Document ingestion across Finance, HR, Engineering, and Legal.
- Support for multiple document formats.
- Document chunking and metadata extraction.
- Semantic search using vector embeddings.
- BM25 keyword-based retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Role-based document access control.
- Grounded answer generation using Google Gemini.
- Citation validation against retrieved evidence.
- Abstention when sufficient evidence is unavailable.
- Evaluation reports for retrieval, answer quality, citations, permissions, and latency.
- Automated tests and CI validation.

## Architecture

```mermaid
flowchart TD
    A[Company Documents] --> B[Document Loaders]
    B --> C[Chunking and Metadata]
    C --> D[Ingestion Pipeline]
    D --> E[Vector Index - ChromaDB]
    D --> F[BM25 Index]
    G[User Question and Role] --> H[Semantic Search]
    G --> I[BM25 Search]
    E --> H
    F --> I
    H --> J[Hybrid Retrieval - RRF]
    I --> J
    J --> K[Permission Validation]
    K --> L[Evidence Selection]
    L --> M[Gemini Answer Generation]
    M --> N[Citation Validation]
    N --> O[Grounded Answer or Abstention]
```

## Technology Stack

- Python
- FastAPI
- ChromaDB
- Sentence Transformers
- BM25
- Google Gemini API
- Pydantic
- Pytest
- GitHub Actions

## Project Structure

```text
CompanyDoc_AI/
├── app/
│   ├── generation/
│   ├── ingestion/
│   ├── retrieval/
│   ├── security/
│   ├── main.py
│   └── config.py
├── data/
├── evals/
│   ├── reports/
│   ├── evaluation_dataset.json
│   ├── run_retrieval_evaluation.py
│   └── run_qa_evaluation.py
├── notebooks/
├── scripts/
├── storage/
├── tests/
├── requirements.txt
├── requirements-ci.txt
└── README.md
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/jeyaprakashcse36-hue/CompanyDoc_AI.git
cd CompanyDoc_AI
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root using `.env.example` as a template.

Configure the required Gemini API key and other project settings locally. Never commit `.env` or API credentials.

### 5. Ingest and index documents

```powershell
python -m evals.prepare_ci
```

This prepares the document corpus and builds the retrieval indexes.

## Run the API

```powershell
uvicorn app.main:app --reload
```

Available endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /` | Service information |
| `GET /api/v1/health` | Health check |

## Evaluation

### Retrieval evaluation

```powershell
python -m evals.run_retrieval_evaluation
```

### QA evaluation

```powershell
python -m evals.run_qa_evaluation
```

Evaluation reports are generated under:

```text
evals/reports/
```

Metrics include:

- Recall@5
- Mean Reciprocal Rank (MRR@5)
- Citation precision and recall
- Expected keyword coverage
- Abstention accuracy
- Permission leak rate
- Retrieval and QA latency percentiles

Note: Expected keyword coverage is a lexical evaluation metric, not a complete semantic faithfulness measurement.

## Run Tests

```powershell
python -m pytest -v
```

## Current Validation Results

The latest recorded project validation showed:

| Metric | Result |
|---|---:|
| Automated tests | 45 passed |
| Retrieval evaluation | 27/27 successful |
| Recall@5 | 1.00 |
| MRR@5 | 1.00 |
| Retrieval permission leak rate | 0.00 |
| QA evaluation executions | 27/27 successful |
| QA permission leak rate | 0.00 |
| Citation recall | 1.00 |

These are recorded results from the current evaluation run, not a guarantee for every future run. Consult the generated reports for detailed results.

## Security

- Role-based access filtering during retrieval.
- Default-deny handling for restricted document metadata.
- Permission checks before evidence reaches answer generation.
- Citation validation against selected evidence.
- Secrets excluded from source control.

## Future Improvements

- Interactive QA endpoint with authenticated role context.
- More comprehensive semantic faithfulness evaluation.
- Expanded document formats and datasets.
- Observability dashboard and production deployment.
- Demonstration notebook covering retrieval approaches and failure analysis.

## Author

Jeya Prakash B.

Enterprise RAG | Python | Backend Development | AI Automation
