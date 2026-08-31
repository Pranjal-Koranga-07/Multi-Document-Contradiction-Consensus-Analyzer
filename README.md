# NexusDocs: Multi-Document Contradiction & Consensus Analyzer

An advanced NLP-driven diagnostic tool that ingests a corpus of documents and automatically maps out agreements (consensus) and disagreements (contradictions) across them. Helps researchers, journalists, and analysts quickly verify claims by cross-referencing information from multiple sources.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?logo=fastapi)

---

## NLP Diagnostic Pipeline

The core of NexusDocs is a multi-stage Natural Language Processing pipeline that transforms raw text into structured insights.

### 1. Linguistic Ingestion & Segmentation
- **Preprocessing**: Normalization of diverse document formats (.pdf, .docx, .json, .txt).
- **Sentence Segmentation**: Heuristic-based tokenization to break documents into atomic linguistic units while preserving context.

### 2. Semantic Claim Extraction
- **Syntactic Analysis**: Identifying potential factual claims by filtering sentences based on linguistic structure (SVO patterns).
- **Rule-Based Filtering**: Eliminating questions, greetings, and short fragments to focus on high-signal informational units.

### 3. Claim Clustering (TF-IDF & Cosine Similarity)
- **Vectorization**: Transforming claims into numerical representations using **TF-IDF** to weight important keywords.
- **Unsupervised Clustering**: Grouping semantically similar claims across different documents into "Claim Clusters."

### 4. Relation Inference (NLI Engine)
- **Natural Language Inference**: Pairwise comparison of claims to detect logical relationships:
    - **Entailment (Consensus)**: Multiple sources agree on the same fact.
    - **Contradiction**: Sources provide conflicting or opposing information.
    - **Neutral**: Information is related but not logically connected.

### 5. Confidence Scoring & Consensus Mapping
- **Probabilistic Scoring**: Calculating confidence for every claim based on:
    - **Support Count**: Number of independent sources confirming the claim.
    - **Contradiction Ratio**: Frequency of opposing evidence.
    - **Source Diversity**: Weighted signal from unique document origins.
    - **Cluster Cohesion**: Mathematical tightness of the semantic grouping.

---

## Project Structure

```
Multi-Document-Contradiction-Consensus-Analyzer/
├── app/
│   ├── main.py                    # FastAPI entrypoint and static file routing
│   ├── schemas.py                 # Pydantic data models
│   ├── pipeline/
│   │   ├── orchestrator.py        # Full NLP lifecycle coordination
│   │   ├── nli.py                 # Logical relation detection (Entailment/Contradiction)
│   │   ├── cluster.py             # TF-IDF vectorization and claim grouping
│   │   ├── claims.py              # Claim extraction logic
│   │   ├── score.py               # Confidence scoring
│   │   ├── ingest.py              # Document ingestion
│   │   ├── file_parse.py          # File format parsing
│   │   └── graph.py               # Relationship graph builder
│   └── static/                    # "NexusDocs" dashboard (HTML/CSS/JS)
├── data/                          # Sample data files
├── tests/                         # Test suite
├── test_script.py                 # Quick validation script
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Getting Started

### 1. Installation

```bash
pip install -r requirements.txt
```

### 2. Run the Application

```bash
python -m uvicorn app.main:app --reload
```

### 3. Usage

1. Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.
2. Add at least **3 documents** (manual text or file upload).
3. Click **"Run Analysis"** to expand the side-by-side diagnostic dashboard.
4. Inspect the **Claim Cards** to see confidence scores and supporting/contradicting snippets.

---

## Testing

Run the automated test suite:

```bash
pytest -q
```

---

## Roadmap

- [ ] Integration with Transformer-based NLI models (e.g., RoBERTa-large-mnli) for higher accuracy
- [ ] Visual Relationship Graphs for claim networks
- [ ] Multi-language support using cross-lingual embeddings
