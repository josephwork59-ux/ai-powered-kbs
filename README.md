# RAG Engine Comparison Demo

## 🎯 Course: Optimizing & Maintaining RAG-Enabled Knowledge Bases at Scale

Pluralsight course demo: an optimized, production-ready RAG engine (hybrid retrieval, reranking, rich metadata), running fully on local Ollama models.

### Clip Progression
| Clip | Focus | What You Learn |
|------|-------|----------------|
| 1 | Basic RAG | Make RAG work |
| 2 | Optimization | Make retrieval better (chunking, embeddings) |
| **3** | **Production** | **Make RAG reliable at scale** |

---

## 🚀 What's New in Clip 3

### 1. Hybrid Retrieval (BM25 + Vector)
Vector search alone misses exact keyword matches like error codes. We combine:
- **Vector search**: Semantic similarity (understands meaning)
- **BM25 search**: Keyword matching (finds exact terms)

```
Query: "Error code ERR-1302"
Vector only: Generic VPN troubleshooting docs
Hybrid: Exact ERR-1302 documentation
```

### 2. Cross-Encoder Reranking
Initial retrieval optimizes for recall. Reranking optimizes for precision:
- Retrieved chunks are re-scored by a cross-encoder model
- Most relevant content moves to the top
- LLMs are sensitive to context order - top chunks matter most

### 3. Rich Metadata
Documents now have production-grade metadata:
- **severity**: Critical / High / Medium / Low
- **owner**: Network Team, Security Team, etc.
- **version**: Document version (1.0, 2.0, etc.)
- **last_updated**: When the document was updated
- **error_code**: Exact error codes for keyword matching

### 4. Operational Metrics
The optimized engine now returns:
- Retrieval timing (vector, BM25, rerank, total)
- Chunk counts
- Hybrid contribution (how many docs came from BM25)
- Rerank status

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Frontend (Next.js)                        │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  /  - Query UI (calls /api/query)                        │   │
│  │  • Demo queries for each feature                         │   │
│  │  • Severity badges, version indicators                   │   │
│  │  • Metrics display (timing, hybrid contribution)         │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                       Backend (FastAPI)                          │
│  ┌──────────────────────────────────────────────────────┐    │
│  │        Optimized Engine (rag_engine_optimized.py)     │    │
│  │  • Hybrid retrieval (BM25 + Vector)                   │    │
│  │  • 384-token chunks, granite-embedding:278m            │    │
│  │  • Cross-encoder reranking                            │    │
│  │  • Rich metadata (severity, owner, version)           │    │
│  └──────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Qdrant (Vector Store)                        │
│  • it_kb_optimized_v3 collection                                │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
ai-powered-kbs/
├── backend/
│   ├── main.py                    # FastAPI app (/api/query, /api/stats)
│   ├── rag_engine_optimized.py    # Optimized RAG engine
│   └── requirements.txt           # Python dependencies
├── frontend/
│   ├── app/
│   │   └── page.tsx               # Home page: ask a question via /api/query
│   └── components/
│       └── Panel.tsx              # Result panel (ENHANCED)
└── docker/
    └── docker-compose.yml         # Qdrant configuration
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Node.js 18+
- Docker (for Qdrant)
- Ollama running locally (`ollama pull gemma4:26b`, `ollama pull granite-embedding:278m` and `ollama pull kev:4b-q4_K_M`)

### 1. Start Qdrant
```bash
cd docker
docker-compose up -d
```

### 2. Start the Backend
```bash
cd backend

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\activate  # Windows
# source venv/bin/activate  # Mac/Linux

# Install dependencies (includes new Clip 3 packages)
pip install -r requirements.txt

# Create .env file
echo "OLLAMA_BASE_URL=http://localhost:11434" > .env

# Put the demo data in the knowledge base folder (outside the repo)
mkdir -p ~/source-data
cp ~/tracked-demo-data/diverse_it_kb.csv ~/source-data/

# Start server
python main.py
```

The knowledge base folder is `~/source-data` (`$HOME/source-data`), outside the repo so private documents never end up in git. Set `SOURCE_DATA_DIR` to use another folder outside the repo.

### 3. Start the Frontend
```bash
cd frontend
npm install
npm run dev
```

### 4. Open the App
- **Home (comparison UI)**: http://localhost:3000

### 5. Import Files (any format)
Open **Import Files** on the home page to add documents without restarting:
- Choose the destination folder, or click **New subfolder** to create one inside it.
- Drop or pick files of any format. They are saved under `SOURCE_DATA_DIR` (default `~/source-data`) and indexed straight away.
- Text is extracted from PDF, Word, PowerPoint, Excel (.xlsx/.xlsm/.xls/.ods), CSV/TSV, HTML, RTF, OpenDocument (.odt/.odp), Markdown and any other text file (JSON, XML, logs, code...). Images are described by the vision model in the background. Other binary files are stored but not indexed.
- Same-name files are kept side by side (`name (2).ext`).

API: `GET /api/files`, `POST /api/folders` (`{"parent": "", "name": "..."}`), `POST /api/import` (multipart `files`, `folder`).

---

## 🎬 Demo Queries

These queries demonstrate specific Clip 3 features:

### 1. Hybrid Retrieval
```
Error code ERR-1302 VPN connection refused
```
→ BM25 catches exact error code that vector search might miss

### 2. Reranking
```
How do I escalate a severe VPN outage affecting multiple users?
```
→ Reranker promotes Critical severity documents to the top

### 3. Knowledge Freshness
```
VPN troubleshooting guide
```
→ Returns v2.0 (Jan 2025) over outdated v1.0

### 4. Keyword Matching
```
Legacy SSO migration steps
```
→ BM25 matches "Legacy SSO" exact phrase

---

## 🔧 Configuration

| Parameter | Value |
|-----------|-------|
| Chunk Size | 384 |
| Chunk Overlap | 48 |
| Embedding | granite-embedding:278m |
| Top-K | 8 |
| Hybrid Retrieval | BM25 + Vector |
| Reranking | BAAI/bge-reranker-v2-m3 (`RERANK_MODEL`; about 2.3 GB, downloaded on first start) |
| Answer check | kev:4b-q4_K_M, grounded if p ≥ 0.92 (`OLLAMA_CHECK_MODEL`, `OLLAMA_CHECK_THRESHOLD`; empty model disables; a name with "guardian" uses the Granite Guardian protocol) |
| Rich Metadata | severity, owner, version |

---

## 📊 What to Look for in Demo

1. **Source Differences**
   - Optimized often finds different/better sources
   - BM25 contribution visible in metrics

2. **Severity Badges**
   - Critical issues show red badges
   - Optimized engine surfaces high-severity docs first

3. **Version Indicators**
   - v2.0 documents (updated Jan 2025) appear in optimized
   - Demonstrates knowledge freshness

4. **Timing Metrics**
   - Shows retrieval, reranking, and total time
   - Reranking adds ~100-300ms but improves quality

---

## 🎓 Learning Objectives

After this clip, students will understand:

1. **Why hybrid retrieval matters** - Vectors miss exact matches
2. **How reranking improves quality** - Order matters for LLMs
3. **Metadata-driven retrieval** - Rich metadata enables filtering
4. **Knowledge freshness** - Version tracking prevents stale answers
5. **Operational visibility** - Metrics help monitor RAG health

---

## 📚 Key Files to Review

For teaching, walk through these files in order:

1. `backend/rag_engine_optimized.py` - Optimized engine with comments
2. `backend/main.py` - FastAPI app and endpoints
3. `~/source-data/` - Your knowledge base files (any format), all indexed for BM25 + vector search. Demo data to copy there: `~/tracked-demo-data/`
4. `frontend/app/page.tsx` - Query UI

---

## License

MIT - Educational use encouraged!
