# RAG Engine Comparison Demo

## 🎯 Course: Optimizing & Maintaining RAG-Enabled Knowledge Bases at Scale

Pluralsight course demo: a baseline RAG engine compared against an optimized, production-ready engine (hybrid retrieval, reranking, rich metadata), running fully on local Ollama models.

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
│  │  /compare - Side-by-side comparison UI                   │   │
│  │  • Demo queries for each feature                         │   │
│  │  • Severity badges, version indicators                   │   │
│  │  • Metrics display (timing, hybrid contribution)         │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                       Backend (FastAPI)                          │
│  ┌──────────────────────┐  ┌──────────────────────────────┐   │
│  │   Baseline Engine    │  │    Optimized Engine (v3)     │   │
│  │   (rag_engine.py)    │  │  (rag_engine_optimized.py)   │   │
│  │                      │  │                              │   │
│  │  • Vector only       │  │  • Hybrid (BM25 + Vector)    │   │
│  │  • 512 chunks        │  │  • 768 chunks                │   │
│  │  • small embeddings  │  │  • large embeddings          │   │
│  │  • No reranking      │  │  • Cross-encoder reranking   │   │
│  │  • Basic metadata    │  │  • Rich metadata             │   │
│  └──────────────────────┘  └──────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Qdrant (Vector Store)                        │
│  • it_kb_baseline collection                                    │
│  • it_kb_optimized_v3 collection                                │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
ai-powered-kbs/
├── backend/
│   ├── main.py                    # FastAPI app with /api/compare endpoint
│   ├── rag_engine.py              # Baseline RAG engine (UNCHANGED)
│   ├── rag_engine_optimized.py    # Clip 3 optimized engine (NEW)
│   └── requirements.txt           # Python dependencies
├── frontend/
│   ├── app/
│   │   ├── page.tsx               # Home page
│   │   └── compare/page.tsx       # Comparison view (ENHANCED)
│   └── components/
│       └── Panel.tsx              # Result panel (ENHANCED)
├── data/
│   └── diverse_it_kb.csv          # KB with rich metadata (ENHANCED)
└── docker/
    └── docker-compose.yml         # Qdrant configuration
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Node.js 18+
- Docker (for Qdrant)
- Ollama running locally (`ollama pull granite4:tiny-h` and `ollama pull granite-embedding:278m`)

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

# Start server
python main.py
```

### 3. Start the Frontend
```bash
cd frontend
npm install
npm run dev
```

### 4. Open the App
- **Home**: http://localhost:3000
- **Comparison**: http://localhost:3000/compare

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
→ Optimized returns v2.0 (Jan 2025), baseline shows v1.0

### 4. Keyword Matching
```
Legacy SSO migration steps
```
→ BM25 matches "Legacy SSO" exact phrase

---

## 🔧 Configuration Comparison

| Parameter | Baseline | Optimized (Clip 3) |
|-----------|----------|-------------------|
| Chunk Size | 512 | 768 |
| Chunk Overlap | 50 | 80 |
| Embedding | granite-embedding:278m | granite-embedding:278m |
| Top-K | 5 | 8 |
| Hybrid Retrieval | ❌ | ✅ BM25 + Vector |
| Reranking | ❌ | ✅ cross-encoder |
| Rich Metadata | ❌ | ✅ severity, owner, version |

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

1. `backend/rag_engine.py` - Baseline (simple, unchanged)
2. `backend/rag_engine_optimized.py` - All Clip 3 features with comments
3. `backend/main.py` - Compare endpoint showing both engines
4. `data/diverse_it_kb.csv` - Rich metadata structure
5. `frontend/app/compare/page.tsx` - UI showing differences

---

## License

MIT - Educational use encouraged!
