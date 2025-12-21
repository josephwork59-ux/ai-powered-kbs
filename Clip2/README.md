# RAG Engine Comparison Demo (Clip 2)

## 🎯 What This Project Demonstrates

This is a full-stack RAG (Retrieval-Augmented Generation) application that compares two different RAG configurations side-by-side. It shows how tuning chunk size, embedding models, and retrieval parameters impacts answer quality.

### RAG Pipeline Architecture

```
User Question → Embedding → Vector Search (Qdrant) → Context Chunks → LLM → Answer
```

**Technology Stack:**
- **LlamaIndex** - RAG orchestration framework
- **Qdrant** - Vector database for similarity search  
- **OpenAI** - Embeddings (text-embedding-3-small/large) and LLM (GPT-3.5-turbo)
- **FastAPI** - Backend API
- **Next.js** - Frontend application

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Node.js 18+
- Docker (for Qdrant)
- OpenAI API Key

### 1. Start Qdrant (Vector Database)
```bash
cd docker
docker-compose up -d
```

### 2. Start the Backend
```bash
cd backend

# Create virtual environment (first time only)
python -m venv venv

# Activate virtual environment
# Windows:
.\venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies (first time only)
pip install -r requirements.txt

# Create .env file with your OpenAI key
echo "OPENAI_API_KEY=your-key-here" > .env

# Start the server
python main.py
```

### 3. Start the Frontend
```bash
cd frontend

# Install dependencies (first time only)
npm install

# Start the dev server
npm run dev
```

### 4. Open the App
- **Main App**: http://localhost:3000
- **Comparison View**: http://localhost:3000/compare

---

## 🔬 RAG Configuration Comparison

### Baseline Engine (Clip 1 Settings)
| Parameter | Value | Explanation |
|-----------|-------|-------------|
| Chunk Size | 512 | Smaller chunks, more granular |
| Chunk Overlap | 50 | Minimal context preservation |
| Embedding Model | text-embedding-3-small | Faster, smaller vectors |
| Top-K Retrieval | 5 | Fewer sources retrieved |

### Optimized Engine (Clip 2 Settings)
| Parameter | Value | Explanation |
|-----------|-------|-------------|
| Chunk Size | 768 | Larger chunks, more context per chunk |
| Chunk Overlap | 80 | Better context preservation at boundaries |
| Embedding Model | text-embedding-3-large | Higher quality semantic understanding |
| Top-K Retrieval | 8 | More diverse sources for comprehensive answers |

---

## 📁 Project Structure

```
Clip2/
├── backend/
│   ├── main.py           # FastAPI app with /api/query and /api/compare endpoints
│   ├── rag_engine.py     # LlamaIndex RAG pipeline implementation
│   ├── requirements.txt  # Python dependencies
│   └── .env              # Environment variables (create this!)
├── frontend/
│   ├── app/
│   │   ├── page.tsx      # Home page
│   │   └── compare/
│   │       └── page.tsx  # Comparison view
│   └── components/
│       └── Panel.tsx     # Result display component
├── data/
│   └── sample_it_kb.csv  # IT knowledge base articles
└── docker/
    └── docker-compose.yml # Qdrant configuration
```

---

## 🧪 Test Questions

Try these questions to see the difference between baseline and optimized:

### Best Demo Question (3x more sources!)
```
Remote workers reporting slow VPN, video call issues, and application timeouts in the evenings when family is home
```

### More Test Questions
```
VPN timeout evening hours 5-7 PM database connection fails remote worker
```

```
VPN login taking 30 seconds with MFA delays. RADIUS server seems slow.
```

```
Database queries timing out during morning rush 9-11 AM
```

---

## 📖 How It Works

### 1. Document Loading (`rag_engine.py`)
CSV rows are converted to LlamaIndex Documents with metadata (title, system, category).

### 2. Chunking (SentenceSplitter)
Documents are split into smaller pieces. Larger chunks (768) preserve more context than smaller ones (512).

### 3. Embedding Generation (OpenAI)
Each chunk is converted to a vector. `text-embedding-3-large` produces higher quality vectors than `small`.

### 4. Vector Storage (Qdrant)
Embeddings are stored in Qdrant collections for fast similarity search.

### 5. Query Processing
- User question is embedded
- Qdrant finds top-K similar chunks
- Chunks are passed to GPT as context
- GPT generates an answer grounded in the retrieved chunks

### 6. Response
Answer + source documents are returned to the user.

---

## 🎓 Learning Objectives

After working through this demo, you'll understand:

1. **Chunking Strategy** - How chunk size affects retrieval granularity
2. **Embedding Quality** - Why better embeddings find more relevant content
3. **Top-K Retrieval** - Trade-offs between precision and recall
4. **Source Attribution** - Why RAG provides traceable, trustworthy answers
5. **Configuration Tuning** - How small changes can significantly impact results

---

## 📚 Resources

- [LlamaIndex Documentation](https://docs.llamaindex.ai/)
- [Qdrant Documentation](https://qdrant.tech/documentation/)
- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)

---

## License

MIT - Feel free to use this for learning!

