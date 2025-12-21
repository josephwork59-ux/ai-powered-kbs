# Integrating Knowledge Bases for RAGs

> **Pluralsight Course Repository**  
> Learn how to design, build, and optimize Retrieval-Augmented Generation (RAG) systems that ground LLM responses in accurate, enterprise-specific knowledge.

## 📚 Course Overview

This repository contains the complete codebase and demos for the Pluralsight course **"Integrating Knowledge Bases for RAGs"**. The course teaches you how to transform enterprise documentation into searchable, AI-powered knowledge bases using **LlamaIndex** and **Qdrant**.

### What You'll Learn

- **How knowledge bases power RAG systems** - Understand how structured and unstructured data combine to create unified sources of truth for AI applications
- **Build and integrate knowledge bases** - Preprocess documents, generate embeddings, and store them in vector databases
- **Optimize and maintain RAG systems** - Apply indexing strategies, metadata filtering, hybrid search, and reranking to improve accuracy and scalability

### Technology Stack

- **LlamaIndex 0.11.x** - RAG orchestration framework
- **Qdrant 1.8.x** - Vector database for similarity search
- **OpenAI** - Embeddings (`text-embeddings-3-large`) and LLM (`GPT-4o` or `GPT-4o-mini`)
- **FastAPI** - RESTful backend API
- **Next.js** - Modern React frontend
- **Python 3.11+** - Backend development
- **Docker** - Containerized Qdrant instance

---

## 🎯 Course Structure

This course is organized into three progressive clips, each building on the previous:

### Clip 1: How Knowledge Bases Power RAG
**Location:** `Clip1-v2/`

Learn the fundamentals of RAG architecture and build your first working system. This clip demonstrates:
- Basic RAG pipeline (load → chunk → embed → store → query)
- Semantic search vs keyword search
- Grounding LLM responses in knowledge base content
- Source attribution and transparency

**Key Features:**
- Simple IT knowledge base ingestion
- Basic chunking strategy (512 chars)
- Vector similarity search
- Clean chat interface

### Clip 2: Building and Integrating Knowledge Bases
**Location:** `Clip2/`

Dive deeper into optimization techniques that improve retrieval quality. This clip covers:
- Advanced chunking strategies (recursive vs semantic)
- Embedding model selection and quality
- Metadata extraction and filtering
- Side-by-side comparison of baseline vs optimized engines

**Key Features:**
- Optimized chunking (768 chars with overlap)
- Higher-quality embeddings (`text-embedding-3-large`)
- Metadata-aware retrieval
- Comparison UI showing performance differences

### Clip 3: Optimizing & Maintaining RAG-Enabled Knowledge Bases
**Location:** `Clip3/`

Take your RAG system to production with enterprise-grade features. This clip explores:
- Hybrid retrieval (BM25 + vector search)
- Cross-encoder reranking for precision
- Rich metadata (severity, ownership, versioning)
- Knowledge freshness and update strategies
- Operational metrics and monitoring

**Key Features:**
- Hybrid search combining semantic and keyword matching
- Reranking to improve answer quality
- Production metadata (severity, owner, version, timestamps)
- Performance metrics and monitoring

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.11 or 3.12** (not 3.13 - LlamaIndex compatibility)
- **Node.js 18+**
- **Docker Desktop** (for running Qdrant)
- **OpenAI API Key** ([Get one here](https://platform.openai.com/api-keys))

### Getting Started

Each clip is self-contained. Start with Clip 1 to understand the basics, then progress through Clips 2 and 3.

#### 1. Start Qdrant (Vector Database)

```bash
# Navigate to any clip's docker folder
cd Clip1-v2/docker

# Start Qdrant container
docker-compose up -d

# Verify it's running
# Open http://localhost:6333/dashboard in your browser
```

#### 2. Set Up Backend

```bash
# Navigate to the clip's backend folder
cd Clip1-v2/backend

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
.\venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Create .env file
echo "OPENAI_API_KEY=your-key-here" > .env
# Or manually create .env and add: OPENAI_API_KEY=sk-...

# Start the server
python main.py
```

Wait for: `"RAG engine initialization complete!"` (takes 1-2 minutes on first run)

#### 3. Set Up Frontend

```bash
# Navigate to the clip's frontend folder
cd Clip1-v2/frontend

# Install dependencies
npm install

# Start development server
npm run dev
```

#### 4. Open the Application

Visit **http://localhost:3000** in your browser.

Try asking questions like:
- "How do I fix VPN connection timeouts?"
- "I can't set up MFA on my mobile device"
- "My laptop is running very slow"

---

## 📁 Repository Structure

```
Integrating-KBs-RAGs-v2/
│
├── Clip1-v2/              # Clip 1: Basic RAG Pipeline
│   ├── backend/           # FastAPI + LlamaIndex RAG engine
│   ├── frontend/          # Next.js chat interface
│   ├── data/              # IT knowledge base CSV files
│   ├── docker/            # Qdrant docker-compose setup
│   └── README.md          # Clip-specific documentation
│
├── Clip2/                 # Clip 2: Optimization & Comparison
│   ├── backend/           # Enhanced RAG with optimized settings
│   ├── frontend/          # Comparison UI (baseline vs optimized)
│   ├── data/              # Expanded knowledge base
│   ├── docker/            # Qdrant configuration
│   └── README.md          # Clip-specific documentation
│
├── Clip3/                 # Clip 3: Production Features
│   ├── backend/           # Hybrid search + reranking
│   ├── frontend/          # Enhanced UI with metrics
│   ├── data/              # Rich metadata knowledge base
│   ├── docker/            # Qdrant configuration
│   └── README.md          # Clip-specific documentation
│
├── .gitignore            # Git ignore rules
└── README.md             # This file
```

---

## 🎓 Learning Path

### For Beginners

1. **Start with Clip 1** - Get a working RAG system running
2. **Understand the basics** - Read through `Clip1-v2/backend/rag_engine.py`
3. **Experiment** - Try different questions and observe the results
4. **Review the code** - Understand how LlamaIndex orchestrates the pipeline

### For Intermediate Learners

1. **Compare Clip 1 vs Clip 2** - See how optimization improves results
2. **Tune parameters** - Experiment with chunk sizes, embeddings, top-k
3. **Add metadata** - Enhance your knowledge base with custom fields
4. **Measure impact** - Use the comparison UI to quantify improvements

### For Advanced Practitioners

1. **Implement Clip 3 features** - Add hybrid search and reranking
2. **Monitor performance** - Track metrics and optimize based on data
3. **Scale the system** - Consider production deployment strategies
4. **Extend functionality** - Add conversation memory, streaming, evaluation

---

## 🔧 Configuration

### Environment Variables

Each clip's backend requires a `.env` file:

```env
OPENAI_API_KEY=sk-your-key-here
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION_NAME=it_kb
```

### RAG Parameters

Key parameters you can tune in each clip:

| Parameter | Clip 1 | Clip 2 | Clip 3 | Impact |
|-----------|--------|--------|--------|--------|
| Chunk Size | 512 | 768 | 768 | Larger = more context, less granular |
| Chunk Overlap | 50 | 80 | 80 | More overlap = better context preservation |
| Embedding Model | small | large | large | Larger = better semantic understanding |
| Top-K Retrieval | 5 | 8 | 8 | More sources = comprehensive but slower |
| Hybrid Search | ❌ | ❌ | ✅ | Combines semantic + keyword matching |
| Reranking | ❌ | ❌ | ✅ | Improves precision of retrieved results |

---

## 📊 Demo Scenarios

### Clip 1: Basic RAG
- Simple question answering
- Source attribution
- Understanding retrieval vs generation

### Clip 2: Optimization Comparison
- Side-by-side engine comparison
- Impact of chunking and embeddings
- Metadata filtering examples

### Clip 3: Production Features
- Error code matching (hybrid search)
- Severity-based prioritization (reranking)
- Knowledge freshness (version tracking)
- Performance metrics

---

## 🧪 Testing

### Test the Backend API

```bash
# Health check
curl http://localhost:8000/

# Query endpoint
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I fix VPN issues?"}'

# Stats endpoint
curl http://localhost:8000/api/stats
```

### Interactive API Documentation

Visit **http://localhost:8000/docs** for Swagger UI with interactive API testing.

---

## 🛠️ Troubleshooting

### Common Issues

**Backend won't start:**
- Verify Qdrant is running: `docker ps`
- Check `.env` file exists and has valid `OPENAI_API_KEY`
- Ensure Python version is 3.11 or 3.12 (not 3.13)

**Frontend can't connect:**
- Verify backend is running on port 8000
- Check CORS settings in `backend/main.py`
- Review browser console for errors

**Slow performance:**
- First query is slower (embedding generation)
- Check OpenAI API status
- Consider using `GPT-4o-mini` for faster responses

**Qdrant connection errors:**
- Restart Qdrant: `docker restart qdrant-it-kb`
- Verify port 6333 is not in use
- Check docker logs: `docker logs qdrant-it-kb`

---

## 📚 Additional Resources

### Documentation
- [LlamaIndex Documentation](https://docs.llamaindex.ai/)
- [Qdrant Documentation](https://qdrant.tech/documentation/)
- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Next.js Documentation](https://nextjs.org/docs)

### Course-Specific Resources
- Each clip folder contains detailed `README.md` files
- Check `docs/` folders for narration scripts and demo guides (if included)

---

## 🎯 Key Concepts Demonstrated

### 1. Semantic Search
Vector embeddings enable finding information by meaning, not just exact keywords.

### 2. Chunking Strategy
Breaking documents into smaller pieces balances context preservation with retrieval precision.

### 3. Grounding vs Hallucination
RAG ensures LLM responses are based on retrieved knowledge, reducing hallucinations.

### 4. Metadata Filtering
Rich metadata enables precise filtering and improves retrieval relevance.

### 5. Hybrid Retrieval
Combining vector search (semantic) with BM25 (keyword) catches both meaning and exact matches.

### 6. Reranking
Cross-encoder models re-score results to improve precision and answer quality.

---

## 🤝 Contributing

This is an educational repository for a Pluralsight course. Feel free to:
- Fork and experiment with the code
- Adapt it for your own knowledge bases
- Extend with additional features
- Share improvements and learnings

### Ideas to Extend

- Add conversation memory (chat history)
- Implement streaming responses
- Create evaluation benchmarks
- Add more metadata fields
- Deploy to production (AWS, GCP, Azure)
- Integrate with other vector databases
- Add multi-modal support (images, PDFs)

---

## 📄 License

Educational use - Part of Pluralsight course materials.

---

## 🙏 Acknowledgments

Built with:
- [LlamaIndex](https://www.llamaindex.ai/) - RAG framework
- [Qdrant](https://qdrant.tech/) - Vector database
- [OpenAI](https://openai.com/) - Embeddings & LLM
- [FastAPI](https://fastapi.tiangolo.com/) - API framework
- [Next.js](https://nextjs.org/) - React framework

---

## 📞 Support

For course-specific questions, refer to the Pluralsight platform discussion forums.

For technical issues:
1. Check the troubleshooting section above
2. Review backend logs for errors
3. Verify all services are running (Qdrant, backend, frontend)
4. Consult the clip-specific README files

---

**Built for learning RAG systems** 🚀

