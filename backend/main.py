"""
IT Knowledge Base RAG Backend
=============================

This is a FastAPI application that provides a RAG-powered API for answering
questions about IT support issues.

Architecture:
  - LlamaIndex: RAG orchestration framework
  - Qdrant: Vector database for similarity search
  - Ollama (local): Embeddings and LLM for answer generation

"""

import os
import logging
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict
from dotenv import load_dotenv

# -------------------------------------------------
# RAG Engines
# -------------------------------------------------
# Optimized engine: Production-ready RAG 
from rag_engine_optimized import OptimizedRAGEngine

# -------------------------------------------------
# Setup and Configuration
# -------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# Folder whose files are all indexed (BM25 + vector). Override with SOURCE_DATA_DIR.
SOURCE_DATA_DIR = os.path.expanduser(os.getenv("SOURCE_DATA_DIR", "~/source-data"))
# Vision model used to describe images (charts, exhibits, photos) for indexing.
# Set OLLAMA_VISION_MODEL="" to disable image indexing.
OLLAMA_VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:7b")
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "qwen3:14b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "granite-embedding:278m")
# Cross-encoder (Hugging Face) that orders the retrieved chunks.
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
# Model that checks each answer against its sources. Set to "" to skip the check.
OLLAMA_CHECK_MODEL = os.getenv("OLLAMA_CHECK_MODEL", "kev:4b-q4_K_M")
# kev:4b rates nearly every answer above 0.5; 0.92 separated good from bad in the eval.
OLLAMA_CHECK_THRESHOLD = float(os.getenv("OLLAMA_CHECK_THRESHOLD", "0.92"))

# -------------------------------------------------
# Global Engine References
# -------------------------------------------------

rag_engine_optimized: Optional[OptimizedRAGEngine] = None

# Qdrant collection name
QDRANT_COLLECTION_OPTIMIZED = "it_kb_optimized_v3"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifecycle management.
    
    Initializes the optimized RAG engine (hybrid retrieval, reranking,
    rich metadata) once at startup so it is ready to answer questions.
    """
    global rag_engine_optimized
    
    logger.info("="*70)
    logger.info("STARTUP: Initializing RAG engine")
    logger.info("="*70)
    
    try:
        rag_engine_optimized = OptimizedRAGEngine(
            data_path=SOURCE_DATA_DIR,
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            collection_name=QDRANT_COLLECTION_OPTIMIZED,
            ollama_base_url=OLLAMA_BASE_URL,
            llm_model=OLLAMA_LLM_MODEL,
            vision_model=OLLAMA_VISION_MODEL,
            # Chunking
            chunk_size=384,
            chunk_overlap=48,
            embedding_model=OLLAMA_EMBED_MODEL,
            similarity_top_k=15,
            # Production features
            enable_hybrid=True,
            enable_reranking=True,
            bm25_top_k=10,
            rerank_top_n=10,
            rerank_model=RERANK_MODEL,
            check_model=OLLAMA_CHECK_MODEL,
            check_threshold=OLLAMA_CHECK_THRESHOLD,
        )
        await rag_engine_optimized.initialize()
        logger.info("[OPTIMIZED] ✓ Optimized engine ready (production features)")
        
        logger.info("\n" + "="*70)
        logger.info("✓ ALL ENGINES INITIALIZED SUCCESSFULLY")
        logger.info("")
        logger.info("Demo Endpoints:")
        logger.info("  • GET  /                    - Health check")
        logger.info("  • POST /api/query           - Query the knowledge base")
        logger.info("  • GET  /api/stats           - Engine statistics")
        logger.info("="*70 + "\n")
        
    except Exception as e:
        logger.error(f"Failed to initialize RAG engines: {e}")
        raise
    
    yield
    
    logger.info("Shutting down RAG engines...")


# -------------------------------------------------
# FastAPI Application
# -------------------------------------------------

app = FastAPI(
    title="IT Knowledge Base RAG API",
    description="RAG-powered API for IT knowledge base queries",
    version="3.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------------------------------------
# Request/Response Models
# -------------------------------------------------

class QueryRequest(BaseModel):
    question: str
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "How do I fix VPN connection timeouts?"
            }
        }
    )


class Source(BaseModel):
    """Source document information"""
    title: str
    system: str
    category: str
    snippet: str
    # Rich metadata fields
    severity: Optional[str] = None
    owner: Optional[str] = None
    version: Optional[str] = None
    last_updated: Optional[str] = None
    error_code: Optional[str] = None
    rerank_position: Optional[int] = None


class Metrics(BaseModel):
    """
    Operational metrics for monitoring RAG health.
    
    These metrics help you understand:
    - How long retrieval takes
    - How hybrid search contributes
    - Whether reranking is improving results
    """
    total_time_ms: Optional[float] = None
    vector_retrieval_ms: Optional[float] = None
    bm25_retrieval_ms: Optional[float] = None
    rerank_time_ms: Optional[float] = None
    llm_generation_ms: Optional[float] = None
    chunks_retrieved: Optional[int] = None
    hybrid_unique_from_bm25: Optional[int] = None
    rerank_applied: Optional[bool] = None
    hybrid_enabled: Optional[bool] = None


class QueryResponse(BaseModel):
    """Response from a single RAG query"""
    answer: str
    sources: List[Source]
    chunks_retrieved: Optional[int] = None
    unique_documents: Optional[int] = None
    # Include metrics
    metrics: Optional[Dict[str, Any]] = None


# -------------------------------------------------
# API Endpoints
# -------------------------------------------------

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "message": "IT Knowledge Base RAG API",
        "version": "3.0.0",
        "features": {
            "hybrid_retrieval": True,
            "reranking": True,
            "rich_metadata": True,
        }
    }


@app.post("/api/query", response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest):
    """
    Query the knowledge base using the optimized RAG engine
    (hybrid retrieval, reranking, rich metadata).
    """
    if not rag_engine_optimized:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")
    
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    try:
        logger.info(f"[/api/query] Processing: {request.question}")
        result = await rag_engine_optimized.query(request.question)
        return QueryResponse(**result)
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats")
async def get_stats():
    """Get statistics about the RAG engine (useful for debugging)."""
    if not rag_engine_optimized:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")
    return await rag_engine_optimized.get_stats()


# -------------------------------------------------
# Run Server
# -------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
