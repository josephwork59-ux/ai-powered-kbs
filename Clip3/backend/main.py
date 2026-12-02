"""
IT Knowledge Base RAG Backend
=============================

This is a FastAPI application that provides a RAG-powered API for answering
questions about IT support issues.

Architecture:
  - LlamaIndex: RAG orchestration framework
  - Qdrant: Vector database for similarity search
  - Ollama (local): Embeddings and LLM for answer generation

Clip Progression:
  - Clip 1: Basic RAG pipeline (single engine)
  - Clip 2: Baseline vs Optimized comparison (chunk size, embeddings)
  - Clip 3: Production features (hybrid retrieval, reranking, metadata)

IMPORTANT: The baseline engine remains UNCHANGED throughout all clips.
           This allows us to demonstrate improvements clearly.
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
# Baseline engine: Simple RAG (unchanged since Clip 1)
from rag_engine import RAGEngine

# Optimized engine: Production-ready RAG (Clip 3 enhancements)
from rag_engine_optimized import OptimizedRAGEngine

# -------------------------------------------------
# Setup and Configuration
# -------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "granite4:tiny-h")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "granite-embedding:278m")

# -------------------------------------------------
# Global Engine References
# -------------------------------------------------

# Clip 1 engine (kept for basic /api/query endpoint)
rag_engine: Optional[RAGEngine] = None

# Clip 2/3: Comparison engines
rag_engine_baseline: Optional[RAGEngine] = None          # Unchanged baseline
rag_engine_optimized: Optional[OptimizedRAGEngine] = None  # Clip 3 optimized

# Qdrant collection names
QDRANT_COLLECTION_BASELINE = "it_kb_baseline"
QDRANT_COLLECTION_OPTIMIZED = "it_kb_optimized_v3"  # New collection for Clip 3


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifecycle management.
    
    This initializes all RAG engines on startup:
    
    1. Original engine (Clip 1) - for backward compatibility
    2. Baseline engine (Clip 2/3) - simple configuration, unchanged
    3. Optimized engine (Clip 3) - production features enabled
    
    Teaching Note:
    --------------
    We initialize both engines at startup to ensure fair comparison.
    Both use the same data, but different retrieval strategies.
    """
    global rag_engine, rag_engine_baseline, rag_engine_optimized
    
    logger.info("="*70)
    logger.info("STARTUP: Initializing RAG Engines for Clip 3 Demo")
    logger.info("="*70)
    
    try:
        # -------------------------------------------------
        # Clip 1 Engine (Original - backward compatibility)
        # -------------------------------------------------
        logger.info("\n[Clip 1] Initializing original RAG engine...")
        rag_engine = RAGEngine(
            data_path="../data/diverse_it_kb.csv",
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            collection_name=os.getenv("QDRANT_COLLECTION_NAME", "it_kb"),
            ollama_base_url=OLLAMA_BASE_URL,
            llm_model=OLLAMA_LLM_MODEL
        )
        await rag_engine.initialize()
        logger.info("[Clip 1] ✓ Original engine ready")
        
        # -------------------------------------------------
        # Baseline Engine (UNCHANGED - This is the control)
        # -------------------------------------------------
        # This engine uses Clip 1's simple configuration.
        # It does NOT have:
        #   - Hybrid retrieval
        #   - Reranking
        #   - Rich metadata awareness
        # This lets us show what "before" looks like.
        
        logger.info("\n" + "-"*50)
        logger.info("[BASELINE] Initializing baseline engine...")
        logger.info("-"*50)
        logger.info("  Configuration (UNCHANGED since Clip 1):")
        logger.info("    • Chunk size: 512")
        logger.info("    • Chunk overlap: 50")
        logger.info("    • Embedding: granite-embedding:278m")
        logger.info("    • Top-K: 5")
        logger.info("    • Hybrid retrieval: NO")
        logger.info("    • Reranking: NO")
        
        rag_engine_baseline = RAGEngine(
            data_path="../data/diverse_it_kb.csv",
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            collection_name=QDRANT_COLLECTION_BASELINE,
            ollama_base_url=OLLAMA_BASE_URL,
            llm_model=OLLAMA_LLM_MODEL,
            # Clip 1 settings (intentionally basic)
            chunk_size=512,
            chunk_overlap=50,
            embedding_model=OLLAMA_EMBED_MODEL,
            similarity_top_k=5
        )
        await rag_engine_baseline.initialize()
        logger.info("[BASELINE] ✓ Baseline engine ready (control group)")
        
        # -------------------------------------------------
        # Optimized Engine (CLIP 3 - All Production Features)
        # -------------------------------------------------
        # This engine has everything enabled:
        #   - Rich metadata (severity, owner, version, error_code)
        #   - Hybrid retrieval (BM25 + Vector)
        #   - Cross-encoder reranking
        #   - Performance metrics collection
        
        logger.info("\n" + "-"*50)
        logger.info("[OPTIMIZED] Initializing Clip 3 optimized engine...")
        logger.info("-"*50)
        logger.info("  Configuration (ENHANCED for production):")
        logger.info("    • Chunk size: 768 (larger context)")
        logger.info("    • Chunk overlap: 80 (better continuity)")
        logger.info("    • Embedding: granite-embedding:278m")
        logger.info("    • Top-K: 8 (more diverse retrieval)")
        logger.info("    • Hybrid retrieval: YES (BM25 + Vector)")
        logger.info("    • Reranking: YES (cross-encoder)")
        logger.info("    • Rich metadata: YES")
        
        rag_engine_optimized = OptimizedRAGEngine(
            data_path="../data/diverse_it_kb.csv",
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            collection_name=QDRANT_COLLECTION_OPTIMIZED,
            ollama_base_url=OLLAMA_BASE_URL,
            llm_model=OLLAMA_LLM_MODEL,
            # Clip 2 settings (optimized chunking)
            chunk_size=768,
            chunk_overlap=80,
            embedding_model=OLLAMA_EMBED_MODEL,
            similarity_top_k=8,
            # Clip 3 settings (production features)
            enable_hybrid=True,
            enable_reranking=True,
            bm25_top_k=5,
            rerank_top_n=5,
        )
        await rag_engine_optimized.initialize()
        logger.info("[OPTIMIZED] ✓ Optimized engine ready (production features)")
        
        logger.info("\n" + "="*70)
        logger.info("✓ ALL ENGINES INITIALIZED SUCCESSFULLY")
        logger.info("")
        logger.info("Demo Endpoints:")
        logger.info("  • GET  /                    - Health check")
        logger.info("  • POST /api/query           - Single engine query (Clip 1)")
        logger.info("  • POST /api/compare         - Baseline vs Optimized comparison")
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
    description="RAG-powered API for IT knowledge base queries (Clip 3)",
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
    # Clip 3: Rich metadata fields
    severity: Optional[str] = None
    owner: Optional[str] = None
    version: Optional[str] = None
    last_updated: Optional[str] = None
    error_code: Optional[str] = None
    rerank_position: Optional[int] = None


class Metrics(BaseModel):
    """
    Clip 3: Operational metrics for monitoring RAG health.
    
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
    # Clip 3: Include metrics
    metrics: Optional[Dict[str, Any]] = None


class CompareRequest(BaseModel):
    question: str
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "Error code ERR-1302 VPN connection refused"
            }
        }
    )


class EngineConfig(BaseModel):
    """Configuration summary for an engine"""
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    top_k: int
    hybrid_enabled: bool = False
    reranking_enabled: bool = False


class CompareResponse(BaseModel):
    """
    Clip 3: Enhanced comparison response.
    
    Returns results from both engines plus their configurations
    so the frontend can clearly show what's different.
    """
    baseline: QueryResponse
    optimized: QueryResponse
    # Clip 3: Include configurations for display
    baseline_config: Optional[EngineConfig] = None
    optimized_config: Optional[EngineConfig] = None


# -------------------------------------------------
# API Endpoints
# -------------------------------------------------

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "message": "IT Knowledge Base RAG API (Clip 3)",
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
    Single engine query (Clip 1 compatibility).
    
    Uses the original RAG engine for basic queries.
    """
    if not rag_engine:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")
    
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    try:
        logger.info(f"[/api/query] Processing: {request.question}")
        result = await rag_engine.query(request.question)
        return QueryResponse(**result)
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/compare", response_model=CompareResponse)
async def compare_engines(request: CompareRequest):
    """
    Compare Baseline vs Optimized RAG Engines.
    
    Clip 3 Enhancement:
    ------------------
    This endpoint now shows the full difference between:
    
    BASELINE (Control):
      - Simple vector search only
      - Basic chunking (512 chars)
      - Standard embeddings (granite-embedding:278m)
      - No reranking
    
    OPTIMIZED (Treatment):
      - Hybrid retrieval (BM25 + Vector)
      - Rich metadata awareness
      - Better chunking (768 chars)
      - Premium embeddings (granite-embedding:278m)
      - Cross-encoder reranking
    
    The response includes metrics so you can see exactly
    how each feature contributes to better results.
    
    Demo Queries to Try:
    -------------------
    1. "Error code ERR-1302 VPN" 
       → Hybrid retrieval catches exact error code match
       
    2. "How do I escalate a severe VPN outage?"
       → Reranking promotes Critical severity documents
       
    3. "Legacy SSO migration steps"
       → BM25 matches "Legacy SSO" exact phrase
       
    4. "VPN troubleshooting guide"
       → Optimized returns v2.0 (Jan 2025), baseline might show v1.0
    """
    if not rag_engine_baseline or not rag_engine_optimized:
        raise HTTPException(
            status_code=503,
            detail="Comparison engines not initialized"
        )
    
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    try:
        logger.info("")
        logger.info("="*70)
        logger.info(f"[COMPARISON] Query: {request.question}")
        logger.info("="*70)
        
        # -------------------------------------------------
        # Run Baseline Query
        # -------------------------------------------------
        logger.info("\n--- BASELINE ENGINE ---")
        baseline_result = await rag_engine_baseline.query(request.question)
        logger.info(f"[BASELINE] ✓ Retrieved {baseline_result.get('unique_documents', 0)} documents")
        
        # -------------------------------------------------
        # Run Optimized Query
        # -------------------------------------------------
        logger.info("\n--- OPTIMIZED ENGINE (Clip 3) ---")
        optimized_result = await rag_engine_optimized.query(request.question)
        logger.info(f"[OPTIMIZED] ✓ Retrieved {optimized_result.get('unique_documents', 0)} documents")
        
        # -------------------------------------------------
        # Log Comparison Summary
        # -------------------------------------------------
        logger.info("\n--- COMPARISON SUMMARY ---")
        
        baseline_sources = [s.get('title', '') for s in baseline_result.get('sources', [])]
        optimized_sources = [s.get('title', '') for s in optimized_result.get('sources', [])]
        
        logger.info(f"Baseline sources: {baseline_sources[:3]}")
        logger.info(f"Optimized sources: {optimized_sources[:3]}")
        
        # Check for differences
        if baseline_sources != optimized_sources:
            logger.info("→ SOURCE ORDER DIFFERS (optimization working!)")
        
        # Check for BM25 contribution
        metrics = optimized_result.get('metrics', {})
        bm25_unique = metrics.get('hybrid_unique_from_bm25', 0)
        if bm25_unique > 0:
            logger.info(f"→ BM25 contributed {bm25_unique} unique documents (hybrid working!)")
        
        logger.info("="*70 + "\n")
        
        # -------------------------------------------------
        # Build Response with Configurations
        # -------------------------------------------------
        baseline_config = EngineConfig(
            chunk_size=512,
            chunk_overlap=50,
            embedding_model=OLLAMA_EMBED_MODEL,
            top_k=5,
            hybrid_enabled=False,
            reranking_enabled=False,
        )
        
        optimized_config = EngineConfig(
            chunk_size=768,
            chunk_overlap=80,
            embedding_model=OLLAMA_EMBED_MODEL,
            top_k=8,
            hybrid_enabled=True,
            reranking_enabled=True,
        )
        
        return CompareResponse(
            baseline=QueryResponse(**baseline_result),
            optimized=QueryResponse(**optimized_result),
            baseline_config=baseline_config,
            optimized_config=optimized_config,
        )
        
    except Exception as e:
        logger.error(f"Comparison error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats")
async def get_stats():
    """
    Get statistics about both RAG engines.
    
    Useful for debugging and understanding the system state.
    """
    stats = {
        "baseline": None,
        "optimized": None,
    }
    
    if rag_engine_baseline:
        stats["baseline"] = await rag_engine_baseline.get_stats()
    
    if rag_engine_optimized:
        stats["optimized"] = await rag_engine_optimized.get_stats()
    
    return stats


# -------------------------------------------------
# Run Server
# -------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
