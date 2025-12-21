"""
IT Knowledge Base RAG Backend

This is a FastAPI application that provides a RAG-powered API for answering
questions about IT support issues. We use:
  - LlamaIndex: To orchestrate the RAG pipeline
  - Qdrant: As our vector database for similarity search
  - OpenAI: For embeddings and answer generation
"""

import os
import logging
from typing import List, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict
from dotenv import load_dotenv

from rag_engine import RAGEngine

# -------------------------------------------------
# Setup and Configuration
# -------------------------------------------------

# Configure logging so we can see what's happening
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables from .env file
load_dotenv()

# -------------------------------------------------
# Clip 2: Two RAG Engines - Baseline vs Optimized
# -------------------------------------------------

# Global references to our RAG engines
rag_engine: Optional[RAGEngine] = None  # Clip 1 engine (kept for compatibility)
rag_engine_baseline: Optional[RAGEngine] = None  # Clip 2 baseline engine
rag_engine_optimized: Optional[RAGEngine] = None  # Clip 2 optimized engine

# Qdrant collection names for Clip 2
QDRANT_COLLECTION_BASELINE = "it_kb_baseline"
QDRANT_COLLECTION_OPTIMIZED = "it_kb_optimized"


"""-------------------------------------------------
Step 1: Application Lifecycle Management
-------------------------------------------------"""

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    This function runs when the server starts and stops.
    
    Clip 1: Initialize the original RAG engine
    Clip 2: Initialize baseline and optimized engines for comparison
    """
    global rag_engine, rag_engine_baseline, rag_engine_optimized
    
    logger.info("="*60)
    logger.info("STARTUP: Initializing RAG engines for Clip 2...")
    logger.info("="*60)
    
    try:
        # -------------------------------------------------
        # Clip 1 Engine (Original - kept for compatibility)
        # -------------------------------------------------
        logger.info("\n[Clip 1] Initializing original RAG engine...")
        rag_engine = RAGEngine(
            data_path="../data/diverse_it_kb.csv",
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            collection_name=os.getenv("QDRANT_COLLECTION_NAME", "it_kb"),
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        await rag_engine.initialize()
        logger.info("[Clip 1] ✓ Original engine initialized successfully!")
        
        # -------------------------------------------------
        # Clip 2: Baseline Engine (Clip 1 Configuration)
        # -------------------------------------------------
        logger.info("\n[Clip 2 - BASELINE] Initializing baseline engine...")
        logger.info("  Configuration:")
        logger.info("    - Chunk size: 512")
        logger.info("    - Chunk overlap: 50")
        logger.info("    - Embedding model: text-embedding-3-small")
        logger.info("    - Top-K retrieval: 5")
        logger.info("    - Chunking strategy: SentenceSplitter")
        
        rag_engine_baseline = RAGEngine(
            data_path="../data/diverse_it_kb.csv",
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            collection_name=QDRANT_COLLECTION_BASELINE,
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            chunk_size=512,
            chunk_overlap=50,
            embedding_model="text-embedding-3-small",
            similarity_top_k=5
        )
        await rag_engine_baseline.initialize()
        logger.info("[Clip 2 - BASELINE] ✓ Baseline engine initialized successfully!")
        
        # -------------------------------------------------
        # Clip 2: Optimized Engine (Enhanced Configuration)
        # -------------------------------------------------
        logger.info("\n[Clip 2 - OPTIMIZED] Initializing optimized engine...")
        logger.info("  Configuration:")
        logger.info("    - Chunk size: 768 (larger chunks for more context)")
        logger.info("    - Chunk overlap: 80 (more overlap to preserve relationships)")
        logger.info("    - Embedding model: text-embedding-3-large (higher quality embeddings)")
        logger.info("    - Top-K retrieval: 8 (more diverse results)")
        logger.info("    - Chunking strategy: SentenceSplitter (future: semantic splitter)")
        logger.info("    - Note: In production, consider semantic chunking for better boundaries")
        
        rag_engine_optimized = RAGEngine(
            data_path="../data/diverse_it_kb.csv",
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            collection_name=QDRANT_COLLECTION_OPTIMIZED,
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            chunk_size=768,
            chunk_overlap=80,
            embedding_model="text-embedding-3-large",
            similarity_top_k=8
        )
        await rag_engine_optimized.initialize()
        logger.info("[Clip 2 - OPTIMIZED] ✓ Optimized engine initialized successfully!")
        
        logger.info("\n" + "="*60)
        logger.info("✓ All RAG engines ready!")
        logger.info("="*60 + "\n")
        
    except Exception as e:
        logger.error(f"Failed to initialize RAG engines: {e}")
        raise
    
    # Server is ready! Let requests come in...
    yield
    
    # Cleanup when shutting down (if needed)
    logger.info("Shutting down...")


"""-------------------------------------------------
Step 2: Create FastAPI Application
-------------------------------------------------"""

# Initialize our FastAPI app with the lifespan manager
app = FastAPI(
    title="IT Knowledge Base RAG API",
    description="RAG-powered API for IT knowledge base queries",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS so our frontend can talk to us
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Next.js dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


"""-------------------------------------------------
Step 3: Define Request/Response Models
-------------------------------------------------"""

# What we expect from the user
class QueryRequest(BaseModel):
    question: str
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "How do I fix VPN connection timeouts?"
            }
        }
    )

# Information about a source document
class Source(BaseModel):
    title: str
    system: str
    category: str
    snippet: str

# What we send back to the user
class QueryResponse(BaseModel):
    answer: str
    sources: List[Source]
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "answer": "To fix VPN connection timeouts, follow these steps...",
                "sources": [
                    {
                        "title": "VPN Troubleshooting Guide",
                        "system": "VPN",
                        "category": "Remote Access",
                        "snippet": "If you experience connection timeouts..."
                    }
                ]
            }
        }
    )


"""-------------------------------------------------
Clip 2: Comparison Request/Response Models
-------------------------------------------------"""

# Request model for comparing both engines
class CompareRequest(BaseModel):
    question: str
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "How do I fix VPN connection timeouts?"
            }
        }
    )

# Response model for comparison results
class CompareResponse(BaseModel):
    baseline: QueryResponse
    optimized: QueryResponse
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "baseline": {
                    "answer": "Baseline answer...",
                    "sources": []
                },
                "optimized": {
                    "answer": "Optimized answer...",
                    "sources": []
                }
            }
        }
    )


"""-------------------------------------------------
Step 4: API Endpoints
-------------------------------------------------"""

@app.get("/")
async def root():
    """Simple health check endpoint"""
    return {
        "status": "healthy",
        "message": "IT Knowledge Base RAG API is running",
        "version": "1.0.0"
    }


@app.post("/api/query", response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest):
    """
    This is our main RAG endpoint! 
    
    When a user asks a question, we:
    1. Pass it to our RAG engine
    2. RAG engine embeds the question
    3. Qdrant finds similar chunks
    4. LlamaIndex synthesizes an answer with GPT
    5. We return the answer + sources
    """
    # Make sure our RAG engine is ready
    if not rag_engine:
        raise HTTPException(
            status_code=503,
            detail="RAG engine not initialized"
        )
    
    # Validate the question
    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )
    
    try:
        logger.info(f"Processing query: {request.question}")
        
        # This is where the RAG magic happens!
        result = await rag_engine.query(request.question)
        
        logger.info(f"Query processed successfully. Found {len(result['sources'])} sources.")
        return QueryResponse(**result)
        
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}"
        )


@app.get("/api/stats")
async def get_stats():
    """Get statistics about the knowledge base"""
    if not rag_engine:
        raise HTTPException(
            status_code=503,
            detail="RAG engine not initialized"
        )
    
    try:
        stats = await rag_engine.get_stats()
        return stats
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error getting stats: {str(e)}"
        )


"""-------------------------------------------------
Clip 2: Comparison Endpoint
-------------------------------------------------"""

@app.post("/api/compare", response_model=CompareResponse)
async def compare_engines(request: CompareRequest):
    """
    Clip 2: Compare Baseline vs Optimized RAG Engines
    
    This endpoint runs the same question through both engines in parallel:
    
    Baseline Engine (Clip 1 Configuration):
      - Chunk size: 512
      - Chunk overlap: 50
      - Embedding: text-embedding-3-small
      - Top-K: 5
      
    Optimized Engine (Clip 2 Configuration):
      - Chunk size: 768 (larger context)
      - Chunk overlap: 80 (more overlap)
      - Embedding: text-embedding-3-large (higher quality)
      - Top-K: 8 (more diverse results)
    
    This allows us to compare and demonstrate the impact of
    different RAG configuration strategies!
    """
    # Make sure both engines are ready
    if not rag_engine_baseline or not rag_engine_optimized:
        raise HTTPException(
            status_code=503,
            detail="Comparison engines not initialized"
        )
    
    # Validate the question
    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )
    
    try:
        logger.info("="*60)
        logger.info(f"[COMPARISON] Processing query: {request.question}")
        logger.info("="*60)
        
        # Run both engines (could be done in parallel for speed)
        logger.info("[BASELINE] Querying baseline engine...")
        baseline_result = await rag_engine_baseline.query(request.question)
        logger.info(f"[BASELINE] ✓ Found {len(baseline_result['sources'])} sources")
        
        logger.info("[OPTIMIZED] Querying optimized engine...")
        optimized_result = await rag_engine_optimized.query(request.question)
        logger.info(f"[OPTIMIZED] ✓ Found {len(optimized_result['sources'])} sources")
        
        logger.info("="*60)
        logger.info("[COMPARISON] ✓ Both queries completed successfully!")
        logger.info("="*60 + "\n")
        
        # Return both results for side-by-side comparison
        return CompareResponse(
            baseline=QueryResponse(**baseline_result),
            optimized=QueryResponse(**optimized_result)
        )
        
    except Exception as e:
        logger.error(f"Error processing comparison: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing comparison: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

