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

# Global reference to our RAG engine
rag_engine: Optional[RAGEngine] = None


"""-------------------------------------------------
Step 1: Application Lifecycle Management
-------------------------------------------------"""

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    This function runs when the server starts and stops.
    We use it to initialize our RAG engine once at startup,
    so it's ready to answer questions immediately.
    """
    global rag_engine
    
    logger.info("Starting up: Initializing RAG engine...")
    try:
        # Create our RAG engine with configuration from environment
        rag_engine = RAGEngine(
            data_path="../data/sample_it_kb.csv",
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            collection_name=os.getenv("QDRANT_COLLECTION_NAME", "it_kb"),
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        
        # Initialize: load data, build index, connect to Qdrant
        await rag_engine.initialize()
        logger.info("RAG engine initialized successfully!")
    except Exception as e:
        logger.error(f"Failed to initialize RAG engine: {e}")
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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

