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
import re
import json
import asyncio
import shutil
import logging
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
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
# It lives outside the repo (which is public) so private documents never get committed.
SOURCE_DATA_DIR = os.path.expanduser(os.getenv("SOURCE_DATA_DIR", "~/source-data"))
REPO_DIR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


def _inside_repo(path: str) -> bool:
    path = os.path.realpath(path)
    return path == REPO_DIR or path.startswith(REPO_DIR + os.sep)
# Vision model used to describe images (charts, exhibits, photos) for indexing.
# Set OLLAMA_VISION_MODEL="" to disable image indexing.
OLLAMA_VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:7b")
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "gemma4:26b")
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
    
    logger.info(f"Knowledge base folder: {SOURCE_DATA_DIR}")
    if _inside_repo(SOURCE_DATA_DIR):
        logger.warning(
            f"SOURCE_DATA_DIR ({SOURCE_DATA_DIR}) is inside the git repo, which is public. "
            "Move the data outside it (default ~/source-data) so it is never committed.")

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
        logger.info("  • GET  /api/files           - Folders and files in the knowledge base")
        logger.info("  • POST /api/folders         - Create a subfolder")
        logger.info("  • POST /api/import          - Import files (any format)")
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


class RunningQuery:
    """
    One run of a question, shared by every request that asks it meanwhile.

    A run goes on after its page is closed or refreshed, so asking again would
    start a second copy that slows both down. Instead the new request follows
    the run in progress: it gets the events so far, then the rest as they come.
    All methods run on the event loop; only the query itself is in a thread.
    """

    def __init__(self, question: str):
        self.events: List[Dict[str, Any]] = []
        self._news = asyncio.Event()
        self.task = asyncio.create_task(self._run(question))

    def _add(self, event: Dict[str, Any]):
        self.events.append(event)
        self._news.set()                  # wake everyone waiting for this event...
        self._news = asyncio.Event()      # ...and let them wait for the next one

    async def _run(self, question: str):
        loop = asyncio.get_running_loop()

        def progress(event: Dict[str, Any]):
            # Called from the worker thread: hand the event to the event loop.
            loop.call_soon_threadsafe(self._add, event)

        def run_query():
            # The engine's query is CPU/IO-bound with no awaits inside, so run it
            # in a worker thread; that keeps the server responsive and lets the
            # progress events be sent while each step is still running.
            return asyncio.run(rag_engine_optimized.query(question, progress=progress))

        try:
            result = await asyncio.to_thread(run_query)
            self._add({"type": "result", "result": QueryResponse(**result).model_dump()})
        except Exception as e:
            logger.error(f"Query error: {e}")
            self._add({"type": "error", "detail": str(e)})

    async def follow(self):
        """Yield every event of the run, from its start to its result or error."""
        sent = 0
        while True:
            while sent < len(self.events):
                event = self.events[sent]
                sent += 1
                yield event
                if event["type"] in ("result", "error"):
                    return
            await self._news.wait()


# Questions being answered right now, by their text (ignoring case and spacing).
running_queries: Dict[str, RunningQuery] = {}


def _run_or_join(question: str, endpoint: str) -> RunningQuery:
    """The run in progress for this question, or a new one."""
    key = " ".join(question.split()).casefold()
    run = running_queries.get(key)
    if run is not None and not run.task.done():
        logger.info(f"[{endpoint}] Joining the run in progress: {question}")
        return run
    logger.info(f"[{endpoint}] Processing: {question}")
    run = running_queries[key] = RunningQuery(question)

    def forget(_):
        if running_queries.get(key) is run:
            del running_queries[key]
    run.task.add_done_callback(forget)
    return run


@app.post("/api/query", response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest):
    """
    Query the knowledge base using the optimized RAG engine
    (hybrid retrieval, reranking, rich metadata).
    """
    if not rag_engine_optimized:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")
    
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    async for event in _run_or_join(question, "/api/query").follow():
        if event["type"] == "result":
            return event["result"]
        if event["type"] == "error":
            raise HTTPException(status_code=500, detail=event["detail"])


@app.post("/api/query/stream")
async def query_knowledge_base_stream(request: QueryRequest):
    """
    Same query as /api/query, but streams its progress as it runs.

    The response is newline-delimited JSON, one object per line:
      {"type": "stage", "stage": "vector", "status": "running"}
      {"type": "stage", "stage": "vector", "status": "done", "detail": "20 chunks", "ms": 85.2}
      ...
      {"type": "result", "result": {...same body as /api/query...}}
    or, on failure, {"type": "error", "detail": "..."} as the last line.
    Stages: vector, bm25, merge, rerank, generate, check. Steps that run on a
    model (vector, rerank, generate, check) also carry "model": its name.
    Statuses: running, done, skipped.
    If the same question is already being answered, this follows that run (its
    steps so far are sent at once) instead of starting another.
    """
    if not rag_engine_optimized:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    run = _run_or_join(question, "/api/query/stream")

    async def stream():
        async for event in run.follow():
            yield json.dumps(event) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/stats")
async def get_stats():
    """Get statistics about the RAG engine (useful for debugging)."""
    if not rag_engine_optimized:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")
    return await rag_engine_optimized.get_stats()


# -------------------------------------------------
# Import Files & Subfolders
# -------------------------------------------------
# Imported files are saved under SOURCE_DATA_DIR (so they are indexed again on
# every restart) and added to the running indexes straight away.

def _data_root() -> str:
    if not os.path.isdir(SOURCE_DATA_DIR):
        raise HTTPException(status_code=400, detail=f"SOURCE_DATA_DIR is not a folder: {SOURCE_DATA_DIR}")
    return os.path.realpath(SOURCE_DATA_DIR)


def _resolve_folder(rel: str) -> str:
    """Absolute path of a folder given relative to the data root; refuses paths outside it."""
    root = _data_root()
    rel = (rel or "").strip().strip("/")
    path = os.path.realpath(os.path.join(root, rel))
    if path != root and not path.startswith(root + os.sep):
        raise HTTPException(status_code=400, detail="Folder must be inside the knowledge base folder")
    if not os.path.isdir(path):
        raise HTTPException(status_code=404, detail=f"Folder not found: {rel or '/'}")
    return path


def _relpath(path: str) -> str:
    rel = os.path.relpath(path, _data_root())
    return "" if rel == "." else rel.replace(os.sep, "/")


_BAD_NAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


def _clean_name(name: str) -> str:
    """A single safe file or folder name, or "" if none can be made."""
    name = _BAD_NAME.sub("_", os.path.basename((name or "").replace("\\", "/"))).strip().strip(".")
    return name[:200]


def _unique_path(folder: str, name: str) -> str:
    """folder/name, or folder/"stem (2).ext" etc. if that name is taken."""
    stem, ext = os.path.splitext(name)
    path, n = os.path.join(folder, name), 2
    while os.path.exists(path):
        path, n = os.path.join(folder, f"{stem} ({n}){ext}"), n + 1
    return path


class FolderRequest(BaseModel):
    parent: str = ""   # existing folder, relative to the knowledge base folder ("" = top level)
    name: str


@app.get("/api/files")
async def list_files():
    """All folders and files in the knowledge base folder (hidden ones left out)."""
    root = _data_root()
    folders, files = [""], []
    for cur, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        folders.extend(_relpath(os.path.join(cur, d)) for d in dirs)
        for name in sorted(names):
            if name.startswith("."):
                continue
            full = os.path.join(cur, name)
            files.append({"path": _relpath(full), "folder": _relpath(cur), "name": name,
                          "size": os.path.getsize(full)})
    return {"root": root, "folders": sorted(folders), "files": files}


@app.post("/api/folders")
async def create_folder(request: FolderRequest):
    """Create a subfolder inside an existing folder of the knowledge base."""
    parent = _resolve_folder(request.parent)
    name = _clean_name(request.name)
    if not name:
        raise HTTPException(status_code=400, detail="Enter a folder name")
    path = os.path.join(parent, name)
    if os.path.exists(path):
        raise HTTPException(status_code=409, detail=f"'{name}' already exists in this folder")
    os.makedirs(path)
    logger.info(f"[/api/folders] Created {_relpath(path)}")
    return {"path": _relpath(path)}


@app.post("/api/import")
async def import_files(files: List[UploadFile] = File(...), folder: str = Form("")):
    """Save uploaded files (any format) into a folder and index them.

    Each file gets a status: "indexed" (searchable now), "queued" (an image the
    vision model will describe in the background) or "stored" (saved, but its
    format has no text that can be indexed).
    """
    if not rag_engine_optimized:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")
    target = _resolve_folder(folder)

    saved, results = [], []
    for upload in files:
        name = _clean_name(upload.filename or "")
        if not name:
            results.append({"name": upload.filename or "", "status": "error", "message": "Invalid file name"})
            continue
        path = _unique_path(target, name)
        with open(path, "wb") as out:
            shutil.copyfileobj(upload.file, out)
        await upload.close()
        saved.append(path)
        results.append({"name": os.path.basename(path), "path": _relpath(path),
                        "size": os.path.getsize(path), "status": "stored"})

    indexed = await rag_engine_optimized.add_files(
        [p for p in saved if not os.path.basename(p).lower().startswith("readme")])   # README files are never indexed
    for r in results:
        info = indexed.get(os.path.join(_data_root(), r.get("path", "")))
        if not info:
            continue
        r["documents"] = info["documents"]
        if info["error"]:
            r["message"] = f"Saved, but could not be read: {info['error']}"
        elif info["documents"]:
            r["status"] = "indexed"
        elif info["images_queued"]:
            r["status"] = "queued"
        else:
            r["message"] = "Saved, but this format has no text to index"
    logger.info(f"[/api/import] {len(saved)} file(s) into '{_relpath(target) or '/'}'")
    return {"folder": _relpath(target), "files": results}


# -------------------------------------------------
# Run Server
# -------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    # No reload mode: with reload, uvicorn reserves the port at once but only
    # starts answering after the (minutes-long) index build. Under WSL's
    # mirrored networking that leaves localhost:8000 unreachable for the whole
    # run. Without reload the port opens only when the server is ready.
    # Restart the server by hand after editing the code.
    uvicorn.run("main:app", host="0.0.0.0", port=8000)
