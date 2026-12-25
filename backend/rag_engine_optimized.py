"""
Clip 3: Optimized RAG Engine with Production Enhancements
=========================================================

This module provides an optimized engine with production-ready features:

  1. METADATA ENRICHMENT
     - Rich metadata fields (severity, owner, version, last_updated)
     - Metadata influences retrieval precision, not just display
     
  2. HYBRID RETRIEVAL  
     - Combines vector similarity with BM25 keyword matching
     - Catches exact matches (error codes, product names) that vectors miss
     
  3. RERANKING
     - Reorders retrieved chunks by relevance before sending to LLM
     - Uses local sentence-transformer model (no external API needed)
     
  4. KNOWLEDGE FRESHNESS
     - Tracks document versions via metadata
     - Demonstrates how updated documents surface over stale ones
     
  5. OPERATIONAL METRICS
     - Retrieval timing, chunk counts, hybrid match indicators
     - Simple signals for monitoring RAG health

           All enhancements here show the "production-optimized" state.

Why This Matters for Production RAG:
- Vector search alone misses exact keyword matches
- Unranked results may bury the most relevant content
- Stale embeddings return outdated answers
- Without metrics, you can't improve what you can't measure
"""

import os
import re
import io
import json
import asyncio
import hashlib
import time
import logging
import math
from typing import List, Dict, Any, Optional, Callable
from datetime import datetime
import pandas as pd

# -------------------------------------------------
# LlamaIndex Core Components
# -------------------------------------------------
from llama_index.core import (
    Document,
    VectorStoreIndex,
    StorageContext,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.retrievers import BaseRetriever

# -------------------------------------------------
# LlamaIndex Integration Packages
# -------------------------------------------------
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.qdrant import QdrantVectorStore

# -------------------------------------------------
# Clip 3: Hybrid Retrieval (BM25 + Vector)
# -------------------------------------------------
# BM25 is a keyword-based ranking algorithm that excels at:
# - Exact term matching (error codes, product names)
# - Queries with specific technical terminology
# - Cases where semantic similarity misses the mark
from rank_bm25 import BM25Okapi
from row_filter import filter_rows

# The statement the answer check asks a decision model to rate (Ollama /v1/systemone).
GROUNDED_DECISION = {
    "type": "noul",
    "instructions": "Every claim and value in the answer is supported by the excerpts.",
    "criteria": {
        "true": "The excerpts state everything the answer says, for the item the question asks about.",
        "false": "The answer states a value, name or claim that the excerpts do not support.",
    },
}

# -------------------------------------------------
# Clip 3: Local Reranking (No External API Required)
# -------------------------------------------------
# Reranking re-scores retrieved chunks using a cross-encoder model.
# This is more accurate than initial retrieval but slower.
# We use a local model to avoid requiring additional API keys.
from llama_index.core.postprocessor import SentenceTransformerRerank

# Qdrant client
from qdrant_client import QdrantClient

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")
SPREADSHEET_EXTENSIONS = (".xlsx", ".xlsm", ".xls", ".ods")
HTML_EXTENSIONS = (".html", ".htm", ".xhtml")
# Formats with a dedicated parser. Any other file is still accepted: it is
# indexed as plain text if it decodes as text, otherwise stored but not indexed.
SUPPORTED_EXTENSIONS = (
    (".csv", ".tsv", ".txt", ".md", ".docx", ".pptx", ".pdf", ".rtf", ".odt", ".odp")
    + SPREADSHEET_EXTENSIONS + HTML_EXTENSIONS + IMAGE_EXTENSIONS
)

logger = logging.getLogger(__name__)


# A form block (a quote or cost breakdown) longer than this is split like any other text.
WHOLE_BLOCK_MAX_CHARS = 4000


class WholeBlock(str):
    """Extracted text that must stay in one chunk (a form block from a sheet).

    title is the block's first row (for example "Quote #2.4 - Office link ..."),
    used to find the block when a question names it.
    """
    title = ""

    @classmethod
    def titled(cls, text: str, title: str) -> "WholeBlock":
        block = cls(text)
        block.title = title
        return block


def _norm_title(text: str) -> str:
    """Lower-case words, numbers, # and . only: for comparing a question with a block title."""
    return re.sub(r"[^a-z0-9#.]+", " ", text.lower()).strip(" .")


def _title_key(title: str) -> str:
    """A title's leading name: "quote #2.4" from "Quote #2.4 - Office link | 12-month contract"."""
    return _norm_title(re.split(r"\s+[-–|]\s+", title)[0])


def _inside(a: str, b: str):
    """Match a in b as whole words: "#1.1" is not inside "#1.10"."""
    return re.search(rf"(?<![a-z0-9#.]){re.escape(a)}(?![a-z0-9.])", b)


# Wording that asks for a whole form ("show me the cost breakdown for quote #2.4").
# Any word outside both sets (a line item, "how much", "discount", "compare") means
# the question wants something more specific, so the LLM answers it.
WHOLE_FORM_ASKS = set("breakdown form table detail details show display give view see full whole "
                      "complete entire everything".split())
WHOLE_FORM_FILLER = set("me us the a an of for in from to on please can could you i we need want "
                        "would like get what is s are solution reference ref quote quotation".split())
# Extra wording allowed when asking for every form ("list all solution references and their details").
ALL_FORMS_WORDS = set("list all every each and with its their them there available".split())


class OptimizedRAGEngine:
    """
    Production-optimized RAG engine for Clip 3.
    
    This engine demonstrates how to build a mature, maintainable RAG system
    that handles real-world challenges like:
    
    - Keyword queries that vector search misses
    - Results that need relevance reordering
    - Knowledge bases that change over time
    - Operational visibility for troubleshooting
    
    Teaching Note:
    --------------
    """
    
    def __init__(
        self,
        data_path: str,
        qdrant_url: str,
        collection_name: str,
        ollama_base_url: str = "http://localhost:11434",
        vision_model: Optional[str] = None,   # e.g. "qwen2.5vl:7b"; None/"" disables image indexing
        llm_model: str = "gemma4:26b",
        # -------------------------------------------------
        # Clip 2 Parameters (inherited from optimized config)
        # -------------------------------------------------
        chunk_size: int = 384,           # Fits the 512-token limit of embedder and reranker
        chunk_overlap: int = 48,          # More overlap = better continuity
        embedding_model: str = "granite-embedding:278m",  # Higher quality embeddings
        similarity_top_k: int = 8,        # More diverse retrieval
        # -------------------------------------------------
        # Clip 3 Parameters (NEW production features)
        # -------------------------------------------------
        enable_hybrid: bool = True,       # BM25 + Vector hybrid retrieval
        enable_reranking: bool = True,    # Cross-encoder reranking
        bm25_top_k: int = 5,              # How many BM25 results to merge
        rerank_top_n: int = 5,            # Final results after reranking
        rerank_model: str = "BAAI/bge-reranker-v2-m3",
        check_model: Optional[str] = None,   # e.g. "kev:4b-q4_K_M"; None/"" skips the answer check
        check_threshold: float = 0.92,       # grounded-probability cut-off (decision models only)
    ):
        """
        Initialize the optimized RAG engine with production features.
        
        Teaching Note:
        --------------
        Notice how we have explicit flags for each feature.
        This makes it easy to demonstrate before/after comparisons
        and helps students understand what each feature contributes.
        """
        # -------------------------------------------------
        # Store Configuration
        # -------------------------------------------------
        self.data_path = data_path
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name
        self.ollama_base_url = ollama_base_url
        self.vision_model = vision_model or None
        self.image_cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".image_cache")
        self.pending_images: List[Dict[str, Any]] = []   # images still to be described
        self.image_stats = {"found": 0, "indexed": 0, "pending": 0, "failed": 0}
        self._image_task = None
        self._seen_image_shas: set = set()
        self._cached_image_docs: List[Document] = []   # image docs from cache, found while parsing office files
        self._import_lock = asyncio.Lock()             # one import at a time
        self.llm_model = llm_model
        
        # Chunk settings (Clip 2)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_model = embedding_model
        self.similarity_top_k = similarity_top_k
        
        # Feature flags (Clip 3)
        self.enable_hybrid = enable_hybrid
        self.enable_reranking = enable_reranking
        self.bm25_top_k = bm25_top_k
        self.rerank_top_n = rerank_top_n
        self.rerank_model = rerank_model
        self.check_model = check_model or None
        self.check_threshold = check_threshold
        
        # -------------------------------------------------
        # Initialize LlamaIndex Components
        # -------------------------------------------------
        
        # LLM for generating final answers
        self.llm = Ollama(
            model=llm_model,
            base_url=ollama_base_url,
            request_timeout=1800.0,
            # these would otherwise spend minutes "thinking" before answering
            thinking=False if llm_model.startswith(("gemma4", "qwen3")) else None,
            temperature=0.1,  # Low temperature for factual responses
            # Room for ~10 retrieved chunks plus a long answer. Ollama's
            # default context (a few thousand tokens) would silently truncate
            # the retrieved context.
            context_window=16384,
            additional_kwargs={"num_ctx": 16384, "num_predict": 2048},
            keep_alive="60m",  # keep the model in memory between questions
        )
        
        # Embedding model for semantic search
        self.embed_model = OllamaEmbedding(
            model_name=embedding_model,
            base_url=ollama_base_url
        )
        
        # Node parser for chunking documents
        self.node_parser = SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            # Split on lines first, so a table row (such as a long vendor
            # list) stays in one chunk instead of being cut mid-sentence.
            paragraph_separator="\n",
        )
        # Form blocks (quotes, cost breakdowns) stay in one chunk: split across
        # chunks, their lines get retrieved separately, out of order or not at all.
        self.whole_parser = SentenceSplitter(
            chunk_size=2048, chunk_overlap=0, paragraph_separator="\n")
        
        # -------------------------------------------------
        # Clip 3: Reranker (Local Model)
        # -------------------------------------------------
        # Why reranking matters:
        # - Initial retrieval optimizes for RECALL (find relevant docs)
        # - Reranking optimizes for PRECISION (order by relevance)
        # - LLMs are sensitive to context order - top chunks matter most
        #
        # We use a local cross-encoder model that runs on CPU.
        # In production, you might use Cohere Rerank for speed.
        if self.enable_reranking:
            self.reranker = SentenceTransformerRerank(
                model=self.rerank_model,
                top_n=self.rerank_top_n
            )
            logger.info(f"✓ Reranker initialized ({self.rerank_model})")
        else:
            self.reranker = None
        
        # -------------------------------------------------
        # State Variables (initialized during initialize())
        # -------------------------------------------------
        self.client = None
        self.vector_store = None
        self.index = None
        self.documents = []
        self.nodes = []  # Parsed nodes for BM25
        self.bm25_index = None  # BM25 index for keyword search
        
        # -------------------------------------------------
        # Clip 3: Metrics Collection
        # -------------------------------------------------
        # These help monitor RAG system health in production
        self.last_query_metrics = {}
        
    async def initialize(self):
        """
        Initialize the complete RAG pipeline.
        
        This method:
        1. Loads documents with rich metadata
        2. Connects to Qdrant vector store
        3. Builds the vector index
        4. Creates BM25 index for hybrid retrieval (if enabled)
        """
        logger.info("="*60)
        logger.info("Initializing OPTIMIZED RAG Engine (Clip 3)")
        logger.info("="*60)
        
        # -------------------------------------------------
        # Step 1: Load Documents with Rich Metadata
        # -------------------------------------------------
        logger.info("\n[Step 1] Loading documents with metadata enrichment...")
        self.documents = self._load_documents_with_metadata()
        logger.info(f"  ✓ Loaded {len(self.documents)} documents")
        
        # -------------------------------------------------
        # Step 2: Connect to Qdrant
        # -------------------------------------------------
        logger.info("\n[Step 2] Connecting to Qdrant vector store...")
        self.client = QdrantClient(url=self.qdrant_url)
        # Rebuild from scratch on every startup so chunks from removed/changed
        # files (or earlier runs) never linger. This must happen BEFORE the
        # vector store is created, because it creates the collection on init.
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
            logger.info(f"  Dropped existing Qdrant collection: {self.collection_name}")
        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=self.collection_name
        )
        logger.info(f"  ✓ Connected to Qdrant collection: {self.collection_name}")
        
        # -------------------------------------------------
        # Step 3: Build Vector Index
        # -------------------------------------------------
        logger.info("\n[Step 3] Building vector index...")
        await self._build_index()
        logger.info("  ✓ Vector index built")
        
        # -------------------------------------------------
        # Step 4: Build BM25 Index for Hybrid Retrieval
        # -------------------------------------------------
        if self.enable_hybrid:
            logger.info("\n[Step 4] Building BM25 index for hybrid retrieval...")
            self._build_bm25_index()
            logger.info("  ✓ BM25 index built")

        # Warm up the LLM so the first user question doesn't pay the
        # (minutes-long on CPU) cost of loading the model into memory.
        try:
            logger.info("\n[Step 5] Warming up LLM...")
            t0 = time.time()
            self.llm.complete("Reply with OK.")
            logger.info(f"  ✓ LLM warm ({time.time() - t0:.1f}s)")
        except Exception as e:
            logger.warning(f"  LLM warm-up skipped: {type(e).__name__}: {e}")
        
        if self.pending_images:
            self._image_task = asyncio.create_task(self._index_pending_images())

        logger.info("\n" + "="*60)
        logger.info("✓ Optimized RAG Engine Ready!")
        logger.info("  Features enabled:")
        logger.info(f"    - Rich metadata: YES")
        logger.info(f"    - Hybrid retrieval: {self.enable_hybrid}")
        logger.info(f"    - Reranking: {self.enable_reranking}")
        logger.info("="*60 + "\n")
    
    def _load_documents_with_metadata(self) -> List[Document]:
        """
        Load documents from CSV with rich metadata extraction.
        
        Clip 3 Enhancement: Metadata-Driven Retrieval
        ---------------------------------------------
        
        Why metadata matters for RAG:
        
        1. SEVERITY field
           - Helps prioritize critical issues in search results
           - Enables filtering by urgency level
           - Example: "Critical" VPN outages surface before "Low" priority items
        
        2. OWNER field  
           - Identifies responsible team for routing
           - Enables team-specific knowledge filtering
           - Example: Filter to only "Network Team" documents
        
        3. VERSION field
           - Tracks document freshness
           - Newer versions should surface over older ones
           - Example: "VPN Guide v2.0" appears before "v1.0"
        
        4. LAST_UPDATED field
           - Identifies potentially stale content
           - Enables time-based filtering
           - Example: Prefer documents updated in last 90 days
        
        5. ERROR_CODE field
           - Enables exact-match retrieval via BM25
           - Critical for technical troubleshooting
           - Example: "ERR-1302" matches exact error code queries
        """
        files = self._discover_source_files()
        logger.info(f"  Found {len(files)} source file(s): {[os.path.basename(f) for f in files]}")

        documents: List[Document] = []
        for path in files:
            try:
                documents.extend(self._load_file(path))
            except Exception as e:
                logger.warning(f"  Skipping {os.path.basename(path)}: {type(e).__name__}: {e}")

        documents.extend(self._cached_image_docs)
        self._cached_image_docs = []
        self.image_stats["pending"] = len(self.pending_images)
        if self.image_stats["found"]:
            logger.info(f"  Images: {self.image_stats['found']} found, "
                        f"{self.image_stats['indexed']} from cache, {len(self.pending_images)} to describe in background")
        logger.info(f"  Loaded {len(documents)} documents from {len(files)} file(s)")
        return documents

    def _discover_source_files(self) -> List[str]:
        """Return all files under data_path (any format; _load_file decides what is indexable).

        data_path may be a single file or a directory (scanned recursively).
        A missing directory is created. README and hidden files are skipped.
        An empty folder is allowed: files can be imported later.
        """
        if not os.path.exists(self.data_path):
            os.makedirs(self.data_path, exist_ok=True)
            logger.info(f"  Created empty data folder: {self.data_path}")
        if os.path.isfile(self.data_path):
            return [self.data_path]

        files = []
        for root, dirs, names in os.walk(self.data_path):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for name in sorted(names):
                if name.startswith(".") or name.lower().startswith("readme"):
                    continue
                files.append(os.path.join(root, name))
        if not files:
            logger.warning(f"  No files found in {self.data_path}: import some to start answering questions")
        return files

    # ------------------------------------------------------------------
    # Per-file loading (any format)
    # ------------------------------------------------------------------
    def _load_file(self, path: str) -> List[Document]:
        """Load one file into Documents, choosing a parser by extension.

        Files with no dedicated parser are read as plain text when they decode
        as text (logs, JSON, XML, YAML, code, ...). Binary files of unknown
        format return [] (they stay in the folder but are not indexed).
        """
        ext = os.path.splitext(path)[1].lower()
        if ext == ".csv":
            return self._load_csv_file(path)
        if ext == ".tsv":
            return self._load_csv_file(path, sep="\t")
        if ext in IMAGE_EXTENSIONS:
            with open(path, "rb") as f:
                return self._collect_image(os.path.basename(path), "", f.read())
        if ext in (".docx", ".pptx") + SPREADSHEET_EXTENSIONS:
            return self._make_text_documents(path, self._extract_office_file(path, ext))
        if ext == ".pdf":
            return self._make_text_documents(path, self._extract_pdf(path))
        if ext in HTML_EXTENSIONS:
            return self._make_text_documents(path, [("", self._extract_html(path))])
        if ext == ".rtf":
            from striprtf.striprtf import rtf_to_text
            return self._make_text_documents(path, [("", rtf_to_text(self._read_text(path) or ""))])
        if ext in (".odt", ".odp"):
            return self._make_text_documents(path, [("", self._extract_odf(path))])
        text = self._read_text(path)
        if text is None:
            logger.info(f"  Stored but not indexed (unreadable binary format): {os.path.basename(path)}")
            return []
        return self._text_document(path, text)

    @staticmethod
    def _read_text(path: str) -> Optional[str]:
        """Return the file's text, or None if it looks binary."""
        with open(path, "rb") as f:
            data = f.read()
        if b"\x00" in data[:8192]:
            return None
        for enc in ("utf-8-sig", "cp1252"):
            try:
                return data.decode(enc)
            except UnicodeDecodeError:
                continue
        return None

    @staticmethod
    def _extract_pdf(path: str) -> List[tuple]:
        """One part per PDF page that has text (scanned pages without a text layer are empty)."""
        from pypdf import PdfReader
        reader = PdfReader(path)
        return [(f"page {i}", page.extract_text() or "") for i, page in enumerate(reader.pages, 1)]

    @staticmethod
    def _extract_html(path: str) -> str:
        import lxml.html
        tree = lxml.html.parse(path)
        for bad in tree.xpath("//script|//style|//noscript"):
            bad.drop_tree()
        # Keep block elements apart, so "<h1>A</h1><p>B</p>" reads "A\nB", not "AB".
        for el in tree.xpath("//p|//div|//br|//li|//tr|//h1|//h2|//h3|//h4|//h5|//h6|//section|//article"):
            el.tail = "\n" + (el.tail or "")
        text = tree.getroot().text_content() if tree.getroot() is not None else ""
        return re.sub(r"\n\s*\n+", "\n\n", text)

    @staticmethod
    def _extract_odf(path: str) -> str:
        from odf.opendocument import load
        from odf import text as odf_text, teletype
        doc = load(path)
        paras = doc.getElementsByType(odf_text.H) + doc.getElementsByType(odf_text.P)
        return "\n".join(t for t in (teletype.extractText(p).strip() for p in paras) if t)

    async def add_files(self, paths: List[str]) -> Dict[str, Dict[str, Any]]:
        """Index newly imported files into the running engine.

        Returns {path: {"documents": n, "images_queued": n, "error": str|None}}.
        documents == 0 and no images queued means stored but not indexed
        (unreadable format or no text).
        """
        async with self._import_lock:
            added: Dict[str, Dict[str, Any]] = {}
            docs: List[Document] = []
            for path in paths:
                queued_before, error = len(self.pending_images), None
                try:
                    file_docs = await asyncio.to_thread(self._load_file, path)
                except Exception as e:
                    logger.warning(f"[Import] {os.path.basename(path)} not indexed: {type(e).__name__}: {e}")
                    file_docs, error = [], f"{type(e).__name__}: {e}"
                file_docs += self._cached_image_docs
                self._cached_image_docs = []
                added[path] = {"documents": len(file_docs),
                               "images_queued": len(self.pending_images) - queued_before,
                               "error": error}
                docs.extend(file_docs)
            if docs:
                await asyncio.to_thread(self._add_documents_live, docs)
            self.image_stats["pending"] = len(self.pending_images)
            if self.pending_images and (self._image_task is None or self._image_task.done()):
                self._image_task = asyncio.create_task(self._index_pending_images())
            logger.info(f"[Import] {len(paths)} file(s), {len(docs)} document(s) added")
            return added

    # ------------------------------------------------------------------
    # Image indexing (vision model -> text description -> normal indexes)
    # ------------------------------------------------------------------
    def _iter_pictures(self, shapes):
        """Yield picture shapes, descending into groups."""
        for shape in shapes:
            if shape.shape_type == 13:        # PICTURE
                yield shape
            elif shape.shape_type == 6:       # GROUP
                yield from self._iter_pictures(shape.shapes)

    def _cache_path(self, sha: str) -> str:
        tag = hashlib.md5((self.vision_model or "").encode()).hexdigest()[:8]
        return os.path.join(self.image_cache_dir, f"{sha}_{tag}.json")

    def _collect_image(self, source: str, label: str, data: bytes, context: str = "") -> List[Document]:
        """Register an image for indexing.

        Returns a Document right away if its description is already cached;
        otherwise queues it for background description and returns [].
        """
        if not self.vision_model:
            return []
        try:
            from PIL import Image
            w, h = Image.open(io.BytesIO(data)).size
        except Exception as e:
            logger.warning(f"  Skipping unreadable image in {source}: {e}")
            return []
        if min(w, h) < 80 or len(data) < 4000:       # icons, bullets, logos
            return []

        sha = hashlib.sha256(data).hexdigest()
        if sha in self._seen_image_shas:             # same picture reused (e.g. on several slides)
            return []
        self._seen_image_shas.add(sha)
        self.image_stats["found"] += 1
        number = self.image_stats["found"]
        entry = {"source": source, "label": label, "context": context, "sha": sha, "data": data, "n": number}
        cache = self._cache_path(sha)
        if os.path.exists(cache):
            try:
                with open(cache, encoding="utf-8") as f:
                    desc = json.load(f)["description"]
                self.image_stats["indexed"] += 1
                return [self._make_image_document(entry, desc)]
            except Exception:
                pass
        self.pending_images.append(entry)
        return []

    def _make_image_document(self, entry: Dict[str, Any], description: str) -> Document:
        stem = os.path.splitext(entry["source"])[0]
        is_standalone = os.path.splitext(entry["source"])[1].lower() in IMAGE_EXTENSIONS
        where = f" ({entry['label']})" if entry["label"] else ""
        title = stem if is_standalone else f"{stem}{where} image {entry['n']}"
        ctx = f"\nNearby text: {entry['context']}" if entry["context"] else ""
        return Document(
            text=f"Title: {title}\n\nImage (chart, exhibit, photo or diagram) described by a vision model.{ctx}\n\n{description}",
            metadata={
                "doc_id": f"img:{entry['sha'][:12]}", "title": title, "system": "Unknown",
                "category": "Image", "severity": "Medium", "owner": "Unassigned", "version": "1.0",
                "last_updated": "", "error_code": "", "priority": "Medium", "tags": "image",
                "source_file": entry["source"],
            },
            id_=f"img_{entry['sha'][:16]}",
        )

    def _describe_image(self, data: bytes) -> str:
        """Ask the vision model for a searchable text description (OCR + chart data)."""
        import ollama
        from PIL import Image
        im = Image.open(io.BytesIO(data)).convert("RGB")
        im.thumbnail((1024, 1024))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        prompt = ("Describe this image in detail so it can be found by text search. "
                  "Transcribe all visible text exactly. If it is a chart, table, exhibit or diagram, "
                  "give its title, axes, legend, every label and every data value, and state the main takeaway. "
                  "Use plain text only, no Markdown.")
        client = ollama.Client(host=self.ollama_base_url, timeout=1800)
        resp = client.chat(
            model=self.vision_model,
            messages=[{"role": "user", "content": prompt, "images": [buf.getvalue()]}],
            options={"num_ctx": 8192, "num_predict": 900, "temperature": 0.1},
            keep_alive=0,      # free RAM for the answer LLM straight after
        )
        return resp["message"]["content"].strip()

    def _parse_nodes(self, docs: List[Document]) -> list:
        """Chunk documents; form blocks marked keep_whole stay in one chunk."""
        whole = [d for d in docs if d.metadata.get("keep_whole")]
        rest = [d for d in docs if not d.metadata.get("keep_whole")]
        nodes = self.node_parser.get_nodes_from_documents(rest) if rest else []
        if whole:
            nodes += self.whole_parser.get_nodes_from_documents(whole)
        return nodes

    def _add_documents_live(self, docs: List[Document]):
        """Add documents to the running vector + BM25 indexes."""
        nodes = self._parse_nodes(docs)
        self.index.insert_nodes(nodes)
        self.documents.extend(docs)
        self.nodes.extend(nodes)             # append-only, so the old BM25 index stays valid until swapped
        if self.enable_hybrid:
            self._build_bm25_index()

    async def _index_pending_images(self):
        """Background task: describe queued images one by one and index them."""
        logger.info(f"[Images] Describing {len(self.pending_images)} image(s) in the background with {self.vision_model}...")
        os.makedirs(self.image_cache_dir, exist_ok=True)
        k = 0
        # A while loop, not a snapshot: images queued by an import while this runs are picked up too.
        while self.pending_images:
            entry = self.pending_images[0]
            k += 1
            total = k - 1 + len(self.pending_images)
            t0 = time.time()
            try:
                desc = await asyncio.to_thread(self._describe_image, entry["data"])
                if not desc:
                    raise ValueError("empty description")
                with open(self._cache_path(entry["sha"]), "w", encoding="utf-8") as f:
                    json.dump({"source": entry["source"], "label": entry["label"], "description": desc}, f)
                doc = self._make_image_document(entry, desc)
                await asyncio.to_thread(self._add_documents_live, [doc])
                self.image_stats["indexed"] += 1
                logger.info(f"[Images] {k}/{total} indexed: {entry['source']} {entry['label']} ({time.time()-t0:.0f}s)")
            except Exception as e:
                self.image_stats["failed"] += 1
                logger.warning(f"[Images] {k}/{total} failed: {entry['source']} {entry['label']}: {type(e).__name__}: {e}")
            self.pending_images.remove(entry)
            self.image_stats["pending"] = len(self.pending_images)
        logger.info(f"[Images] Done: {self.image_stats}")

    def _extract_docx_sections(self, path: str) -> List[tuple]:
        """Extract a .docx in document order, split into sections.

        - Paragraphs and tables are read in the order they appear (python-docx
          alone returns all paragraphs first, which separates a table from the
          heading above it).
        - A new section starts at a numbered header ("04   TITLE") or any
          Heading-styled paragraph once the current section has content.
        - Table rows are written as "Column: value | Column: value" and
          prefixed with the section name, so each row stays meaningful when
          it lands in its own chunk.
        """
        import re
        import docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        d = docx.Document(path)
        numbered = re.compile(r"^\w{2}\s{2,}\S")

        sections: List[tuple] = []          # (label, [lines])
        label, lines = "", []
        image_docs: List[Document] = []     # images already described (cached)

        def flush():
            if any(l.strip() for l in lines):
                sections.append((label, list(lines)))

        for child in d.element.body.iterchildren():
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                para = Paragraph(child, d)
                text = para.text.strip()
                # Pictures usually sit in paragraphs without any text, so collect
                # them before the empty-paragraph skip below.
                for rid in child.xpath(".//a:blip/@r:embed"):
                    try:
                        blob = d.part.related_parts[rid].blob
                    except KeyError:
                        continue
                    ctx = " ".join(lines[-3:])[:300]
                    image_docs.extend(self._collect_image(os.path.basename(path), label, blob, ctx))
                if not text:
                    continue
                style = (para.style.name or "") if para.style is not None else ""
                is_header = bool(numbered.match(para.text)) or style.startswith("Heading")
                if is_header and len(lines) >= 2:
                    flush()
                    label, lines = re.sub(r"\s+", " ", text), []
                elif is_header and not label:
                    label = re.sub(r"\s+", " ", text)
                lines.append(text)
            elif tag == "tbl":
                table = Table(child, d)
                rows = [[re.sub(r"\s+", " ", c.text).strip() for c in r.cells] for r in table.rows]
                rows = [r for r in rows if any(r)]
                if not rows:
                    continue
                prefix = f"[{label}] " if label else ""
                if len(rows) > 1 and len(set(rows[0])) > 1:
                    header = rows[0]
                    for r in rows[1:]:
                        cells = [f"{h}: {v}" if h else v for h, v in zip(header, r) if v]
                        lines.append(prefix + " | ".join(cells))
                else:
                    for r in rows:
                        lines.append(prefix + " | ".join(c for c in r if c))
        flush()

        self._cached_image_docs.extend(image_docs)
        return [(lbl, "\n".join(ls)) for lbl, ls in sections]

    @staticmethod
    def _cell_text(v) -> str:
        """Format a spreadsheet cell: no NaN, no trailing .0, tidy floats."""
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            return ""
        if isinstance(v, float):
            return str(int(v)) if v.is_integer() else f"{v:.4f}".rstrip("0").rstrip(".")
        return re.sub(r"\s+", " ", str(v)).strip()

    @staticmethod
    def _format_number(v, fmt: Optional[str]) -> Optional[str]:
        """Render a number the way Excel shows it ("$741.00", "3,800.00", "15%").

        Without this a cell shown as $741.00 is indexed as 741, so answers lose
        the currency symbol and decimals of the source. Returns None for formats
        it does not handle (General, text, dates), which keeps the plain value.
        """
        if fmt in (None, "", "General", "@") or isinstance(v, bool):
            return None
        sec = fmt.split(";")[0]
        sec = re.sub(r"\[\$([^\]-]*)[^\]]*\]", lambda m: f'"{m.group(1)}"', sec)  # [$HK$-409] -> "HK$"
        sec = re.sub(r"\[[^\]]*\]", "", sec)                                        # colours, conditions
        if re.search(r"[ymdhs]", re.sub(r'"[^"]*"', "", sec), re.I):
            return None                                                             # a date/time format
        core = re.search(r"[#0][#0,]*(\.[0#]+)?", sec)
        if not core:
            return None

        def literal(t):
            t = re.sub(r"_.|\*.", "", t)                     # padding and fill characters
            return re.sub(r'"([^"]*)"|\\(.)', lambda m: m.group(1) or m.group(2) or "", t)

        before, after = literal(sec[:core.start()]), literal(sec[core.end():])
        pct = "%" in after
        num = float(v) * (100 if pct else 1)
        decimals = len(core.group(1)) - 1 if core.group(1) else 0
        body = f"{abs(num):,.{decimals}f}" if "," in core.group(0) else f"{abs(num):.{decimals}f}"
        return f"{'-' if num < 0 else ''}{before}{body}{after}".strip()

    def _excel_frames(self, path: str) -> Dict[str, "pd.DataFrame"]:
        """Sheets of an .xlsx/.xlsm as text cells, numbers formatted as Excel shows them."""
        import openpyxl
        wb = openpyxl.load_workbook(path, data_only=True)
        frames = {}
        for ws in wb.worksheets:
            rows = []
            for row in ws.iter_rows():
                cells = []
                for c in row:
                    v = c.value
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        v = self._format_number(v, c.number_format) or v
                    elif hasattr(v, "hour") and hasattr(v, "date") and (v.hour, v.minute, v.second) == (0, 0, 0):
                        v = v.date().isoformat()                         # a date, not a timestamp
                    cells.append(v)
                rows.append(cells)
            frames[ws.title] = pd.DataFrame(rows, dtype=object)
        wb.close()
        return frames

    def _sheet_table(self, name: str, sdf: "pd.DataFrame"):
        """Turn a sheet into (preamble, row_lines) where every row repeats its column names.

        If the sheet has no table structure, returns (plain_text, []).

        Without this, a row such as `Port | 10 Gbps | 4800 | 4000 | 3800 ...`
        is meaningless once it lands in a chunk that doesn't contain the header
        row. We find the header row (the first wide row followed by another wide
        row) and write each data row as `Column: value | Column: value`.
        """
        raw = [[self._cell_text(v) for v in r] for r in sdf.itertuples(index=False)]
        if not any(any(r) for r in raw):
            return "", []

        # A sheet can stack several tables, each with its own header row, separated by
        # blank rows (prices, then add-on fees, then services). Split on blank rows and
        # find a header per block, so one table's rows never get another table's columns.
        blocks, cur = [], []
        for r in raw:
            if any(r):
                cur.append(r)
            elif cur:
                blocks.append(cur)
                cur = []
        if cur:
            blocks.append(cur)

        def find_header(rows):
            width = max(sum(1 for c in r if c) for r in rows)
            need = max(2, int(width * 0.6))
            wide = lambda r: sum(1 for c in r if c) >= need
            return next((i for i in range(min(len(rows) - 1, 15))
                         if wide(rows[i]) and wide(rows[i + 1])), None)

        def looks_like_data(r):
            # a header row is labels; a data row carries numbers (prices, speeds, counts)
            return any(re.fullmatch(r"[$€£¥]?\s?-?[\d,]*\.?\d+\s?%?", c) for c in r if c)

        def is_form(header_row, data_rows):
            """True when the block is a laid-out form (a quote or cost breakdown), not a table.

            In a real table every value sits under a column name. In a form, the
            "header" is just the first line item: notes and totals land in columns
            with no name, and section labels sit alone on their row. Labelling such
            rows with the first row's cells ("Item: a. Router rental") misleads the
            LLM, so these blocks are kept verbatim instead.
            """
            cells = misfit = 0
            for r in data_rows:
                filled = [i for i, c in enumerate(r) if c]
                cells += len(filled)
                misfit += sum(1 for i in filled if i >= len(header_row) or not header_row[i])
                if len(filled) == 1 and len(data_rows) > 2:
                    misfit += 1          # a section label on its own row
            return cells > 0 and misfit / cells > 0.2

        def verbatim(rows):
            # each row as its cells in order, the way it reads in the sheet
            return "\n".join(" | ".join(c for c in r if c) for r in rows)

        prefix = f"[{name}]"
        lines, caption, plain = [], [], []
        header, title = None, ""
        for rows in blocks:
            if header and not caption and looks_like_data(rows[0]) and \
                    sum(1 for c in rows[0] if c) >= max(2, int(sum(1 for c in header if c) * 0.6)):
                # a blank spacer row inside one table: keep the previous header
                header_idx = -1
            else:
                header_idx = find_header(rows)
                if header_idx is None:
                    text = " ".join(" | ".join(c for c in r if c) for r in rows)
                    # a short title/caption above the next table, or trailing notes
                    (caption if len(text) < 400 and len(blocks) > 1 else plain).append(text)
                    continue
                if is_form(rows[header_idx], rows[header_idx + 1:]):
                    # Keep the whole form as one entry, in sheet order, so a question
                    # about it gets every line (and only its lines) from one chunk.
                    lines.append(WholeBlock.titled("\n".join(caption + [prefix, verbatim(rows)]),
                                                   " | ".join(c for c in rows[0] if c)))
                    caption, header = [], None
                    continue
                header = rows[header_idx]
                title = " ".join(caption + [c for r in rows[:header_idx] for c in r if c])
                caption = []
            for r in rows[header_idx + 1:]:
                cells = []
                for h, v in zip(header, r):
                    if not v or re.search(r"screenshot", h, re.I):   # skip empty cells and screenshot file names
                        continue
                    # fractions in "saving"/"%" columns read better as percentages
                    if re.search(r"saving|%|percent|discount", h, re.I):
                        try:
                            f = float(v)
                            if 0 < abs(f) < 1:
                                v = f"{f * 100:.1f}%"
                        except ValueError:
                            pass
                    cells.append(f"{h}: {v}" if h else v)
                if cells:
                    # one "Column: value" pair per line: far easier for a small LLM to read
                    # correctly than a single long "|"-separated line
                    lines.append((f"{title}\n" if title else "") + prefix + "\n" + "\n".join(cells))
        plain = caption + plain
        if not lines:
            return "\n".join(plain), []
        if plain:
            lines.append(prefix + "\n" + "\n".join(plain))
        return "", lines

    def _extract_office_file(self, path: str, ext: str) -> List[tuple]:
        """Extract text from .docx/.pptx/.xlsx as [(part_label, text), ...]."""
        parts: List[tuple] = []
        if ext == ".docx":
            parts = self._extract_docx_sections(path)
        elif ext == ".pptx":
            from pptx import Presentation
            prs = Presentation(path)
            for i, slide in enumerate(prs.slides, 1):
                lines = []
                for shape in slide.shapes:
                    if shape.has_text_frame and shape.text_frame.text.strip():
                        lines.append(shape.text_frame.text.strip())
                    if getattr(shape, "has_table", False) and shape.has_table:
                        for row in shape.table.rows:
                            lines.append(" | ".join(c.text.strip() for c in row.cells))
                for pic in self._iter_pictures(slide.shapes):
                    self._cached_image_docs.extend(
                        self._collect_image(os.path.basename(path), f"slide {i}", pic.image.blob,
                                            " ".join(lines[:2])[:300]))
                if slide.has_notes_slide and slide.notes_slide.notes_text_frame.text.strip():
                    lines.append("Notes: " + slide.notes_slide.notes_text_frame.text.strip())
                parts.append((f"slide {i}", "\n".join(lines)))
        elif ext in SPREADSHEET_EXTENSIONS:
            if ext in (".xlsx", ".xlsm"):
                sheets = self._excel_frames(path)        # keeps Excel's number formats
            else:
                sheets = pd.read_excel(path, sheet_name=None, header=None)
            for name, sdf in sheets.items():
                preamble, row_lines = self._sheet_table(str(name), sdf)
                if not row_lines:                       # no table structure: whole sheet as one part
                    parts.append((f"sheet {name}", preamble))
                    continue
                # One document per row (or per 10 rows for very long sheets) so a retrieved
                # chunk holds only the row(s) it is about, not dozens of look-alike neighbours.
                group = 1 if len(row_lines) <= 500 else 10
                for k in range(0, len(row_lines), group):
                    if isinstance(row_lines[k], WholeBlock):
                        # a form block: its own document, named by its first row (its title)
                        block = row_lines[k].split(f"[{name}]\n", 1)[-1]
                        first = block.split("\n", 1)[0].split(" | ")[0].strip()
                        label = f"sheet {name}: {first[:90]}" if first else f"sheet {name} row {k + 1}"
                        body = row_lines[k]
                        parts.append((label, WholeBlock.titled(f"{preamble}\n{body}" if preamble else body,
                                                               row_lines[k].title)))
                        continue
                    label = f"sheet {name} row {k + 1}" if group == 1 else f"sheet {name} rows {k + 1}-{k + group}"
                    body = "\n\n".join(row_lines[k:k + group])
                    parts.append((label, f"{preamble}\n{body}" if preamble else body))
        return parts

    def _make_text_documents(self, path: str, parts: List[tuple]) -> List[Document]:
        """Wrap extracted (label, text) parts of one file into Documents."""
        source = os.path.basename(path)
        stem = os.path.splitext(source)[0]
        docs = []
        keep_whole = [isinstance(text, WholeBlock) and len(text) <= WHOLE_BLOCK_MAX_CHARS
                      for _, text in parts]
        for i, (label, text) in enumerate(parts):
            text = text.strip()
            if not text:
                continue
            title = f"{stem} ({label})" if label else stem
            doc = Document(
                text=f"Title: {title}\n\n{text}",
                metadata={
                    "doc_id": f"{stem}:{i}", "title": title, "system": "Unknown",
                    "category": "General", "severity": "Medium", "owner": "Unassigned",
                    "version": "1.0", "last_updated": "", "error_code": "",
                    "priority": "Medium", "tags": "", "source_file": source,
                },
                id_=f"doc_{stem}_{i}",
            )
            if keep_whole[i]:
                doc.metadata["keep_whole"] = True
                doc.metadata["block_title"] = getattr(parts[i][1], "title", "")
                doc.excluded_embed_metadata_keys += ["keep_whole", "block_title"]
                doc.excluded_llm_metadata_keys += ["keep_whole", "block_title"]
            docs.append(doc)
        return docs

    def _text_document(self, path: str, text: str) -> List[Document]:
        """Wrap a plain text file (txt, md, log, json, code, ...) as a single document."""
        text = text.strip()
        if not text:
            return []
        stem = os.path.splitext(os.path.basename(path))[0]
        return [Document(
            text=text,
            metadata={
                "doc_id": stem, "title": stem, "system": "Unknown", "category": "General",
                "severity": "Medium", "owner": "Unassigned", "version": "1.0",
                "last_updated": "", "error_code": "", "priority": "Medium", "tags": "",
                "source_file": os.path.basename(path),
            },
            id_=f"doc_{stem}",
        )]

    def _load_csv_file(self, path: str, sep: str = ",") -> List[Document]:
        """Load one CSV/TSV file into documents (one per row).

        Knowledge-base CSVs (title/problem/resolution columns) get rich metadata.
        Any other CSV is indexed like a spreadsheet: one "Column: value" document per row.
        """
        source = os.path.basename(path)
        stem = os.path.splitext(source)[0]
        documents = []
        df = pd.read_csv(path, sep=sep)
        logger.info(f"  Loading {source} with columns: {df.columns.tolist()}")
        if not {"title", "problem", "resolution"} & set(df.columns):
            preamble, row_lines = self._sheet_table(stem, pd.concat([df.columns.to_frame().T, df], ignore_index=True))
            parts = [(f"row {k + 1}", line) for k, line in enumerate(row_lines)] or [("", preamble)]
            return self._make_text_documents(path, parts)

        for idx, row in df.iterrows():
            # -------------------------------------------------
            # Build Document Text
            # -------------------------------------------------
            # We combine all relevant fields into searchable text
            text_parts = []
            
            if 'title' in row and pd.notna(row['title']):
                text_parts.append(f"Title: {row['title']}")
            if 'problem' in row and pd.notna(row['problem']):
                text_parts.append(f"Problem: {row['problem']}")
            if 'resolution' in row and pd.notna(row['resolution']):
                text_parts.append(f"Resolution: {row['resolution']}")
            if 'notes' in row and pd.notna(row['notes']):
                text_parts.append(f"Notes: {row['notes']}")
            
            # -------------------------------------------------
            # Clip 3: Include error codes in searchable text
            # -------------------------------------------------
            # This helps both vector AND BM25 retrieval find error codes
            if 'error_code' in row and pd.notna(row['error_code']):
                text_parts.append(f"Error Code: {row['error_code']}")
            
            text = "\n\n".join(text_parts)
            
            # -------------------------------------------------
            # Extract Rich Metadata (Clip 3 Enhancement)
            # -------------------------------------------------
            metadata = {
                # Basic fields (Clip 1/2)
                "doc_id": f"{stem}:{idx}",
                "source_file": source,
                "title": str(row.get('title', f'Document {idx}')),
                "system": str(row.get('system', 'Unknown')),
                "category": str(row.get('category', 'General')),
                
                # -------------------------------------------------
                # Clip 3: Rich metadata for production RAG
                # -------------------------------------------------
                # These fields improve retrieval precision and enable
                # features like version-aware search and severity filtering
                
                "severity": str(row.get('severity', 'Medium')),
                "owner": str(row.get('owner', 'Unassigned')),
                "version": str(row.get('version', '1.0')),
                "last_updated": str(row.get('last_updated', '')),
                "error_code": str(row.get('error_code', '')) if pd.notna(row.get('error_code', '')) else '',
                "priority": str(row.get('priority', 'Medium')),
                "tags": str(row.get('tags', '')),
            }
            
            doc = Document(
                text=text,
                metadata=metadata,
                id_=f"doc_{stem}_{idx}"
            )
            documents.append(doc)
        
        # -------------------------------------------------
        # Log Metadata Statistics (Operational Visibility)
        # -------------------------------------------------
        severity_counts = df['severity'].value_counts().to_dict() if 'severity' in df.columns else {}
        logger.info(f"  Severity distribution: {severity_counts}")
        
        version_counts = df['version'].value_counts().to_dict() if 'version' in df.columns else {}
        logger.info(f"  Version distribution: {version_counts}")
        
        return documents
    
    async def _build_index(self):
        """
        Build the vector index with LlamaIndex.
        
        This creates embeddings for all document chunks and stores them
        in Qdrant for similarity search.
        """
        # -------------------------------------------------
        # Step 3a: Parse documents into nodes FIRST
        # -------------------------------------------------
        # We do this separately so we can keep a reference to the nodes
        # for BM25 indexing. When using external vector stores like Qdrant,
        # the docstore doesn't always retain all nodes.
        self.nodes = self._parse_nodes(self.documents)
        logger.info(f"  Parsed {len(self.nodes)} text nodes from {len(self.documents)} documents")
        
        storage_context = StorageContext.from_defaults(
            vector_store=self.vector_store
        )
        
        # -------------------------------------------------
        # Step 3b: Build index from pre-parsed nodes
        # -------------------------------------------------
        self.index = VectorStoreIndex(
            nodes=self.nodes,
            storage_context=storage_context,
            embed_model=self.embed_model,
            show_progress=True
        )
    
    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Split text into lowercase words for BM25, ignoring punctuation.

        Used for documents and queries alike, so "(ERR-1302)" matches "ERR-1302?".
        """
        return re.findall(r"\w+", text.lower())

    def _build_bm25_index(self):
        """
        Build BM25 index for keyword-based retrieval.
        
        Clip 3: Why Hybrid Retrieval Matters
        ------------------------------------
        
        Vector search (semantic similarity) has blind spots:
        
        1. EXACT MATCHES
           Query: "Error code ERR-1302"
           Vector search might return general "error" content
           BM25 finds the exact "ERR-1302" document
        
        2. TECHNICAL TERMINOLOGY  
           Query: "RADIUS authentication timeout"
           Vector search might miss if "RADIUS" isn't in training data
           BM25 matches the exact term
        
        3. ACRONYMS AND CODES
           Query: "MFA SSO SAML"
           Vector search may not understand these as related
           BM25 matches documents containing these exact terms
        
        How we combine them:
        - Run BOTH vector and BM25 search
        - Merge results, removing duplicates
        - Rerank the combined set (if enabled)
        
        This gives us the best of both worlds:
        - Semantic understanding from vectors
        - Exact matching from BM25
        """
        if not self.nodes:                   # empty knowledge base: BM25Okapi cannot handle 0 docs
            self.bm25_index = None
            return
        tokenized_corpus = [self._tokenize(node.get_content()) for node in self.nodes]
        
        # Build the BM25 index
        self.bm25_index = BM25Okapi(tokenized_corpus)
        logger.info(f"  BM25 index built with {len(tokenized_corpus)} documents")
    
    def _bm25_search(self, query: str, top_k: int) -> List[NodeWithScore]:
        """
        Perform BM25 keyword search.
        
        Returns nodes with BM25 scores normalized to [0, 1] range.
        """
        if self.bm25_index is None:
            return []
        
        # Tokenize query
        query_tokens = self._tokenize(query)
        
        # Get BM25 scores for all documents
        scores = self.bm25_index.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        # Convert to NodeWithScore objects
        results = []
        max_score = max(scores) if max(scores) > 0 else 1.0
        
        for idx in top_indices:
            if scores[idx] > 0:  # Only include documents with non-zero scores
                # Normalize score to [0, 1]
                normalized_score = scores[idx] / max_score
                node_with_score = NodeWithScore(
                    node=self.nodes[idx],
                    score=normalized_score
                )
                results.append(node_with_score)
        
        return results
    
    async def query(self, question: str,
                    progress: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
        """
        Execute a RAG query with all Clip 3 enhancements.
        
        Pipeline:
        1. Vector retrieval (semantic similarity)
        2. BM25 retrieval (keyword matching) - if hybrid enabled
        3. Merge and deduplicate results
        4. Rerank by relevance - if reranking enabled
        5. Generate answer with LLM
        6. Collect metrics
        
        Teaching Note:
        --------------
        This method shows the complete production RAG pipeline.
        Each step adds value that compounds into better answers.
        """
        if self.index is None:
            raise RuntimeError("Engine not initialized. Call initialize() first.")
        if not self.nodes:
            raise RuntimeError("The knowledge base is empty: import some files first.")

        # The model each step runs on; keyword search and merging use none.
        step_models = {
            "vector": self.embedding_model,
            "rerank": self.rerank_model if self.enable_reranking and self.reranker else None,
            "generate": self.llm_model,
            "check": self.check_model,
        }

        def report(stage: str, status: str, detail: str = "", ms: Optional[float] = None,
                   use_model: bool = True):
            """Tell the caller (the streaming endpoint) which step is running."""
            if progress is None:
                return
            event = {"type": "stage", "stage": stage, "status": status}
            if use_model and step_models.get(stage):
                event["model"] = step_models[stage]
            if detail:
                event["detail"] = detail
            if ms is not None:
                event["ms"] = round(ms, 1)
            try:
                progress(event)
            except Exception as e:  # a closed connection must not break the query
                logger.debug(f"progress callback failed: {e}")
        
        # -------------------------------------------------
        # Start Timing (Operational Metrics)
        # -------------------------------------------------
        start_time = time.time()
        metrics = {
            "query": question,
            "timestamp": datetime.now().isoformat(),
        }
        
        logger.info(f"\n[OPTIMIZED] Processing query: {question}")
        
        # -------------------------------------------------
        # Step 1: Vector Retrieval (Semantic Similarity)
        # -------------------------------------------------
        # A question that is exactly a form block's title needs no search at all:
        # answer with that block as written.
        exact_block, pinned = self._title_lookup(question, [])
        if exact_block is not None:
            logger.info(f"  [Title] exact match: {exact_block.metadata.get('block_title', '')[:60]}")
            metrics["title_match"] = "exact"
            for stage in ("vector", "bm25", "merge", "rerank"):
                report(stage, "skipped", "not needed: exact title match", use_model=False)
            return self._exact_result(question, [exact_block], pinned, metrics, start_time, report)

        # The same goes for a question that asks for one named form as a whole.
        form = self._whole_form(question)
        if form is not None:
            logger.info(f"  [Title] whole form: {form.metadata.get('block_title', '')[:60]}")
            metrics["title_match"] = "whole_form"
            for stage in ("vector", "bm25", "merge", "rerank"):
                report(stage, "skipped", "not needed: the question names one form", use_model=False)
            return self._exact_result(question, [form], [NodeWithScore(node=form, score=1.0)], metrics,
                                      start_time, report, reason="named form")

        # And for one that asks for every form of a kind ("list all solution references").
        forms = self._all_forms(question)
        if forms:
            logger.info(f"  [Title] all forms: {len(forms)}")
            metrics["title_match"] = "all_forms"
            for stage in ("vector", "bm25", "merge", "rerank"):
                report(stage, "skipped", "not needed: the question asks for all forms", use_model=False)
            return self._exact_result(question, forms, [NodeWithScore(node=n, score=1.0) for n in forms],
                                      metrics, start_time, report, reason=f"{len(forms)} matching forms")

        vector_start = time.time()
        report("vector", "running")
        
        # Create retriever from index
        vector_retriever = self.index.as_retriever(
            similarity_top_k=self.similarity_top_k
        )
        vector_results = vector_retriever.retrieve(question)
        
        vector_time = time.time() - vector_start
        logger.info(f"  [Vector] Retrieved {len(vector_results)} chunks in {vector_time*1000:.1f}ms")
        
        metrics["vector_retrieval_ms"] = round(vector_time * 1000, 2)
        metrics["vector_results_count"] = len(vector_results)
        report("vector", "done", f"{len(vector_results)} chunks", vector_time * 1000)
        
        # -------------------------------------------------
        # Step 2: BM25 Retrieval (Keyword Matching)
        # -------------------------------------------------
        bm25_results = []
        if self.enable_hybrid:
            bm25_start = time.time()
            report("bm25", "running")
            bm25_results = self._bm25_search(question, self.bm25_top_k)
            bm25_time = time.time() - bm25_start
            
            logger.info(f"  [BM25] Retrieved {len(bm25_results)} chunks in {bm25_time*1000:.1f}ms")
            metrics["bm25_retrieval_ms"] = round(bm25_time * 1000, 2)
            metrics["bm25_results_count"] = len(bm25_results)
            report("bm25", "done", f"{len(bm25_results)} chunks", bm25_time * 1000)
        else:
            report("bm25", "skipped", "keyword search is off")
        
        # -------------------------------------------------
        # Step 3: Merge Results (Hybrid Fusion)
        # -------------------------------------------------
        # Combine vector and BM25 results, removing duplicates
        # We use the node ID to detect duplicates
        
        merged_results = []
        seen_ids = set()
        
        # Add vector results first (they have calibrated similarity scores)
        for node_with_score in vector_results:
            node_id = node_with_score.node.node_id
            if node_id not in seen_ids:
                seen_ids.add(node_id)
                merged_results.append(node_with_score)
        
        # Add BM25 results that weren't in vector results
        bm25_unique_count = 0
        for node_with_score in bm25_results:
            node_id = node_with_score.node.node_id
            if node_id not in seen_ids:
                seen_ids.add(node_id)
                merged_results.append(node_with_score)
                bm25_unique_count += 1
        
        if self.enable_hybrid:
            logger.info(f"  [Merge] Combined: {len(merged_results)} unique chunks ({bm25_unique_count} from BM25 only)")
            metrics["hybrid_unique_from_bm25"] = bm25_unique_count
        
        metrics["merged_results_count"] = len(merged_results)
        report("merge", "done", f"{len(merged_results)} unique chunks"
               + (f" ({bm25_unique_count} from keyword search only)" if self.enable_hybrid else ""))
        
        # -------------------------------------------------
        # Step 4: Reranking (Relevance Optimization)
        # -------------------------------------------------
        final_results = merged_results
        
        if self.enable_reranking and self.reranker and len(merged_results) > 0:
            rerank_start = time.time()
            report("rerank", "running", f"{len(merged_results)} chunks")
            
            # Reranker expects list of NodeWithScore
            final_results = self.reranker.postprocess_nodes(
                merged_results,
                query_str=question
            )
            
            rerank_time = time.time() - rerank_start
            logger.info("  [Rerank] scores: " + ", ".join(f"{(n.score if n.score is not None else float('nan')):.2f}" for n in final_results))
            logger.info(f"  [Rerank] Reranked to top {len(final_results)} in {rerank_time*1000:.1f}ms")
            
            # Drop chunks the reranker scores far below the best one (keep at least 3),
            # so a narrow question isn't answered from a pile of look-alike rows,
            # while a broad question (many similar scores) keeps most of its context.
            scored = [n for n in final_results if n.score is not None]
            if scored and final_results[0].score and final_results[0].score > 0:
                cutoff = 0.4 * final_results[0].score
                kept = [n for n in final_results if n.score is not None and n.score >= cutoff]
                if len(kept) < 3:
                    kept = final_results[:3]
                if len(kept) < len(final_results):
                    logger.info(f"  [Rerank] kept {len(kept)}/{len(final_results)} chunks scoring >= {cutoff:.2f}")
                final_results = kept

            metrics["rerank_time_ms"] = round(rerank_time * 1000, 2)
            metrics["rerank_applied"] = True
            report("rerank", "done", f"kept top {len(final_results)}", rerank_time * 1000)
        else:
            metrics["rerank_applied"] = False
            report("rerank", "skipped", "reranking is off" if not self.enable_reranking else "nothing to rerank")
        
        # For lookups in price tables, hand the LLM only rows that fit the question
        final_results = filter_rows(question, final_results, self.nodes)

        # A question that names a form block (a quote or cost breakdown) by its title
        # gets that block only: look-alike blocks (other solutions) would mix in.
        exact_block, pinned = self._title_lookup(question, final_results)
        if pinned:
            final_results = pinned
            metrics["title_match"] = "exact" if exact_block else "partial"
            logger.info(f"  [Title] {'exact' if exact_block else 'partial'} match: "
                        + ", ".join(n.node.metadata.get("block_title", "")[:60] for n in pinned))

        # -------------------------------------------------
        # Step 5: Generate Answer with LLM
        # -------------------------------------------------
        llm_start = time.time()
        if exact_block is not None:
            return self._exact_result(question, [exact_block], final_results, metrics, start_time, report)

        report("generate", "running", f"from {len(final_results)} excerpts")
        
        # Build context from retrieved chunks
        context_parts = []
        for i, node_with_score in enumerate(final_results):
            node = node_with_score.node
            metadata = node.metadata
            
            # Include metadata in context for the LLM
            context_parts.append(
                f"[Source {i+1}]\n"
                f"Title: {metadata.get('title', 'Unknown')}\n"
                f"File: {metadata.get('source_file', 'Unknown')}\n"
                f"Severity: {metadata.get('severity', 'Unknown')}\n"
                f"Version: {metadata.get('version', '1.0')}\n"
                f"Content: {node.get_content()}\n"
            )
        
        context = "\n---\n".join(context_parts)
        
        # Generate answer using LLM
        prompt = f"""You are answering questions using only the knowledge base excerpts below.

Write a thorough, detailed answer:
- For broad questions (for example "list the features"), cover every relevant point found in the excerpts; do not stop at a one-line summary.
- If the question asks for one specific fact (a price, fee, term, speed, name or number), answer with only the entry that matches every detail in the question (same product, location, term and so on). Ignore excerpts about other products, locations or currencies, and do not list their values.
- Give every value and every item that applies: for fees, both the monthly rate and the one-time fee; for lists, all entries.
- If the question names a quote, solution, cost breakdown, form or table (by its title or reference number) and an excerpt contains it, reproduce it in full: every line in the original order, with labels, item letters, codes and values exactly as written, keeping currency symbols, thousands separators and decimals (for example $3,800.00). Do not rename, merge, reorder, recalculate or drop lines, and use only the excerpt with that exact title, not similar ones.
- Quote units and currencies exactly as written in the excerpt (for example SGD or HKD); never substitute "$".
- Organize the answer with short plain-text headings (a line ending in a colon) and "-" bullet points, as fits the question. Do not use Markdown symbols such as ** or #.
- Include specific details such as names, numbers, locations, options and conditions when the excerpts give them.
- Combine information from multiple excerpts, and mention which source(s) each point comes from.
- If the excerpts only partly answer the question, give what they contain and state clearly what is missing. Do not invent facts.
- Prioritize information from higher severity and newer version documents.

Knowledge base excerpts:
{context}

Question: {question}

Detailed answer:"""
        
        response = self.llm.complete(prompt)
        answer = str(response)
        # The frontend renders plain text, so drop Markdown emphasis/heading
        # symbols the model may still emit.
        answer = re.sub(r"\*\*(.+?)\*\*", r"\1", answer)
        answer = re.sub(r"(?m)^\s*#{1,6}\s+", "", answer)
        
        llm_time = time.time() - llm_start
        metrics["llm_generation_ms"] = round(llm_time * 1000, 2)
        report("generate", "done", f"{len(answer.split())} words", llm_time * 1000)
        
        # -------------------------------------------------
        # Step 5b: Check the answer and rate confidence
        # -------------------------------------------------
        check_start = time.time()
        if self.check_model:
            report("check", "running")
        grounded, grounded_p = self._check_grounded(question, context, answer)
        if grounded is not None:
            metrics["answer_check_ms"] = round((time.time() - check_start) * 1000, 2)
            metrics["grounded"] = grounded
        if grounded_p is not None:
            metrics["grounded_probability"] = round(grounded_p, 3)
        relevance = self._relevance(final_results)
        if relevance is not None:
            metrics["relevance_score"] = round(relevance, 3)
        metrics["confidence"] = self._confidence(grounded, relevance)
        if not self.check_model:
            report("check", "skipped", "answer check is off")
        elif grounded is None:
            report("check", "skipped", "check failed", (time.time() - check_start) * 1000)
        else:
            report("check", "done", f"{'grounded' if grounded else 'not grounded'}, confidence {metrics['confidence']}",
                   (time.time() - check_start) * 1000)
        logger.info(f"  [Check] grounded={grounded} relevance={relevance} -> confidence {metrics['confidence']}")
        
        return self._finish(question, answer, final_results, metrics, start_time)

    def _title_lookup(self, question: str, results: List[NodeWithScore]):
        """Find form blocks whose title the question names.

        Returns (exact_node, pinned): exact_node is the block whose whole title is
        the question (shown verbatim, no LLM), pinned the blocks whose title
        contains the question or is contained in it (only these go to the LLM).
        Looks through every indexed block, not just the retrieved ones, so a
        named block is found even if retrieval ranked it low.
        """
        q = _norm_title(question)
        if len(q) < 8:
            return None, []
        exact, partial = [], []
        seen = set()
        for node in self.nodes:
            title = node.metadata.get("block_title")
            if not title or node.node_id in seen:
                continue
            seen.add(node.node_id)
            t = _norm_title(title)
            if not t:
                continue
            key = _title_key(title)
            if q == t:
                exact.append(node)
            elif _inside(q, t) or _inside(t, q) or (len(key) >= 8 and re.search(r"\d", key) and _inside(key, q)):
                partial.append(node)
        matches = exact or partial
        if not matches or len(matches) > 3:      # too many: the question is not about one block
            return None, []
        scores = {r.node.node_id: r.score for r in results}
        pinned = [NodeWithScore(node=n, score=scores.get(n.node_id, 1.0)) for n in matches]
        pinned.sort(key=lambda r: -(r.score or 0))
        return (exact[0] if len(exact) == 1 else None), pinned

    def _whole_form(self, question: str):
        """The one form block the question names and asks for as a whole, or None.

        A form can be named by its title, its leading name ("quote #2.4") or just
        its reference ("#2.4"). None when the question names several forms, or
        asks about something in the form rather than the form itself.
        """
        q = re.sub(r"\bbreak down\b", "breakdown", _norm_title(question))
        found = []
        for node in self.nodes:
            title = node.metadata.get("block_title")
            if not title:
                continue
            key = _title_key(title)
            ref = re.search(r"#\d+(?:\.\d+)*", key)
            names = [_norm_title(title)] + ([key, ref.group()] if ref else [])
            name = next((n for n in names if n and _inside(n, q)), None)
            if name:
                found.append((node, name))
        if len(found) != 1:
            return None
        node, name = found[0]
        hit = _inside(name, q)
        rest = f"{q[:hit.start()]} {q[hit.end():]}"
        # "cost breakdown" asks for the form, "cost" alone for a figure in it
        rest = re.sub(r"\b(costs?|costing|prices?|pricing) (?=(breakdown|table|details?|form)\b)", "", rest)
        words = set(rest.replace(".", " ").split())
        if words - WHOLE_FORM_ASKS - WHOLE_FORM_FILLER:
            return None
        return node if not words or words & WHOLE_FORM_ASKS else None

    def _all_forms(self, question: str) -> list:
        """The form blocks a question asks to see all of, or [] if it isn't such a question.

        The question must name the forms' kind ("solution references", "every
        quote"). Words that aren't part of asking narrow the list: a form is kept
        if all of them are in its title or file name ("all MVE solution
        references"). A word that fits no form ("cheapest", "how many") means the
        question wants something else, so the LLM answers it.
        """
        if "#" in question:                       # names particular forms
            return []
        q = re.sub(r"\bbreak down\b", "breakdown", _norm_title(question))
        words = {"references" if w == "refs" else w for w in (w.strip(".") for w in q.split()) if w}
        found = []
        for node in self.nodes:
            title = node.metadata.get("block_title")
            ref = re.search(r"#(\d+(?:\.\d+)*)", _title_key(title)) if title else None
            if not ref:
                continue
            kind = set(_title_key(title)[:ref.start()].split())
            nouns = kind | {"form", "breakdown", "table"}
            plurals = {w for w in words if w.endswith("s") and w[:-1] in nouns}
            asked = (words - plurals) | {w[:-1] for w in plurals}
            if not kind or not kind <= asked or not (plurals or words & {"every", "each"}):
                continue
            source = node.metadata.get("source_file", "")
            extra = asked - nouns - WHOLE_FORM_ASKS - WHOLE_FORM_FILLER - ALL_FORMS_WORDS
            if extra <= {w.strip(".") for w in _norm_title(f"{title} {os.path.splitext(source)[0]}").split()}:
                found.append(((source, [int(n) for n in ref.group(1).split(".")]), node))
        return [node for _, node in sorted(found, key=lambda f: f[0])]

    @staticmethod
    def _verbatim_answer(nodes) -> str:
        """Form blocks as written in their sheets, without the index's title lines."""
        parts, last_source = [], None
        for node in nodes:
            text = node.get_content()
            title = node.metadata.get("block_title", "")
            body = text[text.index(title):] if title and title in text else text
            source = node.metadata.get("source_file", "the source")
            if source != last_source:
                parts.append(f"From {source}, as written:")
                last_source = source
            parts.append(body.strip())
        return "\n\n".join(parts)

    def _exact_result(self, question: str, blocks, results: List[NodeWithScore],
                      metrics: Dict[str, Any], start_time: float, report,
                      reason: str = "exact title match") -> Dict[str, Any]:
        """Answer with form blocks exactly as written: no LLM, nothing to check."""
        metrics["llm_generation_ms"] = 0
        report("generate", "skipped", f"{reason}: shown as written in the source", use_model=False)
        report("check", "skipped", "answer is the source text itself", use_model=False)
        metrics["grounded"] = True
        relevance = self._relevance(results)
        if relevance is None or not self.enable_reranking:
            relevance = 1.0                        # the question is the block's own title
        metrics["relevance_score"] = round(relevance, 3)
        metrics["confidence"] = self._confidence(True, relevance)
        return self._finish(question, self._verbatim_answer(blocks), results, metrics, start_time)

    def _finish(self, question: str, answer: str, final_results: List[NodeWithScore],
                metrics: Dict[str, Any], start_time: float) -> Dict[str, Any]:
        """Build the sources list and final metrics, and return the query result."""
        # -------------------------------------------------
        # Step 6: Format Sources with Rich Metadata
        # -------------------------------------------------
        sources = []
        seen_titles = set()
        
        for i, node_with_score in enumerate(final_results):
            node = node_with_score.node
            metadata = node.metadata
            title = metadata.get("title", "Unknown")
            
            # Deduplicate by title for cleaner display
            if title in seen_titles:
                continue
            seen_titles.add(title)
            
            # Get snippet
            snippet = node.get_content()[:400]
            if len(node.get_content()) > 400:
                snippet += "..."
            
            source = {
                "title": title,
                "system": metadata.get("system", "Unknown"),
                "category": metadata.get("category", "General"),
                "snippet": snippet,
                # -------------------------------------------------
                # Clip 3: Rich metadata in source attribution
                # -------------------------------------------------
                "severity": metadata.get("severity", "Medium"),
                "owner": metadata.get("owner", "Unassigned"),
                "version": metadata.get("version", "1.0"),
                "last_updated": metadata.get("last_updated", ""),
                "error_code": metadata.get("error_code", ""),
                "rerank_position": i + 1 if self.enable_reranking else None,
            }
            sources.append(source)
        
        # -------------------------------------------------
        # Step 7: Finalize Metrics
        # -------------------------------------------------
        total_time = time.time() - start_time
        metrics["total_time_ms"] = round(total_time * 1000, 2)
        metrics["chunks_retrieved"] = len(final_results)
        metrics["unique_documents"] = len(sources)
        metrics["hybrid_enabled"] = self.enable_hybrid
        
        # Track top source metadata for monitoring
        if sources:
            metrics["top_source_severity"] = sources[0].get("severity")
            metrics["top_source_version"] = sources[0].get("version")
        
        # Store for debugging
        self.last_query_metrics = metrics
        
        logger.info(f"  [DONE] Total time: {total_time*1000:.1f}ms")
        logger.info(f"  [DONE] Sources: {len(sources)} unique documents")
        
        return {
            "answer": answer,
            "sources": sources,
            # -------------------------------------------------
            # Clip 3: Return metrics for frontend display
            # -------------------------------------------------
            "metrics": metrics,
            # Legacy fields for compatibility
            "chunks_retrieved": len(final_results),
            "unique_documents": len(sources),
        }
    
    def _check_grounded(self, question: str, context: str, answer: str):
        """
        Ask a second model whether the answer is supported by the excerpts.
        Returns (grounded, probability); grounded is None when the check is
        disabled or fails, probability is None when the model gives none.
        """
        if not self.check_model:
            return None, None
        try:
            if "guardian" in self.check_model:
                return self._check_guardian(context, answer), None
            p = self._check_decision(question, context, answer)
        except Exception as e:
            logger.warning(f"  Answer check skipped: {type(e).__name__}: {e}")
            return None, None
        return p >= self.check_threshold, p

    def _check_decision(self, question: str, context: str, answer: str) -> float:
        """Probability that the answer is grounded, from Ollama's decision API."""
        import urllib.request
        body = {
            "model": self.check_model,
            "state": {"excerpts": context, "question": question, "answer": answer},
            "questions": {"q": GROUNDED_DECISION},
            "keep_alive": "60m",
        }
        request = urllib.request.Request(
            self.ollama_base_url.rstrip("/") + "/v1/systemone",
            json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=600) as response:
            return float(json.load(response)["answers"]["q"]["noul"])

    def _check_guardian(self, context: str, answer: str) -> Optional[bool]:
        import ollama
        client = ollama.Client(host=self.ollama_base_url, timeout=600)
        resp = client.chat(
            model=self.check_model,
            # Granite Guardian's protocol: the system message names the risk,
            # and "Yes" means the answer is NOT grounded in the context.
            messages=[
                {"role": "system", "content": "groundedness"},
                {"role": "context", "content": context},
                {"role": "assistant", "content": answer},
            ],
            options={"num_ctx": 8192, "num_predict": 5, "temperature": 0},
            keep_alive="60m",
        )
        verdict = resp["message"]["content"].strip().lower()
        if verdict.startswith("yes"):
            return False
        return True if verdict.startswith("no") else None

    def _relevance(self, results: List[NodeWithScore]) -> Optional[float]:
        """The reranker's score for the best chunk, on a 0-1 scale."""
        if not (self.enable_reranking and results) or results[0].score is None:
            return None
        score = float(results[0].score)
        if "ms-marco" in self.rerank_model:      # these return raw logits
            score = 1 / (1 + math.exp(-score))
        return score

    @staticmethod
    def _confidence(grounded: Optional[bool], relevance: Optional[float]) -> str:
        if grounded is False:
            return "low"
        if grounded is None or relevance is None:
            return "unchecked"
        return "high" if relevance >= 0.5 else "medium"

    async def get_stats(self) -> Dict[str, Any]:
        """
        Get engine statistics and configuration.
        
        Useful for debugging and operational visibility.
        """
        return {
            "total_documents": len(self.documents),
            "total_nodes": len(self.nodes),
            "collection_name": self.collection_name,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "embedding_model": self.embedding_model,
            "similarity_top_k": self.similarity_top_k,
            # Clip 3 config
            "hybrid_enabled": self.enable_hybrid,
            "reranking_enabled": self.enable_reranking,
            "bm25_top_k": self.bm25_top_k,
            "rerank_top_n": self.rerank_top_n,
            "rerank_model": self.rerank_model,
            "check_model": self.check_model,
            "check_threshold": self.check_threshold,
            "images": dict(self.image_stats, vision_model=self.vision_model),
            "last_query_metrics": self.last_query_metrics,
        }

