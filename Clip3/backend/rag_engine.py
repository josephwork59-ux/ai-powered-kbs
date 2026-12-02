"""
RAG Engine using LlamaIndex and Qdrant

This module implements a complete RAG (Retrieval-Augmented Generation) pipeline
for our IT Knowledge Base. It handles:
  1. Loading documents from CSV
  2. Chunking documents into smaller pieces
  3. Creating embeddings and storing in Qdrant
  4. Querying and retrieving relevant information
"""

import os
import logging
from typing import List, Dict, Any
import pandas as pd

# LlamaIndex core components for RAG
from llama_index.core import (
    Document,
    VectorStoreIndex,
    Settings,
    StorageContext
)
from llama_index.core.node_parser import SentenceSplitter

# LlamaIndex integration packages (separate installs)
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.qdrant import QdrantVectorStore

# Qdrant client
from qdrant_client import QdrantClient, AsyncQdrantClient

logger = logging.getLogger(__name__)


"""-------------------------------------------------
RAGEngine Class - The Heart of Our RAG Pipeline
-------------------------------------------------"""

class RAGEngine:
    """
    This class orchestrates the entire RAG workflow:
    
    Step 1: Load IT KB data from CSV
    Step 2: Create LlamaIndex Documents with metadata
    Step 3: Chunk documents into smaller pieces
    Step 4: Generate embeddings and store in Qdrant
    Step 5: Query and retrieve relevant information
    """
    
    def __init__(
        self,
        data_path: str,
        qdrant_url: str,
        collection_name: str,
        ollama_base_url: str = "http://localhost:11434",
        llm_model: str = "granite4:tiny-h",
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        embedding_model: str = "granite-embedding:278m",
        similarity_top_k: int = 5
    ):
        """Initialize the RAG engine with configuration parameters"""
        self.data_path = data_path
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_model = embedding_model
        self.similarity_top_k = similarity_top_k
        self.ollama_base_url = ollama_base_url
        self.llm_model = llm_model
        
        # -------------------------------------------------
        # Configure LlamaIndex Settings for This Engine
        # -------------------------------------------------
        # Note: We'll use instance-specific settings instead of global Settings
        # to support multiple engines with different configurations
        
        # 1. LLM for generating final answers
        self.llm = Ollama(
            model=llm_model,
            base_url=ollama_base_url,
            request_timeout=300.0,
            temperature=0.1  # Low temperature for more factual responses
        )
        
        # 2. Embedding model for semantic search
        self.embed_model = OllamaEmbedding(
            model_name=embedding_model,
            base_url=ollama_base_url
        )
        
        # 3. Node parser for chunking documents
        self.node_parser = SentenceSplitter(
            chunk_size=chunk_size,      # Max characters per chunk
            chunk_overlap=chunk_overlap  # Overlap to preserve context
        )
        
        # These will be initialized when we call initialize()
        self.client = None
        self.vector_store = None
        self.index = None
        self.query_engine = None
        self.documents = []
        
    """-------------------------------------------------
    Step 1: Initialize the RAG Pipeline
    -------------------------------------------------"""
    
    async def initialize(self):
        """
        This is where we set up the entire RAG pipeline.
        Think of this as preparing our knowledge base for questions.
        """
        logger.info("Initializing RAG engine...")
        
        # Step 1a: Load documents from our IT KB CSV file
        self.documents = self._load_it_kb_data()
        logger.info(f"Loaded {len(self.documents)} knowledge base items")
        
        # Step 1b: Connect to Qdrant vector database
        self.client = QdrantClient(url=self.qdrant_url)
        logger.info(f"Connected to Qdrant at {self.qdrant_url}")
        
        # Step 1c: Create a vector store (where embeddings will live)
        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=self.collection_name
        )
        
        # Step 1d: Build the index (chunk, embed, and store everything)
        await self._build_index()
        logger.info("RAG engine initialization complete!")
        
    """-------------------------------------------------
    Step 2: Load and Prepare Documents
    -------------------------------------------------"""
    
    def _load_it_kb_data(self) -> List[Document]:
        """
        Load our IT knowledge base from CSV and convert each row into
        a LlamaIndex Document with rich text and metadata.
        
        Why this matters: Good document structure = better retrieval!
        """
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(
                f"IT KB data file not found at {self.data_path}. "
                "Please download the dataset and place it in the /data folder."
            )
        
        # Step 2a: Read the CSV file
        df = pd.read_csv(self.data_path)
        logger.info(f"Loaded CSV with {len(df)} rows and columns: {df.columns.tolist()}")
        
        documents = []
        
        # Step 2b: Convert each row into a LlamaIndex Document
        for idx, row in df.iterrows():
            # Combine relevant fields into rich, searchable text
            text_parts = []
            
            # Add title and problem description
            if 'title' in row and pd.notna(row['title']):
                text_parts.append(f"Title: {row['title']}")
            if 'problem' in row and pd.notna(row['problem']):
                text_parts.append(f"Problem: {row['problem']}")
            if 'description' in row and pd.notna(row['description']):
                text_parts.append(f"Description: {row['description']}")
            
            # Add resolution steps (the most important part!)
            if 'resolution' in row and pd.notna(row['resolution']):
                text_parts.append(f"Resolution: {row['resolution']}")
            if 'steps' in row and pd.notna(row['steps']):
                text_parts.append(f"Steps: {row['steps']}")
            
            # Add any additional notes
            if 'notes' in row and pd.notna(row['notes']):
                text_parts.append(f"Notes: {row['notes']}")
            
            # Combine everything with clear separation
            text = "\n\n".join(text_parts)
            
            # Step 2c: Extract metadata for filtering and source attribution
            metadata = {
                "doc_id": str(idx),
                "system": str(row.get('system', 'Unknown')),
                "category": str(row.get('category', 'General')),
                "title": str(row.get('title', f'Item {idx}'))
            }
            
            # Add optional fields if they exist
            for field in ['priority', 'tags', 'service', 'subcategory']:
                if field in row and pd.notna(row[field]):
                    metadata[field] = str(row[field])
            
            # Step 2d: Create a LlamaIndex Document
            doc = Document(
                text=text,           # The searchable content
                metadata=metadata,   # Info for filtering and display
                id_=f"doc_{idx}"    # Unique identifier
            )
            documents.append(doc)
        
        return documents
    
    """-------------------------------------------------
    Step 3: Build the Vector Index
    -------------------------------------------------"""
    
    async def _build_index(self):
        """
        This is where the magic happens! We:
        1. Chunk documents into smaller pieces
        2. Generate embeddings for each chunk
        3. Store embeddings in Qdrant for fast similarity search
        """
        logger.info(f"Building vector index for collection '{self.collection_name}'...")
        logger.info(f"  - Chunk size: {self.chunk_size}, Overlap: {self.chunk_overlap}")
        logger.info(f"  - Embedding model: {self.embedding_model}")
        logger.info(f"  - Top-K retrieval: {self.similarity_top_k}")
        
        # Step 3a: Connect our Qdrant vector store to LlamaIndex
        storage_context = StorageContext.from_defaults(
            vector_store=self.vector_store
        )
        
        # Step 3b: Build the index with instance-specific settings
        # This single call does a lot:
        #   - Chunks each document using our SentenceSplitter
        #   - Creates embeddings using the Ollama embedding model
        #   - Stores everything in Qdrant
        self.index = VectorStoreIndex.from_documents(
            self.documents,
            storage_context=storage_context,
            embed_model=self.embed_model,
            transformations=[self.node_parser],
            show_progress=True  # Show progress bar during indexing
        )
        
        # Step 3c: Create a query engine for answering questions
        self.query_engine = self.index.as_query_engine(
            llm=self.llm,
            embed_model=self.embed_model,
            similarity_top_k=self.similarity_top_k,
            response_mode="compact"   # Synthesize a concise answer
        )
        
        logger.info(f"Vector index built successfully for '{self.collection_name}'!")
    
    """-------------------------------------------------
    Step 4: Query the Knowledge Base (RAG in Action!)
    -------------------------------------------------"""
    
    async def query(self, question: str) -> Dict[str, Any]:
        """
        This is where RAG happens! When a user asks a question:
        
        1. We embed the question using the same embedding model
        2. Qdrant finds the most similar chunks (vector similarity search)
        3. LlamaIndex passes those chunks to GPT as context
        4. GPT generates an answer grounded in our knowledge base
        
        Args:
            question: The user's question
            
        Returns:
            Dictionary with 'answer' (from GPT) and 'sources' (from Qdrant)
        """
        if not self.query_engine:
            raise RuntimeError("Query engine not initialized")
        
        # Step 4a: Execute the RAG query
        # Behind the scenes: question → embedding → similarity search → LLM
        response = self.query_engine.query(question)
        
        # Step 4b: Extract the generated answer
        answer = str(response)
        
        # Step 4c: Extract and format the source documents
        # This is crucial for transparency and trust!
        # DE-DUPLICATE by title to show unique documents only
        sources = []
        seen_titles = set()
        chunks_retrieved = 0
        
        if hasattr(response, 'source_nodes'):
            chunks_retrieved = len(response.source_nodes)
            
            for node in response.source_nodes:
                metadata = node.node.metadata
                title = metadata.get("title", "Unknown")
                
                # Skip if we've already seen this document
                if title in seen_titles:
                    continue
                seen_titles.add(title)
                
                # Get a snippet of the source text
                snippet = node.node.get_content()[:200]
                if len(node.node.get_content()) > 200:
                    snippet += "..."
                
                source = {
                    "title": title,
                    "system": metadata.get("system", "Unknown"),
                    "category": metadata.get("category", "General"),
                    "snippet": snippet
                }
                sources.append(source)
        
        # Return with metadata showing retrieval stats
        # chunks_retrieved = total chunks pulled from vector DB
        # unique_documents = de-duplicated document count
        return {
            "answer": answer,
            "sources": sources,
            "chunks_retrieved": chunks_retrieved,
            "unique_documents": len(sources)
        }
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the knowledge base"""
        return {
            "total_documents": len(self.documents),
            "collection_name": self.collection_name,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "embedding_model": self.embedding_model,
            "similarity_top_k": self.similarity_top_k
        }

