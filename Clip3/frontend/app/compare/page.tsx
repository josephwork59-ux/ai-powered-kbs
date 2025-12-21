/**
 * Clip 3: RAG Engine Comparison Page
 * ===================================
 * 
 * This page demonstrates the difference between:
 * 
 * BASELINE (Left Panel):
 *   - Simple vector search only
 *   - Basic chunking (512 chars)
 *   - Standard embeddings (text-embedding-3-small)
 *   - No hybrid retrieval
 *   - No reranking
 * 
 * OPTIMIZED (Right Panel):
 *   - Hybrid retrieval (BM25 + Vector)
 *   - Rich metadata awareness (severity, owner, version)
 *   - Better chunking (768 chars)
 *   - Premium embeddings (text-embedding-3-large)
 *   - Cross-encoder reranking
 * 
 * Teaching Goal:
 * --------------
 * Show students how production RAG improvements compound:
 * - Metadata helps filter and prioritize
 * - Hybrid search catches what vectors miss
 * - Reranking puts the best content first
 * - Together, these create noticeably better answers
 */

'use client';

import { useState } from 'react';
import Link from 'next/link';
import Panel from '../../components/Panel';

/**
 * Source document with Clip 3 rich metadata
 */
interface Source {
  title: string;
  system: string;
  category: string;
  snippet: string;
  severity?: string;
  owner?: string;
  version?: string;
  last_updated?: string;
  error_code?: string;
  rerank_position?: number;
}

/**
 * Clip 3: Operational metrics
 */
interface Metrics {
  total_time_ms?: number;
  vector_retrieval_ms?: number;
  bm25_retrieval_ms?: number;
  rerank_time_ms?: number;
  llm_generation_ms?: number;
  chunks_retrieved?: number;
  hybrid_unique_from_bm25?: number;
  rerank_applied?: boolean;
  hybrid_enabled?: boolean;
}

/**
 * Engine result with metrics
 */
interface EngineResult {
  answer: string;
  sources: Source[];
  chunks_retrieved?: number;
  unique_documents?: number;
  metrics?: Metrics;
}

/**
 * Engine configuration (returned from API)
 */
interface EngineConfig {
  chunk_size: number;
  chunk_overlap: number;
  embedding_model: string;
  top_k: number;
  hybrid_enabled: boolean;
  reranking_enabled: boolean;
}

/**
 * Full comparison response
 */
interface ComparisonResult {
  baseline: EngineResult;
  optimized: EngineResult;
  baseline_config?: EngineConfig;
  optimized_config?: EngineConfig;
}

/**
 * Demo queries that highlight Clip 3 features
 * 
 * Each query demonstrates a specific enhancement:
 * 1. Hybrid Retrieval - Error codes need exact matching
 * 2. Reranking - Severity-based queries benefit from reordering
 * 3. Knowledge Freshness - Version comparison
 * 4. Rich Metadata - Owner and context matter
 */
const DEMO_QUERIES = [
  {
    query: "Error code ERR-1302 VPN connection refused",
    highlight: "Hybrid Retrieval",
    description: "BM25 catches exact error code match that vector search might miss",
  },
  {
    query: "How do I escalate a severe VPN outage affecting multiple users?",
    highlight: "Reranking",
    description: "Reranker promotes Critical severity documents to the top",
  },
  {
    query: "VPN troubleshooting guide",
    highlight: "Knowledge Freshness",
    description: "Optimized returns v2.0 (Jan 2025) over outdated v1.0",
  },
  {
    query: "Legacy SSO migration steps",
    highlight: "Hybrid Retrieval",
    description: "BM25 matches 'Legacy SSO' exact phrase for precise results",
  },
];

export default function ComparePage() {
  const [question, setQuestion] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<ComparisonResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeQuery, setActiveQuery] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await executeQuery(question);
  };

  const executeQuery = async (queryText: string) => {
    if (!queryText.trim()) {
      setError('Please enter a question');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);
    setActiveQuery(queryText);

    try {
      const response = await fetch('http://localhost:8000/api/compare', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ question: queryText.trim() }),
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || 'Failed to get comparison results');
      }

      const data = await response.json();
      setResult(data);
      
    } catch (err) {
      setError(err instanceof Error ? err.message : 'An error occurred');
    } finally {
      setLoading(false);
    }
  };

  const handleDemoQuery = (query: string) => {
    setQuestion(query);
    executeQuery(query);
  };

  return (
    <main className="min-h-screen bg-gradient-to-br from-slate-50 via-white to-indigo-50">
      <div className="max-w-7xl mx-auto px-6 py-8">
        {/* -------------------------------------------------
            Header
            ------------------------------------------------- */}
        <div className="mb-8">
          <div className="flex items-center gap-4 mb-4">
            <Link 
              href="/"
              className="text-indigo-600 hover:text-indigo-800 font-medium flex items-center gap-2 transition-colors"
            >
              <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 19l-7-7m0 0l7-7m-7 7h18" />
              </svg>
              Back to Home
            </Link>
          </div>
          
          <div className="flex items-center gap-3 mb-2">
            <span className="inline-flex items-center justify-center w-10 h-10 bg-indigo-600 text-white rounded-xl text-lg font-bold shadow-lg">
              3
            </span>
            <h1 className="text-4xl font-bold text-slate-900">
              RAG Engine Comparison
            </h1>
          </div>
          <p className="text-slate-600 text-lg ml-13">
            Clip 3: Compare baseline vs production-optimized RAG with hybrid retrieval, reranking, and rich metadata
          </p>
        </div>

        {/* -------------------------------------------------
            Demo Queries Section
            Quick buttons to demonstrate specific features
            ------------------------------------------------- */}
        <div className="bg-white rounded-xl shadow-md border border-slate-200 p-6 mb-6">
          <h2 className="text-sm font-semibold text-slate-500 uppercase tracking-wide mb-4">
            🎯 Demo Queries (Click to Run)
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {DEMO_QUERIES.map((demo, index) => (
              <button
                key={index}
                onClick={() => handleDemoQuery(demo.query)}
                disabled={loading}
                className={`text-left p-4 rounded-lg border-2 transition-all ${
                  activeQuery === demo.query
                    ? 'border-indigo-500 bg-indigo-50'
                    : 'border-slate-200 hover:border-indigo-300 hover:bg-slate-50'
                } disabled:opacity-50 disabled:cursor-not-allowed`}
              >
                <div className="flex items-start gap-3">
                  <span className="inline-flex items-center px-2 py-1 rounded-full text-xs font-medium bg-indigo-100 text-indigo-700 whitespace-nowrap">
                    {demo.highlight}
                  </span>
                  <div className="flex-1 min-w-0">
                    <p className="text-sm font-medium text-slate-800 truncate">
                      "{demo.query}"
                    </p>
                    <p className="text-xs text-slate-500 mt-1">
                      {demo.description}
                    </p>
                  </div>
                </div>
              </button>
            ))}
          </div>
        </div>

        {/* -------------------------------------------------
            Custom Query Form
            ------------------------------------------------- */}
        <div className="bg-white rounded-xl shadow-md border border-slate-200 p-6 mb-8">
          <form onSubmit={handleSubmit}>
            <div className="mb-4">
              <label htmlFor="question" className="block text-sm font-medium text-slate-700 mb-2">
                Or Enter Your Own Question
              </label>
              <textarea
                id="question"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="e.g., How do I fix VPN connection timeouts?"
                className="w-full px-4 py-3 border border-slate-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent resize-none transition-shadow"
                rows={2}
                disabled={loading}
              />
            </div>
            
            {error && (
              <div className="mb-4 p-4 bg-red-50 border border-red-200 rounded-lg text-red-700 flex items-start gap-2">
                <svg className="w-5 h-5 mt-0.5 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20">
                  <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z" clipRule="evenodd" />
                </svg>
                <span>{error}</span>
              </div>
            )}
            
            <button
              type="submit"
              disabled={loading}
              className="w-full bg-gradient-to-r from-indigo-600 to-purple-600 hover:from-indigo-700 hover:to-purple-700 disabled:from-slate-400 disabled:to-slate-400 text-white font-semibold py-3 px-6 rounded-lg transition-all duration-200 shadow-md hover:shadow-lg"
            >
              {loading ? (
                <span className="flex items-center justify-center">
                  <svg className="animate-spin -ml-1 mr-3 h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                  </svg>
                  Comparing Engines...
                </span>
              ) : (
                'Compare RAG Engines'
              )}
            </button>
          </form>
        </div>

        {/* -------------------------------------------------
            Configuration Comparison Banners
            Shows what's different between engines
            ------------------------------------------------- */}
        <div className="grid grid-cols-2 gap-6 mb-8">
          {/* Baseline Configuration */}
          <div className="bg-slate-50 border border-slate-200 rounded-xl p-5">
            <h3 className="font-semibold text-slate-700 mb-3 flex items-center gap-2">
              <span className="w-3 h-3 bg-slate-400 rounded-full"></span>
              Baseline Configuration
            </h3>
            <ul className="text-sm text-slate-600 space-y-1.5">
              <li className="flex items-center gap-2">
                <span className="text-slate-400">•</span>
                Chunk size: 512
              </li>
              <li className="flex items-center gap-2">
                <span className="text-slate-400">•</span>
                Overlap: 50
              </li>
              <li className="flex items-center gap-2">
                <span className="text-slate-400">•</span>
                Embedding: text-embedding-3-small
              </li>
              <li className="flex items-center gap-2">
                <span className="text-slate-400">•</span>
                Top-K: 5
              </li>
              <li className="flex items-center gap-2">
                <span className="text-red-400">✗</span>
                <span className="text-slate-500">No hybrid retrieval</span>
              </li>
              <li className="flex items-center gap-2">
                <span className="text-red-400">✗</span>
                <span className="text-slate-500">No reranking</span>
              </li>
            </ul>
          </div>
          
          {/* Optimized Configuration */}
          <div className="bg-gradient-to-br from-indigo-50 to-purple-50 border border-indigo-200 rounded-xl p-5">
            <h3 className="font-semibold text-indigo-900 mb-3 flex items-center gap-2">
              <span className="w-3 h-3 bg-indigo-600 rounded-full"></span>
              Optimized Configuration (Clip 3)
            </h3>
            <ul className="text-sm text-indigo-800 space-y-1.5">
              <li className="flex items-center gap-2">
                <span className="text-indigo-400">•</span>
                Chunk size: 768 
                <span className="text-xs text-indigo-500">(↑ 50%)</span>
              </li>
              <li className="flex items-center gap-2">
                <span className="text-indigo-400">•</span>
                Overlap: 80 
                <span className="text-xs text-indigo-500">(↑ 60%)</span>
              </li>
              <li className="flex items-center gap-2">
                <span className="text-indigo-400">•</span>
                Embedding: text-embedding-3-large
                <span className="text-xs text-indigo-500">(premium)</span>
              </li>
              <li className="flex items-center gap-2">
                <span className="text-indigo-400">•</span>
                Top-K: 8 
                <span className="text-xs text-indigo-500">(↑ 60%)</span>
              </li>
              <li className="flex items-center gap-2">
                <span className="text-green-500">✓</span>
                <span className="font-medium">Hybrid retrieval (BM25 + Vector)</span>
              </li>
              <li className="flex items-center gap-2">
                <span className="text-green-500">✓</span>
                <span className="font-medium">Cross-encoder reranking</span>
              </li>
            </ul>
          </div>
        </div>

        {/* -------------------------------------------------
            Comparison Results
            ------------------------------------------------- */}
        {result && (
          <div>
            <div className="flex items-center justify-between mb-6">
              <h2 className="text-2xl font-bold text-slate-900">Comparison Results</h2>
              <div className="text-sm text-slate-500 bg-slate-100 px-3 py-1 rounded-full">
                Query: <span className="font-medium text-slate-700">{activeQuery}</span>
              </div>
            </div>
            
            <div className="grid grid-cols-2 gap-6">
              {/* Baseline Results (Left) */}
              <Panel
                title="Baseline Engine"
                subtitle="Simple vector search only"
                answer={result.baseline.answer}
                sources={result.baseline.sources}
                chunksRetrieved={result.baseline.chunks_retrieved}
                uniqueDocuments={result.baseline.unique_documents}
                isOptimized={false}
              />
              
              {/* Optimized Results (Right) */}
              <Panel
                title="Optimized Engine"
                subtitle="Clip 3: Hybrid + Reranking + Rich Metadata"
                answer={result.optimized.answer}
                sources={result.optimized.sources}
                chunksRetrieved={result.optimized.chunks_retrieved}
                uniqueDocuments={result.optimized.unique_documents}
                metrics={result.optimized.metrics}
                showEnhancements={true}
                isOptimized={true}
              />
            </div>
            
            {/* -------------------------------------------------
                Clip 3: Comparison Insights
                Highlight what's different between results
                ------------------------------------------------- */}
            {result.optimized.metrics && (
              <div className="mt-6 bg-gradient-to-r from-indigo-50 to-purple-50 border border-indigo-200 rounded-xl p-6">
                <h3 className="font-semibold text-indigo-900 mb-4 flex items-center gap-2">
                  <svg className="w-5 h-5" fill="currentColor" viewBox="0 0 20 20">
                    <path d="M9 4.804A7.968 7.968 0 005.5 4c-1.255 0-2.443.29-3.5.804v10A7.969 7.969 0 015.5 14c1.669 0 3.218.51 4.5 1.385A7.962 7.962 0 0114.5 14c1.255 0 2.443.29 3.5.804v-10A7.968 7.968 0 0014.5 4c-1.255 0-2.443.29-3.5.804V12a1 1 0 11-2 0V4.804z" />
                  </svg>
                  What the Optimized Engine Did Differently
                </h3>
                <div className="grid grid-cols-3 gap-4 text-sm">
                  {/* Hybrid Contribution */}
                  <div className="bg-white rounded-lg p-4 border border-indigo-100">
                    <div className="text-indigo-600 font-semibold mb-1">Hybrid Search</div>
                    {result.optimized.metrics.hybrid_unique_from_bm25 ? (
                      <p className="text-slate-600">
                        Found <span className="font-bold text-indigo-700">{result.optimized.metrics.hybrid_unique_from_bm25}</span> additional documents via BM25 that vector search missed
                      </p>
                    ) : (
                      <p className="text-slate-500">
                        Vector search found all relevant documents (BM25 confirmed coverage)
                      </p>
                    )}
                  </div>
                  
                  {/* Reranking */}
                  <div className="bg-white rounded-lg p-4 border border-indigo-100">
                    <div className="text-indigo-600 font-semibold mb-1">Reranking</div>
                    {result.optimized.metrics.rerank_applied ? (
                      <p className="text-slate-600">
                        Reordered results by relevance using cross-encoder model
                      </p>
                    ) : (
                      <p className="text-slate-500">
                        Reranking not applied
                      </p>
                    )}
                  </div>
                  
                  {/* Timing */}
                  <div className="bg-white rounded-lg p-4 border border-indigo-100">
                    <div className="text-indigo-600 font-semibold mb-1">Performance</div>
                    <p className="text-slate-600">
                      Total time: <span className="font-mono font-bold">{result.optimized.metrics.total_time_ms?.toFixed(0)}ms</span>
                      {result.optimized.metrics.rerank_time_ms && (
                        <span className="text-slate-400 text-xs block">
                          (includes {result.optimized.metrics.rerank_time_ms.toFixed(0)}ms for reranking)
                        </span>
                      )}
                    </p>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* -------------------------------------------------
            Empty State
            ------------------------------------------------- */}
        {!result && !loading && (
          <div className="text-center py-16 bg-white rounded-xl shadow-sm border border-slate-200">
            <div className="inline-flex items-center justify-center w-16 h-16 bg-indigo-100 rounded-full mb-4">
              <svg className="w-8 h-8 text-indigo-600" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
              </svg>
            </div>
            <h3 className="text-xl font-semibold text-slate-900 mb-2">Ready to Compare</h3>
            <p className="text-slate-600 max-w-md mx-auto mb-4">
              Click a demo query above or enter your own question to see how Clip 3 optimizations improve RAG results
            </p>
            <div className="flex justify-center gap-2">
              <span className="inline-flex items-center px-3 py-1 rounded-full text-xs font-medium bg-indigo-100 text-indigo-700">
                Hybrid Retrieval
              </span>
              <span className="inline-flex items-center px-3 py-1 rounded-full text-xs font-medium bg-purple-100 text-purple-700">
                Reranking
              </span>
              <span className="inline-flex items-center px-3 py-1 rounded-full text-xs font-medium bg-emerald-100 text-emerald-700">
                Rich Metadata
              </span>
            </div>
          </div>
        )}
      </div>
    </main>
  );
}
