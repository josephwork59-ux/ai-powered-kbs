/**
 * Clip 2: RAG Engine Comparison Page
 * 
 * This page allows users to compare the performance of two RAG configurations:
 * 
 * Baseline (Clip 1 Configuration):
 *   - Chunk size: 512
 *   - Chunk overlap: 50
 *   - Embedding: text-embedding-3-small
 *   - Top-K: 5
 * 
 * Optimized (Clip 2 Configuration):
 *   - Chunk size: 768 (larger context windows)
 *   - Chunk overlap: 80 (better context preservation)
 *   - Embedding: text-embedding-3-large (higher quality embeddings)
 *   - Top-K: 8 (more diverse retrieval)
 */

'use client';

import { useState } from 'react';
import Link from 'next/link';
import Panel from '../../components/Panel';

interface Source {
  title: string;
  system: string;
  category: string;
  snippet: string;
}

interface EngineResult {
  answer: string;
  sources: Source[];
  chunks_retrieved?: number;
  unique_documents?: number;
}

interface ComparisonResult {
  baseline: EngineResult;
  optimized: EngineResult;
}

export default function ComparePage() {
  const [question, setQuestion] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<ComparisonResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    
    if (!question.trim()) {
      setError('Please enter a question');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await fetch('http://localhost:8000/api/compare', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ question: question.trim() }),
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

  return (
    <main className="min-h-screen p-8 bg-gray-50">
      <div className="max-w-7xl mx-auto">
        {/* Header */}
        <div className="mb-8">
          <div className="flex items-center gap-4 mb-4">
            <Link 
              href="/"
              className="text-blue-600 hover:text-blue-800 font-medium flex items-center gap-2"
            >
              <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10 19l-7-7m0 0l7-7m-7 7h18" />
              </svg>
              Back to Home
            </Link>
          </div>
          
          <h1 className="text-4xl font-bold text-gray-900 mb-2">
            RAG Engine Comparison
          </h1>
          <p className="text-gray-600 text-lg">
            Compare baseline and optimized RAG configurations side-by-side
          </p>
        </div>

        {/* Query Form */}
        <div className="bg-white rounded-lg shadow-md p-6 mb-8">
          <form onSubmit={handleSubmit}>
            <div className="mb-4">
              <label htmlFor="question" className="block text-sm font-medium text-gray-700 mb-2">
                Enter Your Question
              </label>
              <textarea
                id="question"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="e.g., How do I fix VPN connection timeouts?"
                className="w-full px-4 py-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent resize-none"
                rows={3}
                disabled={loading}
              />
              <p className="mt-2 text-sm text-gray-500">
                This question will be processed by both engines simultaneously for comparison
              </p>
            </div>
            
            {error && (
              <div className="mb-4 p-4 bg-red-50 border border-red-200 rounded-lg text-red-700">
                <div className="flex items-start gap-2">
                  <svg className="w-5 h-5 mt-0.5" fill="currentColor" viewBox="0 0 20 20">
                    <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z" clipRule="evenodd" />
                  </svg>
                  <span>{error}</span>
                </div>
              </div>
            )}
            
            <button
              type="submit"
              disabled={loading}
              className="w-full bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-700 hover:to-indigo-700 disabled:from-gray-400 disabled:to-gray-400 text-white font-medium py-3 px-6 rounded-lg transition-all duration-200 shadow-md"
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

        {/* Configuration Info Banner */}
        <div className="grid grid-cols-2 gap-6 mb-8">
          <div className="bg-blue-50 border border-blue-200 rounded-lg p-4">
            <h3 className="font-semibold text-blue-900 mb-2 flex items-center gap-2">
              <span className="w-2 h-2 bg-blue-600 rounded-full"></span>
              Baseline Configuration
            </h3>
            <ul className="text-sm text-blue-800 space-y-1">
              <li>• Chunk size: 512</li>
              <li>• Overlap: 50</li>
              <li>• Embedding: text-embedding-3-small</li>
              <li>• Top-K: 5</li>
            </ul>
          </div>
          
          <div className="bg-indigo-50 border border-indigo-200 rounded-lg p-4">
            <h3 className="font-semibold text-indigo-900 mb-2 flex items-center gap-2">
              <span className="w-2 h-2 bg-indigo-600 rounded-full"></span>
              Optimized Configuration
            </h3>
            <ul className="text-sm text-indigo-800 space-y-1">
              <li>• Chunk size: 768 (↑ 50% larger context)</li>
              <li>• Overlap: 80 (↑ 60% more overlap)</li>
              <li>• Embedding: text-embedding-3-large (↑ higher quality)</li>
              <li>• Top-K: 8 (↑ 60% more sources)</li>
            </ul>
          </div>
        </div>

        {/* Comparison Results */}
        {result && (
          <div>
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-2xl font-bold text-gray-900">Comparison Results</h2>
              <span className="text-sm text-gray-500">
                Question: <span className="font-medium text-gray-700">{question}</span>
              </span>
            </div>
            
            <div className="grid grid-cols-2 gap-6">
              {/* Baseline Engine Results */}
              <Panel
                title="Baseline Engine"
                subtitle="Clip 1 Configuration"
                answer={result.baseline.answer}
                sources={result.baseline.sources}
                chunksRetrieved={result.baseline.chunks_retrieved}
                uniqueDocuments={result.baseline.unique_documents}
              />
              
              {/* Optimized Engine Results */}
              <Panel
                title="Optimized Engine"
                subtitle="Clip 2 Configuration"
                answer={result.optimized.answer}
                sources={result.optimized.sources}
                chunksRetrieved={result.optimized.chunks_retrieved}
                uniqueDocuments={result.optimized.unique_documents}
              />
            </div>
          </div>
        )}

        {/* Empty State */}
        {!result && !loading && (
          <div className="text-center py-16 bg-white rounded-lg shadow-sm">
            <div className="inline-flex items-center justify-center w-16 h-16 bg-blue-100 rounded-full mb-4">
              <svg className="w-8 h-8 text-blue-600" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
              </svg>
            </div>
            <h3 className="text-xl font-semibold text-gray-900 mb-2">Ready to Compare</h3>
            <p className="text-gray-600 max-w-md mx-auto">
              Enter a question above to see how different RAG configurations perform side-by-side
            </p>
          </div>
        )}
      </div>
    </main>
  );
}

