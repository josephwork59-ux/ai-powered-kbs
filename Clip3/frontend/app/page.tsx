'use client';

import { useState } from 'react';
import Link from 'next/link';

interface Source {
  title: string;
  system: string;
  category: string;
  snippet: string;
}

interface QueryResult {
  question: string;
  answer: string;
  sources: Source[];
}

export default function Home() {
  const [question, setQuestion] = useState('');
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState<QueryResult[]>([]);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    
    if (!question.trim()) {
      setError('Please enter a question');
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const response = await fetch('http://localhost:8000/api/query', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ question: question.trim() }),
      });

      if (!response.ok) {
        const errorData = await response.json();
        throw new Error(errorData.detail || 'Failed to get answer');
      }

      const data = await response.json();
      
      setResults([
        {
          question: question.trim(),
          answer: data.answer,
          sources: data.sources,
        },
        ...results,
      ]);
      
      setQuestion('');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'An error occurred');
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="min-h-screen bg-gradient-to-br from-slate-50 via-white to-indigo-50 p-8">
      <div className="max-w-5xl mx-auto">
        {/* Header */}
        <div className="mb-8">
          <h1 className="text-4xl font-bold text-slate-900 mb-2">
            IT Knowledge Base Assistant
          </h1>
          <p className="text-slate-600">
            Ask questions about IT issues and get AI-powered answers from our knowledge base
          </p>
        </div>

        {/* -------------------------------------------------
            Clip 3: Feature Highlight Banner
            ------------------------------------------------- */}
        <div className="bg-gradient-to-r from-indigo-600 to-purple-600 rounded-2xl p-6 mb-8 shadow-xl">
          <div className="flex items-start justify-between">
            <div className="flex-1">
              <div className="flex items-center gap-3 mb-3">
                <span className="inline-flex items-center justify-center w-10 h-10 bg-white/20 text-white rounded-xl text-lg font-bold backdrop-blur-sm">
                  3
                </span>
                <h2 className="text-2xl font-bold text-white">
                  Clip 3: Production RAG Features
                </h2>
              </div>
              <p className="text-indigo-100 mb-4 max-w-2xl">
                Compare baseline vs optimized RAG engines with <strong>hybrid retrieval</strong>, 
                <strong> cross-encoder reranking</strong>, and <strong>rich metadata</strong>. 
                See how production enhancements improve answer quality.
              </p>
              <div className="flex flex-wrap gap-2 mb-4">
                <span className="inline-flex items-center px-3 py-1 rounded-full text-sm font-medium bg-white/20 text-white backdrop-blur-sm">
                  ✨ Hybrid Retrieval (BM25 + Vector)
                </span>
                <span className="inline-flex items-center px-3 py-1 rounded-full text-sm font-medium bg-white/20 text-white backdrop-blur-sm">
                  🎯 Cross-Encoder Reranking
                </span>
                <span className="inline-flex items-center px-3 py-1 rounded-full text-sm font-medium bg-white/20 text-white backdrop-blur-sm">
                  📊 Rich Metadata
                </span>
              </div>
              <Link
                href="/compare"
                className="inline-flex items-center gap-2 bg-white text-indigo-700 font-semibold py-2.5 px-5 rounded-lg transition-all duration-200 hover:bg-indigo-50 shadow-lg hover:shadow-xl"
              >
                <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
                </svg>
                Compare RAG Engines
              </Link>
            </div>
          </div>
        </div>

        {/* Query Form */}
        <div className="bg-white rounded-xl shadow-lg border border-slate-200 p-6 mb-8">
          <form onSubmit={handleSubmit}>
            <div className="mb-4">
              <label htmlFor="question" className="block text-sm font-medium text-slate-700 mb-2">
                Your Question
              </label>
              <textarea
                id="question"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="e.g., How do I fix VPN connection timeouts?"
                className="w-full px-4 py-3 border border-slate-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent resize-none transition-shadow"
                rows={3}
                disabled={loading}
              />
            </div>
            
            {error && (
              <div className="mb-4 p-3 bg-red-50 border border-red-200 rounded-lg text-red-700 text-sm">
                {error}
              </div>
            )}
            
            <button
              type="submit"
              disabled={loading}
              className="w-full bg-indigo-600 hover:bg-indigo-700 disabled:bg-slate-400 text-white font-medium py-3 px-6 rounded-lg transition-colors duration-200"
            >
              {loading ? (
                <span className="flex items-center justify-center">
                  <svg className="animate-spin -ml-1 mr-3 h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                  </svg>
                  Processing...
                </span>
              ) : (
                'Ask Question'
              )}
            </button>
          </form>
        </div>

        {/* Results */}
        {results.length > 0 && (
          <div className="space-y-6">
            <h2 className="text-2xl font-bold text-slate-900">Results</h2>
            
            {results.map((result, index) => (
              <div key={index} className="bg-white rounded-xl shadow-lg border border-slate-200 overflow-hidden">
                {/* Question */}
                <div className="bg-slate-50 px-6 py-4 border-b border-slate-200">
                  <h3 className="text-lg font-semibold text-slate-800">
                    Q: {result.question}
                  </h3>
                </div>

                {/* Answer */}
                <div className="px-6 py-4 border-b border-slate-200">
                  <h4 className="text-sm font-medium text-slate-500 mb-2">Answer</h4>
                  <p className="text-slate-700 whitespace-pre-wrap">{result.answer}</p>
                </div>

                {/* Sources */}
                {result.sources.length > 0 && (
                  <div className="px-6 py-4 bg-slate-50">
                    <h4 className="text-sm font-medium text-slate-500 mb-3">
                      Sources ({result.sources.length})
                    </h4>
                    <div className="space-y-3">
                      {result.sources.map((source, sourceIndex) => (
                        <div
                          key={sourceIndex}
                          className="bg-white border border-slate-200 rounded-lg p-4"
                        >
                          <div className="flex items-start justify-between mb-2">
                            <h5 className="font-medium text-slate-800">
                              {source.title}
                            </h5>
                          </div>
                          <div className="flex gap-2 mb-2">
                            <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium bg-blue-100 text-blue-800">
                              {source.system}
                            </span>
                            <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium bg-green-100 text-green-800">
                              {source.category}
                            </span>
                          </div>
                          <p className="text-sm text-slate-600">{source.snippet}</p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}

        {/* Empty State */}
        {results.length === 0 && !loading && (
          <div className="text-center py-12">
            <svg
              className="mx-auto h-12 w-12 text-slate-400"
              fill="none"
              viewBox="0 0 24 24"
              stroke="currentColor"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M8.228 9c.549-1.165 2.03-2 3.772-2 2.21 0 4 1.343 4 3 0 1.4-1.278 2.575-3.006 2.907-.542.104-.994.54-.994 1.093m0 3h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"
              />
            </svg>
            <h3 className="mt-2 text-sm font-medium text-slate-900">No questions yet</h3>
            <p className="mt-1 text-sm text-slate-500">
              Get started by asking a question above, or try the comparison view
            </p>
          </div>
        )}
      </div>
    </main>
  );
}
