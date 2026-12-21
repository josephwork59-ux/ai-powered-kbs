/**
 * IT Knowledge Base - Query Page
 * ==============================
 *
 * Ask a question; the backend (POST /api/query/stream) retrieves relevant
 * knowledge base entries from Qdrant and generates a grounded answer
 * with a local Ollama model, reporting each search step as it runs.
 */

'use client';

import { useState } from 'react';
import Panel from '../components/Panel';
import ImportFiles from '../components/ImportFiles';
import SearchStatus, {
  StageEvent,
  StageState,
  applyStageEvent,
  initialStages,
} from '../components/SearchStatus';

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

interface QueryResult {
  answer: string;
  sources: Source[];
  chunks_retrieved?: number;
  unique_documents?: number;
  metrics?: Record<string, number | boolean | string | undefined>;
}

const API = 'http://localhost:8000';

type StreamEvent =
  | StageEvent
  | { type: 'result'; result: QueryResult }
  | { type: 'error'; detail: string };

const EXAMPLE_QUERIES = [
  'Error code ERR-1302 VPN connection refused',
  'How do I escalate a severe VPN outage affecting multiple users?',
  'VPN troubleshooting guide',
  'Legacy SSO migration steps',
];

export default function HomePage() {
  const [question, setQuestion] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<QueryResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeQuery, setActiveQuery] = useState<string | null>(null);
  const [stages, setStages] = useState<Record<string, StageState>>(initialStages);
  const [startedAt, setStartedAt] = useState<number | null>(null);
  const [finishedAt, setFinishedAt] = useState<number | null>(null);

  const executeQuery = async (queryText: string) => {
    if (!queryText.trim()) {
      setError('Please enter a question');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);
    setActiveQuery(queryText);
    setStages(initialStages());
    setStartedAt(Date.now());
    setFinishedAt(null);

    try {
      const response = await fetch(`${API}/api/query/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: queryText.trim() }),
      });

      if (!response.ok || !response.body) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || 'Failed to get an answer');
      }

      // The body is newline-delimited JSON: stage updates, then the result.
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let finished = false;
      const handle = (line: string) => {
        if (!line.trim()) return;
        const event = JSON.parse(line) as StreamEvent;
        if (event.type === 'stage') {
          setStages((prev) => applyStageEvent(prev, event));
        } else if (event.type === 'result') {
          finished = true;
          setResult(event.result);
        } else if (event.type === 'error') {
          finished = true;
          throw new Error(event.detail || 'Failed to get an answer');
        }
      };
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';
        lines.forEach(handle);
      }
      handle(buffer + decoder.decode());
      if (!finished) throw new Error('The connection closed before the answer arrived');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'An error occurred');
      // Mark whatever was still running as stopped.
      setStages((prev) =>
        Object.fromEntries(
          Object.entries(prev).map(([k, v]) => [
            k,
            v.status === 'running' ? { ...v, status: 'skipped' as const, detail: 'stopped' } : v,
          ]),
        ),
      );
    } finally {
      setFinishedAt(Date.now());
      setLoading(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await executeQuery(question);
  };

  const handleExample = (query: string) => {
    setQuestion(query);
    executeQuery(query);
  };

  return (
    <main className="min-h-screen bg-gradient-to-br from-slate-50 via-white to-indigo-50">
      <div className="max-w-4xl mx-auto px-6 py-8">
        <div className="mb-8">
          <h1 className="text-4xl font-bold text-slate-900 mb-2">IT Knowledge Base</h1>
          <p className="text-slate-600 text-lg">
            Ask a question and get an answer grounded in the knowledge base (hybrid retrieval + reranking, local Ollama + Qdrant)
          </p>
        </div>

        <ImportFiles />

        <div className="bg-white rounded-xl shadow-md border border-slate-200 p-6 mb-6">
          <h2 className="text-sm font-semibold text-slate-500 uppercase tracking-wide mb-4">
            Example Queries (Click to Run)
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {EXAMPLE_QUERIES.map((q) => (
              <button
                key={q}
                onClick={() => handleExample(q)}
                disabled={loading}
                className={`text-left p-3 rounded-lg border-2 text-sm transition-all ${
                  activeQuery === q
                    ? 'border-indigo-500 bg-indigo-50'
                    : 'border-slate-200 hover:border-indigo-300 hover:bg-slate-50'
                } disabled:opacity-50 disabled:cursor-not-allowed`}
              >
                &quot;{q}&quot;
              </button>
            ))}
          </div>
        </div>

        <div className="bg-white rounded-xl shadow-md border border-slate-200 p-6 mb-8">
          <form onSubmit={handleSubmit}>
            <label htmlFor="question" className="block text-sm font-medium text-slate-700 mb-2">
              Or Enter Your Own Question
            </label>
            <textarea
              id="question"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="e.g., How do I fix VPN connection timeouts?"
              className="w-full px-4 py-3 border border-slate-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent resize-none mb-4"
              rows={2}
              disabled={loading}
            />

            {error && (
              <div className="mb-4 p-4 bg-red-50 border border-red-200 rounded-lg text-red-700">
                {error}
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="w-full bg-gradient-to-r from-indigo-600 to-purple-600 hover:from-indigo-700 hover:to-purple-700 disabled:from-slate-400 disabled:to-slate-400 text-white font-semibold py-3 px-6 rounded-lg transition-all shadow-md"
            >
              {loading ? 'Searching...' : 'Ask'}
            </button>
          </form>
        </div>

        <SearchStatus
          stages={stages}
          startedAt={startedAt}
          finishedAt={finishedAt}
          failed={!loading && error !== null && startedAt !== null}
        />

        {result && (
          <Panel
            title="Answer"
            subtitle={activeQuery ?? undefined}
            answer={result.answer}
            sources={result.sources}
            chunksRetrieved={result.chunks_retrieved}
            uniqueDocuments={result.unique_documents}
            metrics={result.metrics}
            showEnhancements={true}
            isOptimized={true}
          />
        )}

        {!result && !loading && (
          <div className="text-center py-12 bg-white rounded-xl shadow-sm border border-slate-200 text-slate-600">
            Click an example query or enter your own question to get started.
          </div>
        )}
      </div>
    </main>
  );
}
