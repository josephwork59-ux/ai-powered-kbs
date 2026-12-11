/**
 * Panel Component for RAG Engine Comparison
 * 
 * Clip 2: Basic comparison display
 * Clip 3: Enhanced with severity badges, metrics, version tracking
 * 
 * This component displays results from a single RAG engine
 * in a clean, informative layout for side-by-side comparison.
 */

/**
 * Source document with rich metadata (Clip 3)
 */
interface Source {
  title: string;
  system: string;
  category: string;
  snippet: string;
  // Clip 3: Rich metadata fields
  severity?: string;
  owner?: string;
  version?: string;
  last_updated?: string;
  error_code?: string;
  rerank_position?: number;
}

/**
 * Clip 3: Operational metrics for visibility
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
  grounded?: boolean;
  relevance_score?: number;
  confidence?: 'high' | 'medium' | 'low' | 'unchecked';
}

interface PanelProps {
  title: string;
  subtitle?: string;
  answer: string;
  sources: Source[];
  chunksRetrieved?: number;
  uniqueDocuments?: number;
  // Clip 3: New props for enhanced display
  metrics?: Metrics;
  showEnhancements?: boolean;  // Show Clip 3 feature badges
  isOptimized?: boolean;       // Visual styling for optimized panel
}

/**
 * Severity badge color mapping
 * 
 * Why this matters:
 * - Visual hierarchy helps users quickly identify critical issues
 * - Color coding is a common UX pattern in IT ticketing systems
 * - Demonstrates how metadata improves user experience
 */
const severityColors: Record<string, string> = {
  Critical: "bg-red-100 text-red-800 border-red-300",
  High: "bg-orange-100 text-orange-800 border-orange-300",
  Medium: "bg-yellow-100 text-yellow-800 border-yellow-300",
  Low: "bg-green-100 text-green-800 border-green-300",
};

/**
 * Get severity badge styling
 */
function getSeverityStyle(severity?: string): string {
  if (!severity) return "bg-gray-100 text-gray-600 border-gray-300";
  return severityColors[severity] || "bg-gray-100 text-gray-600 border-gray-300";
}

export default function Panel({ 
  title, 
  subtitle, 
  answer, 
  sources, 
  chunksRetrieved, 
  uniqueDocuments,
  metrics,
  showEnhancements = false,
  isOptimized = false,
}: PanelProps) {
  return (
    <div className={`rounded-xl shadow-lg overflow-hidden h-full flex flex-col ${
      isOptimized 
        ? 'bg-gradient-to-b from-indigo-50 to-white ring-2 ring-indigo-200' 
        : 'bg-white'
    }`}>
      {/* -------------------------------------------------
          Header Section
          ------------------------------------------------- */}
      <div className={`px-6 py-4 border-b ${
        isOptimized 
          ? 'bg-gradient-to-r from-indigo-600 to-purple-600 text-white' 
          : 'bg-gradient-to-r from-slate-100 to-slate-50 border-slate-200'
      }`}>
        <h3 className={`text-xl font-bold ${isOptimized ? 'text-white' : 'text-slate-800'}`}>
          {title}
        </h3>
        {subtitle && (
          <p className={`text-sm mt-1 ${isOptimized ? 'text-indigo-100' : 'text-slate-500'}`}>
            {subtitle}
          </p>
        )}
        
        {/* -------------------------------------------------
            Clip 3: Feature Badges (Optimized Panel Only)
            Shows what enhancements are active
            ------------------------------------------------- */}
        {showEnhancements && (
          <div className="flex flex-wrap gap-2 mt-3">
            {metrics?.hybrid_enabled && (
              <span className="inline-flex items-center gap-1 px-2 py-1 rounded-full text-xs font-medium bg-white/20 text-white border border-white/30">
                <svg className="w-3 h-3" fill="currentColor" viewBox="0 0 20 20">
                  <path d="M9.049 2.927c.3-.921 1.603-.921 1.902 0l1.07 3.292a1 1 0 00.95.69h3.462c.969 0 1.371 1.24.588 1.81l-2.8 2.034a1 1 0 00-.364 1.118l1.07 3.292c.3.921-.755 1.688-1.54 1.118l-2.8-2.034a1 1 0 00-1.175 0l-2.8 2.034c-.784.57-1.838-.197-1.539-1.118l1.07-3.292a1 1 0 00-.364-1.118L2.98 8.72c-.783-.57-.38-1.81.588-1.81h3.461a1 1 0 00.951-.69l1.07-3.292z" />
                </svg>
                Hybrid Retrieval
              </span>
            )}
            {metrics?.rerank_applied && (
              <span className="inline-flex items-center gap-1 px-2 py-1 rounded-full text-xs font-medium bg-white/20 text-white border border-white/30">
                <svg className="w-3 h-3" fill="currentColor" viewBox="0 0 20 20">
                  <path fillRule="evenodd" d="M3 4a1 1 0 011-1h12a1 1 0 110 2H4a1 1 0 01-1-1zm0 4a1 1 0 011-1h12a1 1 0 110 2H4a1 1 0 01-1-1zm0 4a1 1 0 011-1h12a1 1 0 110 2H4a1 1 0 01-1-1zm0 4a1 1 0 011-1h12a1 1 0 110 2H4a1 1 0 01-1-1z" clipRule="evenodd" />
                </svg>
                Reranking Active
              </span>
            )}
            <span className="inline-flex items-center gap-1 px-2 py-1 rounded-full text-xs font-medium bg-white/20 text-white border border-white/30">
              <svg className="w-3 h-3" fill="currentColor" viewBox="0 0 20 20">
                <path fillRule="evenodd" d="M17.707 9.293a1 1 0 010 1.414l-7 7a1 1 0 01-1.414 0l-7-7A.997.997 0 012 10V5a3 3 0 013-3h5c.256 0 .512.098.707.293l7 7zM5 6a1 1 0 100-2 1 1 0 000 2z" clipRule="evenodd" />
              </svg>
              Rich Metadata
            </span>
          </div>
        )}
      </div>

      {/* -------------------------------------------------
          Clip 3: Metrics Display
          Shows operational signals for monitoring
          ------------------------------------------------- */}
      {(chunksRetrieved !== undefined || metrics) && (
        <div className={`px-6 py-3 border-b ${
          isOptimized ? 'bg-indigo-50/50 border-indigo-100' : 'bg-slate-50 border-slate-200'
        }`}>
          <div className="text-xs font-semibold text-slate-500 mb-2 uppercase tracking-wide">
            📊 Retrieval Metrics
          </div>
          <div className="grid grid-cols-2 gap-3 text-sm">
            {/* Timing */}
            {metrics?.total_time_ms !== undefined && (
              <div className="flex items-center gap-2">
                <span className="text-slate-500">⏱️</span>
                <span className="font-mono font-medium text-slate-700">
                  {metrics.total_time_ms.toFixed(0)}ms
                </span>
                <span className="text-xs text-slate-400">total</span>
              </div>
            )}
            
            {/* Chunks Retrieved */}
            <div className="flex items-center gap-2">
              <span className="text-slate-500">📄</span>
              <span className="font-mono font-medium text-slate-700">
                {chunksRetrieved ?? metrics?.chunks_retrieved ?? 0}
              </span>
              <span className="text-xs text-slate-400">chunks</span>
            </div>
            
            {/* BM25 Contribution (Clip 3) */}
            {metrics?.hybrid_unique_from_bm25 !== undefined && metrics.hybrid_unique_from_bm25 > 0 && (
              <div className="flex items-center gap-2 col-span-2">
                <span className="text-emerald-500">✨</span>
                <span className="text-emerald-700 font-medium">
                  {metrics.hybrid_unique_from_bm25} from BM25
                </span>
                <span className="text-xs text-emerald-500">
                  (keyword matches vector missed)
                </span>
              </div>
            )}
          </div>
        </div>
      )}

      {/* -------------------------------------------------
          Answer Section
          ------------------------------------------------- */}
      <div className="px-6 py-4 border-b border-slate-200 flex-grow">
        <h4 className="text-xs font-semibold text-slate-400 mb-3 uppercase tracking-wide">
          Answer
        </h4>
        {metrics?.confidence && metrics.confidence !== 'unchecked' && (
          <p
            className={`mb-3 inline-block rounded-full border px-2 py-1 text-xs font-medium ${
              metrics.confidence === 'high'
                ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                : metrics.confidence === 'medium'
                ? 'bg-amber-50 text-amber-700 border-amber-200'
                : 'bg-red-50 text-red-700 border-red-200'
            }`}
          >
            {metrics.confidence === 'low'
              ? 'Low confidence: check the sources, the answer may not be supported by them'
              : metrics.confidence === 'high'
              ? 'Passed the source check (still verify important figures)'
              : 'Passed the source check, but the sources are a weak match'}
          </p>
        )}
        <div className="text-slate-700 leading-relaxed whitespace-pre-wrap">
          {answer}
        </div>
      </div>

      {/* -------------------------------------------------
          Sources Section (Enhanced for Clip 3)
          ------------------------------------------------- */}
      {sources.length > 0 && (
        <div className={`px-6 py-4 ${isOptimized ? 'bg-indigo-50/30' : 'bg-slate-50'}`}>
          <h4 className="text-xs font-semibold text-slate-400 mb-3 uppercase tracking-wide">
            Sources ({sources.length} documents)
          </h4>
          <div className="space-y-3 max-h-80 overflow-y-auto">
            {sources.map((source, index) => (
              <div
                key={index}
                className={`rounded-lg p-4 transition-all hover:shadow-md ${
                  isOptimized 
                    ? 'bg-white border border-indigo-100 hover:border-indigo-200' 
                    : 'bg-white border border-slate-200 hover:border-slate-300'
                }`}
              >
                {/* Source Header */}
                <div className="flex items-start justify-between mb-2">
                  <h5 className="font-semibold text-slate-800 text-sm leading-tight flex-1">
                    {source.title}
                  </h5>
                  {/* Clip 3: Rerank position indicator */}
                  {source.rerank_position && (
                    <span className="ml-2 text-xs bg-indigo-100 text-indigo-700 px-2 py-0.5 rounded-full font-medium">
                      #{source.rerank_position}
                    </span>
                  )}
                </div>
                
                {/* Metadata Badges */}
                <div className="flex flex-wrap gap-1.5 mb-2">
                  {/* System badge */}
                  <span className="inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-blue-50 text-blue-700 border border-blue-200">
                    {source.system}
                  </span>
                  
                  {/* Category badge */}
                  <span className="inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-slate-100 text-slate-600 border border-slate-200">
                    {source.category}
                  </span>
                  
                  {/* -------------------------------------------------
                      Clip 3: Rich Metadata Badges
                      These show the additional context that helps
                      users understand document relevance
                      ------------------------------------------------- */}
                  
                  {/* Severity badge with color coding */}
                  {source.severity && (
                    <span className={`inline-flex items-center px-2 py-0.5 rounded text-xs font-medium border ${getSeverityStyle(source.severity)}`}>
                      {source.severity === 'Critical' && '🔴 '}
                      {source.severity === 'High' && '🟠 '}
                      {source.severity === 'Medium' && '🟡 '}
                      {source.severity === 'Low' && '🟢 '}
                      {source.severity}
                    </span>
                  )}
                  
                  {/* Version badge */}
                  {source.version && source.version !== '1.0' && (
                    <span className="inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-purple-50 text-purple-700 border border-purple-200">
                      v{source.version}
                    </span>
                  )}
                  
                  {/* Error code badge */}
                  {source.error_code && (
                    <span className="inline-flex items-center px-2 py-0.5 rounded text-xs font-mono font-medium bg-rose-50 text-rose-700 border border-rose-200">
                      {source.error_code}
                    </span>
                  )}
                </div>
                
                {/* -------------------------------------------------
                    Clip 3: Owner and Last Updated
                    Shows document provenance for trust
                    ------------------------------------------------- */}
                {(source.owner || source.last_updated) && (
                  <div className="flex items-center gap-3 text-xs text-slate-400 mb-2">
                    {source.owner && source.owner !== 'Unassigned' && (
                      <span className="flex items-center gap-1">
                        <svg className="w-3 h-3" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z" />
                        </svg>
                        {source.owner}
                      </span>
                    )}
                    {source.last_updated && (
                      <span className="flex items-center gap-1">
                        <svg className="w-3 h-3" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M8 7V3m8 4V3m-9 8h10M5 21h14a2 2 0 002-2V7a2 2 0 00-2-2H5a2 2 0 00-2 2v12a2 2 0 002 2z" />
                        </svg>
                        {source.last_updated}
                      </span>
                    )}
                  </div>
                )}
                
                {/* Snippet */}
                <p className="text-xs text-slate-500 leading-relaxed line-clamp-3">
                  {source.snippet}
                </p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
