/**
 * Panel Component for Clip 2 - RAG Engine Comparison
 * 
 * This component displays the results from a single RAG engine
 * in a clean, card-based layout. Used for side-by-side comparison.
 */

interface Source {
  title: string;
  system: string;
  category: string;
  snippet: string;
}

interface PanelProps {
  title: string;
  subtitle?: string;
  answer: string;
  sources: Source[];
  chunksRetrieved?: number;
  uniqueDocuments?: number;
}

export default function Panel({ title, subtitle, answer, sources, chunksRetrieved, uniqueDocuments }: PanelProps) {
  return (
    <div className="bg-white rounded-lg shadow-md overflow-hidden h-full flex flex-col">
      {/* Header */}
      <div className="bg-gradient-to-r from-blue-50 to-indigo-50 px-6 py-4 border-b border-blue-100">
        <h3 className="text-xl font-bold text-blue-900">{title}</h3>
        {subtitle && (
          <p className="text-sm text-blue-600 mt-1">{subtitle}</p>
        )}
        {/* Retrieval Stats - PROMINENT DISPLAY */}
        {chunksRetrieved !== undefined && (
          <div className="mt-3 p-3 bg-white/50 rounded-lg border border-blue-200">
            <div className="text-xs text-blue-700 font-semibold mb-2">📊 Retrieval Metrics</div>
            <div className="flex gap-4">
              <div className="flex items-center gap-2">
                <span className="text-2xl font-bold text-blue-600">{chunksRetrieved}</span>
                <span className="text-xs text-blue-700">chunks<br/>retrieved</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="text-2xl font-bold text-indigo-600">{uniqueDocuments}</span>
                <span className="text-xs text-indigo-700">unique<br/>documents</span>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Answer Section */}
      <div className="px-6 py-4 border-b border-gray-200 flex-grow">
        <h4 className="text-sm font-semibold text-gray-500 mb-3 uppercase tracking-wide">
          Answer
        </h4>
        <div className="text-gray-800 leading-relaxed whitespace-pre-wrap">
          {answer}
        </div>
      </div>

      {/* Sources Section */}
      {sources.length > 0 && (
        <div className="px-6 py-4 bg-gray-50">
          <h4 className="text-sm font-semibold text-gray-500 mb-3 uppercase tracking-wide">
            Sources ({sources.length})
          </h4>
          <div className="space-y-3 max-h-64 overflow-y-auto">
            {sources.map((source, index) => (
              <div
                key={index}
                className="bg-white border border-gray-200 rounded-lg p-3 hover:shadow-sm transition-shadow"
              >
                <div className="flex items-start justify-between mb-2">
                  <h5 className="font-medium text-gray-900 text-sm">
                    {source.title}
                  </h5>
                </div>
                <div className="flex gap-2 mb-2 flex-wrap">
                  <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium bg-blue-100 text-blue-800">
                    {source.system}
                  </span>
                  <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium bg-green-100 text-green-800">
                    {source.category}
                  </span>
                </div>
                <p className="text-xs text-gray-600 line-clamp-2">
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

