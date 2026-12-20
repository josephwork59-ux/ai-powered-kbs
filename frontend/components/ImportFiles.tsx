/**
 * Import Files
 * ============
 *
 * Upload files of any format into the knowledge base folder (or one of its
 * subfolders) and index them straight away. "New subfolder" creates a folder
 * inside the one currently selected.
 *
 * Backend: GET /api/files, POST /api/folders, POST /api/import
 */

'use client';

import { useCallback, useEffect, useRef, useState } from 'react';

const API = 'http://localhost:8000';

interface KbFile {
  path: string;
  folder: string;
  name: string;
  size: number;
}

interface ImportResult {
  name: string;
  path?: string;
  size?: number;
  status: 'indexed' | 'queued' | 'stored' | 'error';
  documents?: number;
  message?: string;
}

const STATUS_STYLE: Record<ImportResult['status'], string> = {
  indexed: 'bg-emerald-100 text-emerald-800',
  queued: 'bg-sky-100 text-sky-800',
  stored: 'bg-amber-100 text-amber-800',
  error: 'bg-red-100 text-red-800',
};

const STATUS_LABEL: Record<ImportResult['status'], string> = {
  indexed: 'Indexed',
  queued: 'Image queued',
  stored: 'Stored only',
  error: 'Failed',
};

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function folderLabel(folder: string): string {
  return folder ? `/${folder}` : '/ (top level)';
}

async function errorText(response: Response, fallback: string): Promise<string> {
  const data = await response.json().catch(() => ({}));
  return typeof data.detail === 'string' ? data.detail : fallback;
}

export default function ImportFiles() {
  const [open, setOpen] = useState(false);
  const [folders, setFolders] = useState<string[]>(['']);
  const [files, setFiles] = useState<KbFile[]>([]);
  const [folder, setFolder] = useState('');
  const [picked, setPicked] = useState<File[]>([]);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<ImportResult[] | null>(null);
  const [newFolderOpen, setNewFolderOpen] = useState(false);
  const [newFolderName, setNewFolderName] = useState('');
  const inputRef = useRef<HTMLInputElement>(null);

  const refresh = useCallback(async () => {
    try {
      const response = await fetch(`${API}/api/files`);
      if (!response.ok) throw new Error(await errorText(response, 'Could not list the knowledge base files'));
      const data = await response.json();
      setFolders(data.folders);
      setFiles(data.files);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not reach the backend');
    }
  }, []);

  useEffect(() => {
    if (open) refresh();
  }, [open, refresh]);

  // An error is about the folder it happened in: drop it when another folder is chosen.
  useEffect(() => {
    setError(null);
  }, [folder]);

  const addPicked = (list: FileList | null) => {
    if (!list) return;
    // Copy now: the FileList is emptied when the input is reset right after this call,
    // and the state updater below runs later.
    const added = Array.from(list);
    setPicked((prev) => [...prev, ...added]);
    setResults(null);
  };

  const createFolder = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newFolderName.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const response = await fetch(`${API}/api/folders`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ parent: folder, name: newFolderName.trim() }),
      });
      if (!response.ok) throw new Error(await errorText(response, 'Could not create the folder'));
      const data = await response.json();
      await refresh();
      setFolder(data.path);
      setNewFolderName('');
      setNewFolderOpen(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not create the folder');
    } finally {
      setBusy(false);
    }
  };

  const importFiles = async () => {
    if (!picked.length) return;
    setBusy(true);
    setError(null);
    setResults(null);
    try {
      const body = new FormData();
      picked.forEach((f) => body.append('files', f, f.name));
      body.append('folder', folder);
      const response = await fetch(`${API}/api/import`, { method: 'POST', body });
      if (!response.ok) throw new Error(await errorText(response, 'Import failed'));
      const data = await response.json();
      setResults(data.files);
      setPicked([]);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Import failed');
    } finally {
      setBusy(false);
    }
  };

  const filesHere = files.filter((f) => f.folder === folder);
  const subfolders = folders.filter((f) => f && f.split('/').slice(0, -1).join('/') === folder);

  return (
    <div className="bg-white rounded-xl shadow-md border border-slate-200 p-6 mb-6">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        className="w-full flex items-center justify-between text-left"
        aria-expanded={open}
      >
        <span>
          <span className="block text-sm font-semibold text-slate-500 uppercase tracking-wide">Import Files</span>
          <span className="block text-sm text-slate-600 mt-1">
            Add files of any format to the knowledge base, in any folder or a new subfolder.
          </span>
        </span>
        <span className="text-slate-400 text-xl ml-4">{open ? '−' : '+'}</span>
      </button>

      {open && (
        <div className="mt-5 space-y-4">
          {/* Destination folder + Create Subfolder */}
          <div>
            <label htmlFor="import-folder" className="block text-sm font-medium text-slate-700 mb-2">
              Import into folder
            </label>
            <div className="flex flex-wrap gap-2">
              <select
                id="import-folder"
                value={folder}
                onChange={(e) => setFolder(e.target.value)}
                disabled={busy}
                className="flex-1 min-w-[12rem] px-3 py-2 border border-slate-300 rounded-lg bg-white focus:ring-2 focus:ring-indigo-500"
              >
                {folders.map((f) => (
                  <option key={f} value={f}>
                    {folderLabel(f)}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={() => setNewFolderOpen(!newFolderOpen)}
                disabled={busy}
                className="px-4 py-2 rounded-lg border-2 border-slate-200 text-sm font-medium text-slate-700 hover:border-indigo-300 hover:bg-slate-50 disabled:opacity-50"
              >
                New subfolder
              </button>
            </div>

            {newFolderOpen && (
              <form onSubmit={createFolder} className="mt-3 flex flex-wrap gap-2 items-center">
                <span className="text-sm text-slate-500">In {folderLabel(folder)}:</span>
                <input
                  autoFocus
                  value={newFolderName}
                  onChange={(e) => setNewFolderName(e.target.value)}
                  placeholder="Subfolder name"
                  disabled={busy}
                  className="flex-1 min-w-[10rem] px-3 py-2 border border-slate-300 rounded-lg focus:ring-2 focus:ring-indigo-500"
                />
                <button
                  type="submit"
                  disabled={busy || !newFolderName.trim()}
                  className="px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-700 disabled:bg-slate-400 text-white text-sm font-semibold"
                >
                  Create
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setNewFolderOpen(false);
                    setNewFolderName('');
                    setError(null);
                  }}
                  className="px-3 py-2 text-sm text-slate-500 hover:text-slate-700"
                >
                  Cancel
                </button>
              </form>
            )}
          </div>

          {/* Drop zone / file picker (any format) */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              addPicked(e.dataTransfer.files);
            }}
            onClick={() => inputRef.current?.click()}
            className={`cursor-pointer rounded-lg border-2 border-dashed p-6 text-center text-sm transition-colors ${
              dragging ? 'border-indigo-500 bg-indigo-50' : 'border-slate-300 hover:border-indigo-300 hover:bg-slate-50'
            }`}
          >
            <input
              ref={inputRef}
              type="file"
              multiple
              className="hidden"
              onChange={(e) => {
                addPicked(e.target.files);
                e.target.value = '';
              }}
            />
            <p className="font-medium text-slate-700">Drop files here or click to choose</p>
            <p className="text-slate-500 mt-1">
              Any format. Text is indexed from PDF, Word, PowerPoint, Excel, CSV, HTML, RTF, OpenDocument,
              Markdown, JSON, logs, code and other text files; images are described by the vision model.
            </p>
          </div>

          {picked.length > 0 && (
            <div>
              <ul className="divide-y divide-slate-100 border border-slate-200 rounded-lg text-sm">
                {picked.map((f, i) => (
                  <li key={`${f.name}-${i}`} className="flex items-center justify-between px-3 py-2">
                    <span className="truncate text-slate-700">{f.name}</span>
                    <span className="flex items-center gap-3 shrink-0 ml-3">
                      <span className="text-slate-400">{formatSize(f.size)}</span>
                      <button
                        type="button"
                        onClick={() => setPicked(picked.filter((_, k) => k !== i))}
                        disabled={busy}
                        className="text-slate-400 hover:text-red-600"
                        aria-label={`Remove ${f.name}`}
                      >
                        ✕
                      </button>
                    </span>
                  </li>
                ))}
              </ul>
              <button
                type="button"
                onClick={importFiles}
                disabled={busy}
                className="mt-3 w-full bg-gradient-to-r from-indigo-600 to-purple-600 hover:from-indigo-700 hover:to-purple-700 disabled:from-slate-400 disabled:to-slate-400 text-white font-semibold py-3 px-6 rounded-lg transition-all shadow-md"
              >
                {busy ? 'Importing and indexing...' : `Import ${picked.length} file${picked.length > 1 ? 's' : ''} into ${folderLabel(folder)}`}
              </button>
            </div>
          )}

          {error && <div className="p-4 bg-red-50 border border-red-200 rounded-lg text-red-700 text-sm">{error}</div>}

          {results && (
            <div>
              <h3 className="text-sm font-medium text-slate-700 mb-2">Import results</h3>
              <ul className="divide-y divide-slate-100 border border-slate-200 rounded-lg text-sm">
                {results.map((r, i) => (
                  <li key={`${r.name}-${i}`} className="px-3 py-2">
                    <div className="flex items-center justify-between gap-3">
                      <span className="truncate text-slate-700">{r.path ?? r.name}</span>
                      <span className={`shrink-0 px-2 py-0.5 rounded text-xs font-medium ${STATUS_STYLE[r.status]}`}>
                        {STATUS_LABEL[r.status]}
                        {r.status === 'indexed' && r.documents ? ` · ${r.documents} doc${r.documents > 1 ? 's' : ''}` : ''}
                      </span>
                    </div>
                    {r.message && <p className="text-xs text-slate-500 mt-1">{r.message}</p>}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* Contents of the selected folder */}
          <div>
            <h3 className="text-sm font-medium text-slate-700 mb-2">In {folderLabel(folder)}</h3>
            {subfolders.length === 0 && filesHere.length === 0 ? (
              <p className="text-sm text-slate-500">This folder is empty.</p>
            ) : (
              <ul className="divide-y divide-slate-100 border border-slate-200 rounded-lg text-sm max-h-64 overflow-y-auto">
                {subfolders.map((f) => (
                  <li key={f}>
                    <button
                      type="button"
                      onClick={() => setFolder(f)}
                      className="w-full text-left px-3 py-2 text-indigo-700 hover:bg-slate-50"
                    >
                      📁 {f.split('/').pop()}
                    </button>
                  </li>
                ))}
                {filesHere.map((f) => (
                  <li key={f.path} className="flex items-center justify-between px-3 py-2">
                    <span className="truncate text-slate-700">{f.name}</span>
                    <span className="text-slate-400 shrink-0 ml-3">{formatSize(f.size)}</span>
                  </li>
                ))}
              </ul>
            )}
            {folder && (
              <button
                type="button"
                onClick={() => setFolder(folder.split('/').slice(0, -1).join('/'))}
                className="mt-2 text-sm text-slate-500 hover:text-slate-700"
              >
                ↑ Up to {folderLabel(folder.split('/').slice(0, -1).join('/'))}
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
