/**
 * SearchStatus: live progress of a knowledge base query.
 *
 * The backend's POST /api/query/stream reports each step of the search
 * (vector search, keyword search, merge, rerank, answer, answer check) as it
 * starts and finishes. This component lists those steps with their state,
 * the model each one runs on, what each found and how long it took, plus a
 * running timer.
 */

'use client';

import { useEffect, useState } from 'react';

export type StageStatus = 'pending' | 'running' | 'done' | 'skipped';

export interface StageEvent {
  type: 'stage';
  stage: string;
  status: Exclude<StageStatus, 'pending'>;
  model?: string;
  detail?: string;
  ms?: number;
}

export interface StageState {
  status: StageStatus;
  model?: string;
  detail?: string;
  ms?: number;
  startedAt?: number;
}

// usesModel: false for steps that are plain algorithms with no model.
export const STAGES: { key: string; label: string; usesModel: boolean }[] = [
  { key: 'vector', label: 'Searching by meaning (vector search)', usesModel: true },
  { key: 'bm25', label: 'Searching by keyword (BM25)', usesModel: false },
  { key: 'merge', label: 'Combining results', usesModel: false },
  { key: 'rerank', label: 'Reranking by relevance', usesModel: true },
  { key: 'generate', label: 'Writing the answer', usesModel: true },
  { key: 'check', label: 'Checking the answer against the sources', usesModel: true },
];

export function initialStages(): Record<string, StageState> {
  return Object.fromEntries(STAGES.map((s) => [s.key, { status: 'pending' as StageStatus }]));
}

/** Apply one stage event from the stream to the current state. */
export function applyStageEvent(
  prev: Record<string, StageState>,
  event: StageEvent,
): Record<string, StageState> {
  const old = prev[event.stage] ?? { status: 'pending' };
  return {
    ...prev,
    [event.stage]: {
      status: event.status,
      model: event.model ?? old.model,
      detail: event.detail ?? old.detail,
      ms: event.ms,
      startedAt: event.status === 'running' ? Date.now() : old.startedAt,
    },
  };
}

function formatMs(ms: number): string {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
}

function Icon({ status }: { status: StageStatus }) {
  if (status === 'running') {
    return (
      <span
        className="inline-block w-4 h-4 rounded-full border-2 border-indigo-200 border-t-indigo-600 animate-spin"
        aria-label="Running"
      />
    );
  }
  if (status === 'done') {
    return (
      <span className="inline-flex w-4 h-4 items-center justify-center rounded-full bg-emerald-500 text-white text-[10px] font-bold" aria-label="Done">
        ✓
      </span>
    );
  }
  if (status === 'skipped') {
    return (
      <span className="inline-flex w-4 h-4 items-center justify-center rounded-full bg-slate-200 text-slate-500 text-[10px] font-bold" aria-label="Skipped">
        –
      </span>
    );
  }
  return <span className="inline-block w-4 h-4 rounded-full border-2 border-slate-200" aria-label="Waiting" />;
}

interface Props {
  stages: Record<string, StageState>;
  startedAt: number | null;
  finishedAt: number | null;
  failed?: boolean;
}

export default function SearchStatus({ stages, startedAt, finishedAt, failed }: Props) {
  // Re-render every 100 ms while the search runs, for the live timers.
  const [now, setNow] = useState(Date.now());
  const running = startedAt !== null && finishedAt === null;
  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => setNow(Date.now()), 100);
    return () => clearInterval(id);
  }, [running]);

  if (startedAt === null) return null;
  const total = (finishedAt ?? now) - startedAt;
  const current = STAGES.find((s) => stages[s.key]?.status === 'running');

  let heading = 'Searching…';
  if (failed) heading = 'Search failed';
  else if (finishedAt !== null) heading = 'Search complete';
  else if (current) heading = `${current.label}…`;

  return (
    <div className="bg-white rounded-xl shadow-md border border-slate-200 p-5 mb-6" aria-live="polite">
      <div className="flex items-center justify-between mb-3">
        <h2 className={`text-sm font-semibold ${failed ? 'text-red-600' : 'text-slate-700'}`}>{heading}</h2>
        <span className="text-xs font-mono text-slate-500">{formatMs(total)}</span>
      </div>
      <ol className="space-y-2">
        {STAGES.map(({ key, label, usesModel }) => {
          const st = stages[key] ?? { status: 'pending' as StageStatus };
          const elapsed =
            st.status === 'running' && st.startedAt ? now - st.startedAt : st.ms;
          return (
            <li key={key} className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm">
              <Icon status={st.status} />
              <span
                className={
                  st.status === 'pending'
                    ? 'text-slate-400'
                    : st.status === 'skipped'
                      ? 'text-slate-400 line-through'
                      : st.status === 'running'
                        ? 'text-indigo-700 font-medium'
                        : 'text-slate-700'
                }
              >
                {label}
              </span>
              {st.model ? (
                <span
                  className="px-1.5 py-0.5 rounded bg-indigo-50 border border-indigo-100 text-[11px] font-mono text-indigo-700"
                  title="Model used in this step"
                >
                  {st.model}
                </span>
              ) : (
                !usesModel &&
                st.status !== 'pending' && (
                  <span className="text-[11px] text-slate-400 italic" title="This step is an algorithm, not a model">
                    no model
                  </span>
                )
              )}
              {st.detail && <span className="text-xs text-slate-500">· {st.detail}</span>}
              {elapsed !== undefined && (
                <span className="ml-auto text-xs font-mono text-slate-400">{formatMs(elapsed)}</span>
              )}
            </li>
          );
        })}
      </ol>
    </div>
  );
}
