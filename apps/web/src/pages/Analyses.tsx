import {
  TASK_SPEC,
  type AnalysisSort,
  type AnalysisSummary,
  type PaginationMeta,
} from '@pneumovision/shared';
import { useQuery } from '@tanstack/react-query';
import { Link, useSearchParams } from 'react-router-dom';

import { useAuth } from '../app/auth.jsx';
import { api, apiErrorMessage } from '../lib/api.js';
import { cn } from '../lib/cn.js';
import { relativeTime, shortDateTime } from '../lib/format.js';
import { Icon } from '../components/icons.jsx';
import { RiskBadge } from '../components/risk.jsx';
import { Button, Card, EmptyState, ErrorState, SkeletonRows } from '../components/ui.jsx';

const PAGE_SIZE = 25;

const TASK_OPTIONS = [
  { value: '', label: 'All tasks' },
  { value: 'mortality', label: 'Mortality' },
  { value: 'pneumonia', label: 'Pneumonia' },
] as const;

const RISK_OPTIONS = [
  { value: '', label: 'Any risk' },
  { value: 'moderate', label: 'Moderate and above' },
  { value: 'high', label: 'High and above' },
  { value: 'critical', label: 'Critical only' },
] as const;

const SORT_OPTIONS: { value: AnalysisSort; label: string }[] = [
  { value: 'newest', label: 'Newest first' },
  { value: 'oldest', label: 'Oldest first' },
  { value: 'highest', label: 'Highest risk first' },
  { value: 'lowest', label: 'Lowest risk first' },
];

const FILTER_KEYS = ['task', 'risk', 'from', 'to', 'sort'] as const;

/** A yyyy-mm-dd date input as the local start or end of that day, in ISO. */
function dayBound(day: string, end: boolean): string | undefined {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(day)) return undefined;
  const date = new Date(`${day}T${end ? '23:59:59.999' : '00:00:00'}`);
  return Number.isNaN(date.getTime()) ? undefined : date.toISOString();
}

const MODALITY_LABELS = { EHR: 'Vitals', CXR: 'X-ray', RR: 'Notes', DN: 'Discharge' } as const;

/** A Link styled as the primary button — Button renders a <button>. */
const NEW_ANALYSIS_CLASS =
  'inline-flex h-11 items-center gap-2 rounded-control bg-accent px-4 text-sm font-semibold text-accent-on transition hover:brightness-110';

/**
 * The Analyze tab's landing page: the current user's past runs, with the form
 * one click away at `/analyze/new`.
 *
 * Ad-hoc stays are kept off the ward dashboard, so this is the only way back
 * to a report after leaving it.
 */
export function AnalysesPage() {
  const [params, setParams] = useSearchParams();
  const page = Math.max(1, Number(params.get('page')) || 1);
  const task = params.get('task') ?? '';
  const risk = params.get('risk') ?? '';
  const from = params.get('from') ?? '';
  const to = params.get('to') ?? '';
  const sort = SORT_OPTIONS.find((o) => o.value === params.get('sort'))?.value ?? 'newest';
  const filtered = Boolean(task || risk || from || to || sort !== 'newest');

  /** Any filter change goes back to page 1. */
  const setFilter = (key: (typeof FILTER_KEYS)[number], value: string) => {
    const search = new URLSearchParams(params);
    if (value) search.set(key, value);
    else search.delete(key);
    search.delete('page');
    setParams(search);
  };
  const clearFilters = () => {
    const search = new URLSearchParams(params);
    for (const key of FILTER_KEYS) search.delete(key);
    search.delete('page');
    setParams(search);
  };
  // Admins see every doctor's runs, read-only: the list says whose each one
  // is, and there is no form or report for them (an admin is not a doctor).
  const isAdmin = useAuth().user?.role === 'admin';
  const showRequester = isAdmin;

  const query = useQuery({
    queryKey: ['analyses', { page, task, risk, from, to, sort }],
    queryFn: async () => {
      const res = await api.get<{ data: AnalysisSummary[]; meta: PaginationMeta }>('/analyses', {
        params: {
          page,
          limit: PAGE_SIZE,
          sort,
          ...(task ? { task } : {}),
          ...(risk ? { minRisk: risk } : {}),
          ...(dayBound(from, false) ? { from: dayBound(from, false) } : {}),
          ...(dayBound(to, true) ? { to: dayBound(to, true) } : {}),
        },
      });
      return res.data;
    },
    // A run submitted moments ago may still be scoring.
    refetchInterval: (q) =>
      q.state.data?.data.some((a) => a.status === 'queued' || a.status === 'running')
        ? 3_000
        : false,
  });

  const goTo = (next: number) => {
    const search = new URLSearchParams(params);
    if (next <= 1) search.delete('page');
    else search.set('page', String(next));
    setParams(search);
  };

  const meta = query.data?.meta;

  const columns = [
    'Submitted',
    'Patient',
    ...(showRequester ? ['Requested by'] : []),
    'Task',
    'Result',
    'Inputs sent',
    'Status',
    ...(isAdmin ? [] : ['']),
  ];

  return (
    <div className="flex flex-col gap-[22px]">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-[28px] font-bold tracking-[-0.02em] text-ink">Analyses</h1>
          <p className="mt-1.5 text-ink-secondary">
            {isAdmin
              ? 'Every analysis run by the doctors. Read-only.'
              : 'Runs you have submitted. Reports stay available after you leave them.'}
          </p>
        </div>
        {!isAdmin && (
          <Link to="/analyze/new" className={NEW_ANALYSIS_CLASS}>
            <Icon name="plus" size={18} strokeWidth={2} />
            New analysis
          </Link>
        )}
      </header>

      <div
        role="search"
        aria-label="Filter analyses"
        className="card flex flex-wrap items-end gap-3 p-4"
      >
        <label className="flex flex-col gap-1 text-xs font-semibold text-ink-secondary">
          Task
          <select
            value={task}
            onChange={(e) => setFilter('task', e.target.value)}
            className="field-input font-normal"
          >
            {TASK_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
        </label>
        <label className="flex flex-col gap-1 text-xs font-semibold text-ink-secondary">
          Risk
          <select
            value={risk}
            onChange={(e) => setFilter('risk', e.target.value)}
            className="field-input font-normal"
          >
            {RISK_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
        </label>
        <label className="flex flex-col gap-1 text-xs font-semibold text-ink-secondary">
          From
          <input
            type="date"
            value={from}
            max={to || undefined}
            onChange={(e) => setFilter('from', e.target.value)}
            className="field-input font-normal"
          />
        </label>
        <label className="flex flex-col gap-1 text-xs font-semibold text-ink-secondary">
          To
          <input
            type="date"
            value={to}
            min={from || undefined}
            onChange={(e) => setFilter('to', e.target.value)}
            className="field-input font-normal"
          />
        </label>
        <label className="flex flex-col gap-1 text-xs font-semibold text-ink-secondary">
          Sort
          <select
            value={sort}
            onChange={(e) => setFilter('sort', e.target.value === 'newest' ? '' : e.target.value)}
            className="field-input font-normal"
          >
            {SORT_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
        </label>
        {filtered && (
          <Button variant="ghost" onClick={clearFilters} className="h-[44px]">
            Clear filters
          </Button>
        )}
      </div>

      {query.isLoading ? (
        <Card bodyClassName="p-5">
          <SkeletonRows rows={6} />
        </Card>
      ) : query.error ? (
        <Card>
          <ErrorState message={apiErrorMessage(query.error)} onRetry={() => void query.refetch()} />
        </Card>
      ) : (query.data?.data.length ?? 0) === 0 ? (
        <Card>
          <EmptyState
            icon="◷"
            title={filtered ? 'No analyses match these filters' : 'No analyses yet'}
            description={
              filtered
                ? 'Change or clear the filters to see more.'
                : isAdmin
                  ? 'Analyses appear here once a doctor runs one.'
                  : 'Run one to see how the model reasons about a patient.'
            }
            action={
              isAdmin || filtered ? undefined : (
                <Link to="/analyze/new" className={NEW_ANALYSIS_CLASS}>
                  New analysis
                </Link>
              )
            }
          />
        </Card>
      ) : (
        <Card bodyClassName="p-0">
          {/* Phones: one card per analysis instead of a sideways-scrolling table. */}
          <ul className="divide-y divide-hairline md:hidden" aria-label="Analyses">
            {query.data?.data.map((analysis) => (
              <AnalysisCard
                key={analysis.predictionId}
                analysis={analysis}
                showRequester={showRequester}
                readOnly={isAdmin}
              />
            ))}
          </ul>
          <div className="hidden w-full min-w-0 overflow-x-auto md:block">
            <table className="w-full min-w-[860px] text-sm">
              <thead>
                <tr className="table-head">
                  {columns.map((heading, i) => (
                    <th key={heading || `spacer-${i}`}>{heading}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {query.data?.data.map((analysis) => (
                  <AnalysisRow
                    key={analysis.predictionId}
                    analysis={analysis}
                    showRequester={showRequester}
                    readOnly={isAdmin}
                  />
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {meta && meta.totalPages > 1 && (
        <nav
          className="flex items-center justify-between text-xs text-ink-secondary"
          aria-label="Pages"
        >
          <span className="tnum">
            Page {meta.page} of {meta.totalPages} · {meta.total} analyses
          </span>
          <div className="flex gap-2">
            <Button size="sm" variant="ghost" disabled={page <= 1} onClick={() => goTo(page - 1)}>
              ← Previous
            </Button>
            <Button
              size="sm"
              variant="ghost"
              disabled={page >= meta.totalPages}
              onClick={() => goTo(page + 1)}
            >
              Next →
            </Button>
          </div>
        </nav>
      )}
    </div>
  );
}

function AnalysisCard({
  analysis,
  showRequester,
  readOnly,
}: {
  analysis: AnalysisSummary;
  showRequester: boolean;
  readOnly: boolean;
}) {
  const used = new Set<string>(analysis.inputsUsed.map((m) => m.toUpperCase()));
  return (
    <li className="flex flex-col gap-2 px-4 py-3.5 text-sm">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          {readOnly ? (
            <span className="font-semibold text-ink">{analysis.pseudoId}</span>
          ) : (
            <Link
              to={`/stays/${analysis.stayId}`}
              className="font-semibold text-ink hover:underline"
            >
              {analysis.pseudoId}
            </Link>
          )}
          <div className="text-xs capitalize text-ink-secondary">
            {analysis.task} · {shortDateTime(analysis.createdAt)}
          </div>
          {showRequester && (
            <div className="text-xs text-ink-muted">
              By {analysis.requestedBy?.name ?? 'Unknown'}
            </div>
          )}
        </div>
        {analysis.status === 'done' ? (
          <RiskBadge probability={analysis.probability} />
        ) : (
          <span className="text-xs capitalize text-ink-muted">{analysis.status}</span>
        )}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap gap-1">
          {TASK_SPEC[analysis.task].modalities.map((m) => (
            <span key={m} className={used.has(m) ? 'badge-on' : 'badge-off'}>
              <span aria-hidden="true">{used.has(m) ? '✓' : '✕'}</span>
              {MODALITY_LABELS[m]}
            </span>
          ))}
        </div>
        {!readOnly && analysis.status === 'done' && (
          <Link
            to={`/predictions/${analysis.predictionId}`}
            className="whitespace-nowrap text-xs font-semibold text-accent-ink hover:underline"
          >
            Result →
          </Link>
        )}
      </div>
      {analysis.comment && (
        <p className="whitespace-pre-wrap break-words rounded-lg bg-surface-2 px-2.5 py-1.5 text-xs text-ink-secondary">
          {analysis.comment}
        </p>
      )}
    </li>
  );
}

function AnalysisRow({
  analysis,
  showRequester,
  readOnly,
}: {
  analysis: AnalysisSummary;
  showRequester: boolean;
  readOnly: boolean;
}) {
  const used = new Set<string>(analysis.inputsUsed.map((m) => m.toUpperCase()));

  return (
    <tr className="border-t border-hairline hover:bg-softer">
      <td className="px-3.5 py-3 pl-5 text-ink-secondary">
        <div>{shortDateTime(analysis.createdAt)}</div>
        <div className="text-xs text-ink-muted">{relativeTime(analysis.createdAt)}</div>
      </td>
      <td className="px-3.5 py-3 font-semibold text-ink">
        {readOnly ? (
          analysis.pseudoId
        ) : (
          <Link to={`/stays/${analysis.stayId}`} className="hover:underline">
            {analysis.pseudoId}
          </Link>
        )}
      </td>
      {showRequester && (
        <td className="px-3.5 py-3 text-ink-secondary">
          {analysis.requestedBy?.name ?? 'Unknown'}
        </td>
      )}
      <td className="px-3.5 py-3 capitalize text-ink-secondary">{analysis.task}</td>
      <td className="px-3.5 py-3">
        {analysis.status === 'done' ? (
          <RiskBadge probability={analysis.probability} />
        ) : (
          <span className="text-ink-muted">No result</span>
        )}
      </td>
      <td className="px-3.5 py-3">
        <div className="flex flex-wrap gap-1">
          {TASK_SPEC[analysis.task].modalities.map((m) => {
            const present = used.has(m);
            return (
              <span
                key={m}
                title={`${MODALITY_LABELS[m]}: ${present ? 'sent to the model' : 'missing'}`}
                className={present ? 'badge-on' : 'badge-off'}
              >
                <span aria-hidden="true">{present ? '✓' : '✕'}</span>
                {MODALITY_LABELS[m]}
              </span>
            );
          })}
          {analysis.excludedCount > 0 && (
            <span
              title="Discharge notes are never sent to the models (outcome leakage)"
              className="badge-off"
            >
              <span aria-hidden="true">⊘</span>
              {analysis.excludedCount} excluded
            </span>
          )}
        </div>
      </td>
      <td className="px-3.5 py-3">
        <span
          title={analysis.error ?? undefined}
          className={cn(
            'inline-flex h-6 items-center rounded-full px-2.5 text-xs font-semibold capitalize',
            analysis.status === 'done' && 'chip-low',
            analysis.status === 'failed' && 'chip-critical',
            (analysis.status === 'queued' || analysis.status === 'running') && 'chip-neutral',
          )}
        >
          {analysis.status}
        </span>
      </td>
      {!readOnly && (
        <td className="px-3.5 py-3 pr-5 text-right">
          {analysis.status === 'done' && (
            <Link
              to={`/predictions/${analysis.predictionId}`}
              className="whitespace-nowrap text-xs font-semibold text-accent-ink hover:underline"
            >
              Result →
            </Link>
          )}
        </td>
      )}
    </tr>
  );
}
