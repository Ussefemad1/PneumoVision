import type { ActivityAction, ActivityEvent, PaginationMeta } from '@pneumovision/shared';
import { useQuery } from '@tanstack/react-query';
import { useSearchParams } from 'react-router-dom';

import { api, apiErrorMessage } from '../lib/api.js';
import { cn } from '../lib/cn.js';
import { relativeTime, shortDateTime } from '../lib/format.js';
import { Button, Card, EmptyState, ErrorState, SkeletonRows } from '../components/ui.jsx';

const PAGE_SIZE = 50;

const ACTION_LABEL: Record<ActivityAction, { label: string; chip: string }> = {
  'auth.login': { label: 'Signed in', chip: 'chip-neutral' },
  'auth.login_failed': { label: 'Failed sign-in', chip: 'chip-moderate' },
  'user.create': { label: 'User added', chip: 'chip-accent' },
  'user.update': { label: 'User changed', chip: 'chip-accent' },
  'user.reset_password': { label: 'Password reset', chip: 'chip-accent' },
  'patient.assign': { label: 'Patient assigned', chip: 'chip-accent' },
  'patient.create': { label: 'Patient added', chip: 'chip-low' },
  'patient.update': { label: 'Patient edited', chip: 'chip-accent' },
  'patient.discharge': { label: 'Discharged', chip: 'chip-neutral' },
  'patient.readmit': { label: 'Readmitted', chip: 'chip-accent' },
  'patient.delete': { label: 'Patient deleted', chip: 'chip-critical' },
  'analysis.run': { label: 'Analysis', chip: 'chip-low' },
  'analysis.comment': { label: 'Comment', chip: 'chip-neutral' },
  'prediction.run': { label: 'Prediction', chip: 'chip-low' },
};

/** Admin only: who did what on the site, newest first. No clinical content. */
export function ActivityPage() {
  const [params, setParams] = useSearchParams();
  const page = Math.max(1, Number(params.get('page')) || 1);

  const query = useQuery({
    queryKey: ['activity', { page }],
    queryFn: async () => {
      const res = await api.get<{ data: ActivityEvent[]; meta: PaginationMeta }>('/activity', {
        params: { page, limit: PAGE_SIZE },
      });
      return res.data;
    },
    refetchInterval: 30_000,
  });

  const goTo = (next: number) => {
    const search = new URLSearchParams(params);
    if (next <= 1) search.delete('page');
    else search.set('page', String(next));
    setParams(search);
  };
  const meta = query.data?.meta;

  return (
    <div className="flex flex-col gap-[22px]">
      <header>
        <h1 className="page-title text-ink">Activity log</h1>
        <p className="mt-1.5 text-ink-secondary">
          Sign-ins, account changes and analyses run, newest first.
        </p>
      </header>

      <Card bodyClassName="p-0">
        {query.isLoading ? (
          <div className="p-5">
            <SkeletonRows rows={8} />
          </div>
        ) : query.error ? (
          <ErrorState message={apiErrorMessage(query.error)} onRetry={() => void query.refetch()} />
        ) : (query.data?.data.length ?? 0) === 0 ? (
          <EmptyState title="Nothing recorded yet" />
        ) : (
          <div className="w-full min-w-0 overflow-x-auto">
            <table className="w-full min-w-[720px] text-sm">
              <thead>
                <tr className="table-head">
                  <th>When</th>
                  <th>Who</th>
                  <th>Event</th>
                  <th>Details</th>
                </tr>
              </thead>
              <tbody>
                {query.data?.data.map((e) => {
                  const action = ACTION_LABEL[e.action];
                  return (
                    <tr key={e.id} className="border-t border-hairline hover:bg-softer">
                      <td className="whitespace-nowrap px-3.5 py-3 pl-5 text-ink-secondary">
                        <div>{shortDateTime(e.at)}</div>
                        <div className="text-xs text-ink-muted">{relativeTime(e.at)}</div>
                      </td>
                      <td className="px-3.5 py-3">
                        {e.actor ? (
                          <>
                            <div className="font-medium text-ink">{e.actor.name}</div>
                            <div className="text-xs capitalize text-ink-muted">{e.actor.role}</div>
                          </>
                        ) : (
                          <span className="text-ink-muted">Unknown user</span>
                        )}
                      </td>
                      <td className="px-3.5 py-3">
                        <span
                          className={cn(
                            'whitespace-nowrap font-semibold text-ink',
                            action.chip === 'chip-critical' && 'text-status-ink-critical',
                            action.chip === 'chip-moderate' && 'text-status-ink-warning',
                          )}
                        >
                          {action.label}
                        </span>
                      </td>
                      <td className="px-3.5 py-3 pr-5 text-ink-secondary">{e.summary}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      {meta && meta.totalPages > 1 && (
        <nav
          className="flex items-center justify-between text-xs text-ink-secondary"
          aria-label="Pages"
        >
          <span className="tnum">
            Page {meta.page} of {meta.totalPages} · {meta.total} events
          </span>
          <div className="flex gap-2">
            <Button size="sm" variant="ghost" disabled={page <= 1} onClick={() => goTo(page - 1)}>
              Newer
            </Button>
            <Button
              size="sm"
              variant="ghost"
              disabled={page >= meta.totalPages}
              onClick={() => goTo(page + 1)}
            >
              Older
            </Button>
          </div>
        </nav>
      )}
    </div>
  );
}
