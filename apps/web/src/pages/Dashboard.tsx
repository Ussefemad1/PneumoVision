import type { WardDashboard } from '@pneumovision/shared';
import { useQuery } from '@tanstack/react-query';
import { useState } from 'react';
import { Link } from 'react-router-dom';

import { apiErrorMessage, getData } from '../lib/api.js';
import { cn } from '../lib/cn.js';
import { percent, shortDateTime } from '../lib/format.js';

import { DotLungs } from '../components/DotLungs.jsx';
import { ModalityBadges, RiskBadge } from '../components/risk.jsx';
import { Card, EmptyState, ErrorState, Kpi, SkeletonRows } from '../components/ui.jsx';

/**
 * P4: ward dashboard, every active stay, highest risk first.
 *
 * This is the landing page, so it has to answer "who needs me now?" in one
 * glance: risk, what evidence exists, and when it was last scored.
 *
 * Every KPI is derived from the rows this page already loads. None of them
 * costs a request; if a number needed one, the card would not be here.
 */
export function DashboardPage() {
  const [minRisk, setMinRisk] = useState<number>(0);

  // Same key as the Patients page and the patient picker: one cache entry.
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['dashboard', { ward: '' }],
    queryFn: () => getData<WardDashboard>('/dashboard/ward'),
    refetchInterval: 20_000,
  });

  const all = data?.rows ?? [];
  const rows = all.filter((r) => (r.mortality ?? 0) >= minRisk);

  const atRisk = all.filter((r) => (r.mortality ?? 0) >= 0.5 || (r.pneumonia ?? 0) >= 0.5).length;
  const complete = all.filter(
    (r) => r.availability.ehr && r.availability.cxr && r.availability.notes,
  ).length;

  return (
    <div className="flex flex-col gap-[22px]">
      <header className="film-band">
        <DotLungs fit="cover" duration={1500} className="film-lungs" />
        <h1 className="page-title">Dashboard</h1>
        <p className="mt-1.5">
          Every active stay, highest risk first. Scores refresh automatically.
        </p>

        {!isLoading && !error && all.length > 0 && (
          <div className="mt-8 flex flex-wrap gap-x-8 gap-y-6 min-[900px]:gap-x-14">
            <Kpi label="Patients monitored" value={all.length} hint="Active stays" />
            <Kpi label="At risk" value={atRisk} hint="Either task at 50% or above" />
            <Kpi
              label="Complete inputs"
              value={`${complete} of ${all.length}`}
              hint="All three inputs present"
            />
          </div>
        )}
      </header>

      <Card bodyClassName="p-0">
        <div className="flex flex-wrap items-center justify-end gap-3 border-b border-hairline px-5 py-4">
          <select
            value={minRisk}
            onChange={(e) => setMinRisk(Number(e.target.value))}
            aria-label="Filter by minimum risk"
            className="field-input"
          >
            <option value={0}>Any risk</option>
            <option value={0.25}>Moderate and above</option>
            <option value={0.5}>High and above</option>
            <option value={0.7}>Critical only</option>
          </select>
        </div>

        {isLoading ? (
          <div className="p-5">
            <SkeletonRows rows={8} />
          </div>
        ) : error ? (
          <ErrorState message={apiErrorMessage(error)} onRetry={() => void refetch()} />
        ) : rows.length === 0 ? (
          <EmptyState
            icon="◎"
            title={all.length ? 'No stays match these filters' : 'No patients yet'}
            description={
              all.length
                ? undefined
                : 'Add a patient from the Patients page, then run an analysis on them.'
            }
          />
        ) : (
          <>
            {/* Phones: one card per patient instead of a sideways-scrolling table. */}
            <ul className="divide-y divide-hairline md:hidden" aria-label="Patients">
              {rows.map((row) => (
                <li key={row.stayId} className="flex flex-col gap-2.5 px-4 py-3.5">
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <Link
                        to={`/stays/${row.stayId}`}
                        className="font-semibold text-ink hover:underline"
                      >
                        {row.name ?? row.pseudoId}
                      </Link>
                      <div className="truncate text-xs text-ink-secondary">
                        {row.name ? `${row.pseudoId} · ` : ''}
                        {row.age}y · {row.sex} · bed {row.bedLabel}
                      </div>
                    </div>
                    <span className="whitespace-nowrap text-xs text-ink-muted">
                      {row.lastScoredAt ? shortDateTime(row.lastScoredAt) : 'Not scored yet'}
                    </span>
                  </div>
                  <dl className="grid grid-cols-2 gap-2 text-xs">
                    <div>
                      <dt className="eyebrow">Mortality</dt>
                      <dd className="mt-1">
                        <RiskBadge probability={row.mortality} />
                      </dd>
                    </div>
                    <div>
                      <dt className="eyebrow">Pneumonia</dt>
                      <dd className="tnum mt-1 text-sm font-medium text-ink">
                        {percent(row.pneumonia)}
                      </dd>
                    </div>
                  </dl>
                  <ModalityBadges availability={row.availability} />
                </li>
              ))}
            </ul>
            <div className="hidden w-full min-w-0 overflow-x-auto md:block">
              <table className="w-full min-w-[760px] text-sm">
                <thead>
                  <tr className="table-head">
                    {['Patient', 'Bed', 'Mortality', 'Pneumonia', 'Inputs', 'Last scored'].map(
                      (heading) => (
                        <th key={heading}>{heading}</th>
                      ),
                    )}
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row) => (
                    <tr key={row.stayId} className="border-t border-hairline hover:bg-softer">
                      <td className="px-3.5 py-3 pl-5">
                        <Link
                          to={`/stays/${row.stayId}`}
                          className="font-semibold text-ink hover:underline"
                        >
                          {row.name ?? row.pseudoId}
                        </Link>
                        <div className="text-xs text-ink-secondary">
                          {row.name ? `${row.pseudoId} · ` : ''}
                          {row.age}y · {row.sex}
                        </div>
                      </td>
                      <td className="px-3.5 py-3 text-ink-secondary">{row.bedLabel}</td>
                      <td className="px-3.5 py-3">
                        <RiskBadge probability={row.mortality} />
                      </td>
                      <td
                        className={cn(
                          'tnum px-3.5 py-3',
                          row.pneumonia === null ? 'text-ink-muted' : 'font-medium text-ink',
                        )}
                      >
                        {percent(row.pneumonia)}
                      </td>
                      <td className="px-3.5 py-3">
                        <ModalityBadges availability={row.availability} />
                      </td>
                      <td className="whitespace-nowrap px-3.5 py-3 pr-5 text-xs text-ink-secondary">
                        {row.lastScoredAt ? shortDateTime(row.lastScoredAt) : 'Not scored yet'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </Card>
    </div>
  );
}
