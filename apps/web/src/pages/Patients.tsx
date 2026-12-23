import type { CreatedPatient, CreatePatientRequest, WardDashboard } from '@pneumovision/shared';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState, type FormEvent } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';

import { cn } from '../lib/cn.js';
import { apiErrorMessage, getData, postData } from '../lib/api.js';
import { relativeTime } from '../lib/format.js';
import { Icon } from '../components/icons.jsx';
import { ModalityBadges, RiskBadge } from '../components/risk.jsx';
import {
  Button,
  Card,
  EmptyState,
  ErrorState,
  Segmented,
  SkeletonRows,
} from '../components/ui.jsx';

type StayView = 'active' | 'discharged';

const VIEW_OPTIONS: { value: StayView; label: string }[] = [
  { value: 'active', label: 'Active' },
  { value: 'discharged', label: 'Discharged' },
];

/**
 * Every stay, as a roster rather than a triage board.
 *
 * Deliberately the same query key and fetcher as the ward dashboard
 * (`['dashboard', { ward: '' }]` → `/dashboard/ward`), so the two share a
 * cache entry and this page costs no extra request and no new endpoint. The
 * dashboard sorts by risk to answer "who needs me now?"; this one sorts by
 * patient id and adds search, to answer "where is this patient?".
 */
export function PatientsPage() {
  const [view, setView] = useState<StayView>('active');
  const [query, setQuery] = useState('');
  const [params, setParams] = useSearchParams();
  const adding = params.get('add') === '1';
  const setAdding = (open: boolean) => {
    const next = new URLSearchParams(params);
    if (open) next.set('add', '1');
    else next.delete('add');
    setParams(next);
  };

  const { data, isLoading, error, refetch } = useQuery({
    // Active shares its cache entry with the overview; discharged has its own.
    queryKey: view === 'active' ? ['dashboard', { ward: '' }] : ['dashboard', { ward: '', view }],
    queryFn: () =>
      getData<WardDashboard>(
        '/dashboard/ward',
        view === 'active' ? undefined : { status: 'discharged' },
      ),
    refetchInterval: 20_000,
  });

  const all = data?.rows ?? [];
  const needle = query.trim().toLowerCase();
  const rows = all
    .filter((r) =>
      needle === ''
        ? true
        : // Name or bed number, one box.
          (r.name ?? '').toLowerCase().includes(needle) ||
          r.bedLabel.toLowerCase().includes(needle),
    )
    .slice()
    .sort((a, b) => a.pseudoId.localeCompare(b.pseudoId));

  return (
    <div className="flex flex-col gap-[22px]">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="page-title text-ink">Patients</h1>
          <p className="mt-1.5 text-ink-secondary">
            Your {all.length} {view === 'discharged' ? 'discharged ' : ''}
            {all.length === 1 ? 'patient' : 'patients'}. Open one to see every analysis run on them,
            or to run a new one.
          </p>
        </div>
        {!adding && (
          <Button variant="primary" onClick={() => setAdding(true)}>
            <Icon name="plus" size={16} strokeWidth={2} />
            Add patient
          </Button>
        )}
      </header>

      {adding && <AddPatient onCancel={() => setAdding(false)} />}

      <Card bodyClassName="p-0">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-5 py-4">
          <Segmented
            value={view}
            onChange={setView}
            options={VIEW_OPTIONS}
            ariaLabel="Active or discharged patients"
          />
          <label className="field-input flex min-w-[280px] items-center gap-2 text-sm">
            <Icon name="search" size={16} className="flex-none text-ink-secondary" />
            <input
              type="search"
              aria-label="Search by name or bed number"
              placeholder="Search by name or bed number"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="w-full border-0 bg-transparent p-0 text-ink outline-none"
            />
          </label>
        </div>

        {isLoading ? (
          <div className="p-5">
            <SkeletonRows rows={8} />
          </div>
        ) : error ? (
          <ErrorState message={apiErrorMessage(error)} onRetry={() => void refetch()} />
        ) : rows.length === 0 ? (
          <EmptyState
            icon="○"
            title={
              all.length
                ? 'No patients match this search'
                : view === 'discharged'
                  ? 'No discharged patients'
                  : 'No patients yet'
            }
            description={
              all.length
                ? 'Try a different name or bed number.'
                : 'Add a patient, then run analyses on them from their page.'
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
                        {row.pseudoId}
                      </Link>
                      <div className="truncate text-sm text-ink">
                        {row.name ?? 'Name not recorded'}
                      </div>
                      <div className="text-xs text-ink-secondary">
                        Age {row.age} · Sex {row.sex} · Bed {row.bedLabel}
                      </div>
                    </div>
                    <Link
                      to={`/analyze/new?stayId=${row.stayId}`}
                      className="tap whitespace-nowrap text-xs font-semibold text-accent-ink hover:underline"
                    >
                      New analysis
                    </Link>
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
                      <dd className="mt-1">
                        <RiskBadge probability={row.pneumonia} />
                      </dd>
                    </div>
                  </dl>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <ModalityBadges availability={row.availability} />
                    <span className="text-xs text-ink-muted">
                      {row.lastScoredAt ? relativeTime(row.lastScoredAt) : 'No analyses yet'}
                    </span>
                  </div>
                </li>
              ))}
            </ul>
            <div className="hidden w-full min-w-0 overflow-x-auto md:block">
              <table className="w-full min-w-[860px] text-sm">
                <thead>
                  <tr className="table-head">
                    {[
                      'Patient',
                      'Name',
                      'Age',
                      'Sex',
                      'Bed',
                      'Mortality',
                      'Pneumonia',
                      'Sources',
                      'Last scored',
                      '',
                    ].map((heading, i) => (
                      <th
                        key={heading || `spacer-${i}`}
                        className={cn(
                          heading !== 'Patient' && 'max-[1479px]:!px-2',
                          heading === 'Last scored' && 'max-[1479px]:hidden',
                          heading === 'Patient' && '!pl-5',
                        )}
                      >
                        {heading}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row) => (
                    <tr key={row.stayId} className="border-t border-hairline hover:bg-softer">
                      <td className="whitespace-nowrap px-2 py-3 pl-5 min-[1480px]:pr-3.5">
                        <Link
                          to={`/stays/${row.stayId}`}
                          className="font-semibold text-ink hover:underline"
                        >
                          {row.pseudoId}
                        </Link>
                      </td>
                      <td className="whitespace-nowrap px-2 py-3 min-[1480px]:px-3.5 text-ink">
                        {row.name ?? <span className="text-ink-muted">Not recorded</span>}
                      </td>
                      <td className="tnum px-2 py-3 min-[1480px]:px-3.5 text-ink-secondary">
                        {row.age}
                      </td>
                      <td className="px-2 py-3 min-[1480px]:px-3.5 text-ink-secondary">
                        {row.sex}
                      </td>
                      <td className="whitespace-nowrap px-2 py-3 min-[1480px]:px-3.5 text-ink-secondary">
                        {row.bedLabel}
                      </td>
                      <td className="px-2 py-3 min-[1480px]:px-3.5">
                        <RiskBadge probability={row.mortality} />
                      </td>
                      <td className="px-2 py-3 min-[1480px]:px-3.5">
                        <RiskBadge probability={row.pneumonia} />
                      </td>
                      <td className="px-2 py-3 min-[1480px]:px-3.5">
                        <ModalityBadges availability={row.availability} />
                      </td>
                      <td className="whitespace-nowrap px-2 py-3 min-[1480px]:px-3.5 max-[1479px]:hidden text-xs text-ink-secondary">
                        {row.lastScoredAt ? relativeTime(row.lastScoredAt) : 'No analyses yet'}
                      </td>
                      <td className="whitespace-nowrap px-2 py-3 pr-5 min-[1480px]:pl-3.5 text-right">
                        <Link
                          to={`/analyze/new?stayId=${row.stayId}`}
                          className="text-xs font-semibold text-accent-ink hover:underline"
                        >
                          New analysis
                        </Link>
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

/** Admits a patient under the signed-in doctor, then opens their page. */
function AddPatient({ onCancel }: { onCancel: () => void }) {
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [name, setName] = useState('');
  const [age, setAge] = useState('');
  const [sex, setSex] = useState<'M' | 'F' | ''>('');
  const [bed, setBed] = useState('');
  const create = useMutation({
    mutationFn: (body: CreatePatientRequest) => postData<CreatedPatient>('/patients', body),
    onSuccess: (data) => {
      void queryClient.invalidateQueries({ queryKey: ['dashboard'] });
      void navigate(`/stays/${data.stayId}`);
    },
  });
  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (sex === '') return;
    create.mutate({ name: name.trim(), age: Number(age), sex, bedLabel: bed.trim() });
  };
  const label = 'flex flex-col gap-1.5 text-[13px] font-semibold text-ink';
  return (
    <Card title="Add patient" subtitle="A patient ID is generated alongside the name you enter.">
      <form
        onSubmit={onSubmit}
        className="grid items-end gap-3.5 sm:grid-cols-2 lg:grid-cols-[minmax(0,1fr)_110px_130px_140px_auto]"
      >
        <label className={label}>
          Name
          <input
            required
            maxLength={80}
            autoComplete="off"
            value={name}
            onChange={(e) => setName(e.target.value)}
            className="field-input w-full font-normal"
          />
        </label>
        <label className={label}>
          Age
          <input
            required
            type="number"
            min={0}
            max={120}
            value={age}
            onChange={(e) => setAge(e.target.value)}
            className="field-input w-full font-normal"
          />
        </label>
        <label className={label}>
          Sex
          <select
            required
            value={sex}
            onChange={(e) => setSex(e.target.value as 'M' | 'F' | '')}
            className="field-input w-full font-normal"
          >
            <option value="" disabled>
              Choose
            </option>
            <option value="F">Female</option>
            <option value="M">Male</option>
          </select>
        </label>
        <label className={label}>
          Bed
          <input
            required
            maxLength={20}
            placeholder="12"
            value={bed}
            onChange={(e) => setBed(e.target.value)}
            className="field-input w-full font-normal"
          />
        </label>
        <div className="flex gap-2">
          <Button type="submit" variant="primary" disabled={create.isPending} className="h-[44px]">
            {create.isPending ? 'Adding…' : 'Add patient'}
          </Button>
          <Button type="button" variant="ghost" onClick={onCancel} className="h-[44px]">
            Cancel
          </Button>
        </div>
      </form>
      {create.error && (
        <p role="alert" className="note-critical mt-3 px-3 py-2 text-xs">
          {apiErrorMessage(create.error)}
        </p>
      )}
    </Card>
  );
}
