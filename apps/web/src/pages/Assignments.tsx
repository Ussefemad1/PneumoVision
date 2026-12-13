import type { StayAssignment, UserAccount } from '@pneumovision/shared';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState } from 'react';

import { apiErrorMessage, getData, patchData, postData } from '../lib/api.js';
import {
  Button,
  Card,
  EmptyState,
  ErrorState,
  Segmented,
  SkeletonRows,
} from '../components/ui.jsx';

/**
 * Admin only: which doctor each ward patient belongs to. A doctor sees only
 * their own patients. Only pseudonymous ids, ward and bed appear here — no
 * clinical data. Patients a doctor creates through New analysis are always
 * theirs and are not listed.
 */
export function AssignmentsPage() {
  const queryClient = useQueryClient();
  const [filter, setFilter] = useState<'all' | 'unassigned'>('all');
  const [error, setError] = useState<string | null>(null);

  const assignments = useQuery({
    queryKey: ['assignments'],
    queryFn: () => getData<StayAssignment[]>('/assignments'),
  });
  const users = useQuery({ queryKey: ['users'], queryFn: () => getData<UserAccount[]>('/users') });
  const doctors = (users.data ?? []).filter((u) => u.role === 'doctor' && u.isActive);

  const onSaved = (data: StayAssignment[]) => {
    setError(null);
    queryClient.setQueryData(['assignments'], data);
  };
  const assign = useMutation({
    mutationFn: (vars: { stayId: string; doctorId: string | null }) =>
      patchData<StayAssignment[]>(`/assignments/${vars.stayId}`, { doctorId: vars.doctorId }),
    onSuccess: onSaved,
    onError: (err) => setError(apiErrorMessage(err)),
  });
  const spread = useMutation({
    mutationFn: () => postData<StayAssignment[]>('/assignments/distribute'),
    onSuccess: onSaved,
    onError: (err) => setError(apiErrorMessage(err)),
  });

  const all = assignments.data ?? [];
  const rows = filter === 'unassigned' ? all.filter((a) => a.doctor === null) : all;
  const unassigned = all.filter((a) => a.doctor === null).length;
  const perDoctor = doctors.map((d) => ({
    ...d,
    count: all.filter((a) => a.doctor?.id === d.id).length,
  }));

  return (
    <div className="flex flex-col gap-[22px]">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-[28px] font-bold tracking-[-0.02em] text-ink">Assign patients</h1>
          <p className="mt-1.5 text-ink-secondary">
            Each doctor sees only the patients assigned to them.
          </p>
        </div>
        <Button
          variant="primary"
          disabled={spread.isPending || doctors.length === 0 || all.length === 0}
          onClick={() => {
            if (
              window.confirm(
                `Spread all ${all.length} ward patients evenly across ${doctors.length} doctors? This replaces the current assignments.`,
              )
            )
              spread.mutate();
          }}
        >
          Spread evenly across doctors
        </Button>
      </header>

      {perDoctor.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {perDoctor.map((d) => (
            <span key={d.id} className="badge-on tnum">
              {d.name} · {d.count}
            </span>
          ))}
          {unassigned > 0 && <span className="badge-off tnum">Unassigned · {unassigned}</span>}
        </div>
      )}

      {error && (
        <p role="alert" className="note-critical px-3 py-2 text-xs">
          {error}
        </p>
      )}

      <Card bodyClassName="p-0">
        <div className="flex flex-wrap items-center gap-3 border-b border-hairline px-5 py-4">
          <Segmented
            value={filter}
            onChange={setFilter}
            options={[
              { value: 'all', label: 'All' },
              { value: 'unassigned', label: 'Unassigned' },
            ]}
            ariaLabel="Filter patients"
          />
        </div>
        {assignments.isLoading ? (
          <div className="p-5">
            <SkeletonRows rows={6} />
          </div>
        ) : assignments.error ? (
          <ErrorState
            message={apiErrorMessage(assignments.error)}
            onRetry={() => void assignments.refetch()}
          />
        ) : rows.length === 0 ? (
          <EmptyState
            title={filter === 'unassigned' ? 'Every patient has a doctor' : 'No ward patients'}
          />
        ) : (
          <div className="w-full min-w-0 overflow-x-auto">
            <table className="w-full min-w-[640px] text-sm">
              <thead>
                <tr className="table-head">
                  <th>Patient</th>
                  <th>Ward / bed</th>
                  <th>Status</th>
                  <th>Doctor</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((a) => (
                  <tr key={a.stayId} className="border-t border-hairline hover:bg-softer">
                    <td className="px-3.5 py-3 pl-5 font-semibold text-ink">{a.pseudoId}</td>
                    <td className="px-3.5 py-3 text-ink-secondary">
                      {a.ward}
                      <span className="text-ink-muted"> · {a.bedLabel}</span>
                    </td>
                    <td className="px-3.5 py-3 capitalize text-ink-secondary">{a.status}</td>
                    <td className="px-3.5 py-3 pr-5">
                      <select
                        aria-label={`Doctor for ${a.pseudoId}`}
                        value={a.doctor?.id ?? ''}
                        disabled={assign.isPending}
                        onChange={(e) =>
                          assign.mutate({ stayId: a.stayId, doctorId: e.target.value || null })
                        }
                        className="field-input h-9 w-full max-w-[260px]"
                      >
                        <option value="">Unassigned</option>
                        {a.doctor && !doctors.some((d) => d.id === a.doctor!.id) && (
                          <option value={a.doctor.id}>{a.doctor.name} (inactive)</option>
                        )}
                        {doctors.map((d) => (
                          <option key={d.id} value={d.id}>
                            {d.name}
                          </option>
                        ))}
                      </select>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}
