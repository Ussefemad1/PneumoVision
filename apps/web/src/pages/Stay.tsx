import type {
  Image,
  Note,
  Prediction,
  RiskTrajectory,
  StayDetail,
  UpdatePatientRequest,
  VitalsPoint,
} from '@pneumovision/shared';
import { ANALYSIS_COMMENT_MAX, EHR_CONTINUOUS_VARIABLES } from '@pneumovision/shared';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { type FormEvent, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom';

import { apiErrorMessage, deleteData, getData, patchData } from '../lib/api.js';
import { cn } from '../lib/cn.js';
import { shortDateTime } from '../lib/format.js';
import { getSocket } from '../lib/socket.js';
import {
  ConfidenceHeatmapOverlay,
  ConfidenceScaleLegend,
  EhrConfidenceBand,
  RiskTrajectoryChart,
} from '../components/charts.jsx';
import { NoteReader } from '../components/NoteReader.jsx';
import { mapIsReal, SimulatedTag } from '../features/report/Explainability.jsx';
import { ModalityBadges, RiskBadge, RiskGauge } from '../components/risk.jsx';
import {
  Button,
  Card,
  EmptyState,
  ErrorState,
  Field,
  Skeleton,
  SkeletonRows,
} from '../components/ui.jsx';

const TABS = ['overview', 'vitals', 'imaging', 'notes', 'predictions'] as const;
type Tab = (typeof TABS)[number];

export function StayPage() {
  const { stayId = '' } = useParams();
  const [params, setParams] = useSearchParams();
  const tab: Tab = TABS.find((t) => t === params.get('tab')) ?? 'overview';
  const queryClient = useQueryClient();

  const stayQuery = useQuery({
    queryKey: ['stay', stayId],
    queryFn: () => getData<StayDetail>(`/stays/${stayId}`),
    enabled: Boolean(stayId),
  });

  // Live updates for this patient: join the room, refresh on any prediction.
  useEffect(() => {
    if (!stayId) return;
    const socket = getSocket();
    socket.emit('subscribe:stay', stayId);
    const onDone = () => {
      void queryClient.invalidateQueries({ queryKey: ['stay', stayId] });
      void queryClient.invalidateQueries({ queryKey: ['trajectory', stayId] });
      void queryClient.invalidateQueries({ queryKey: ['predictions', stayId] });
    };
    socket.on('prediction:done', onDone);
    return () => {
      socket.emit('unsubscribe:stay', stayId);
      socket.off('prediction:done', onDone);
    };
  }, [stayId, queryClient]);

  if (stayQuery.isLoading) {
    return (
      <div className="flex flex-col gap-[22px]">
        <Skeleton className="h-24 w-full" />
        <Skeleton className="h-64 w-full" />
      </div>
    );
  }

  if (stayQuery.error || !stayQuery.data) {
    return (
      <ErrorState
        message={apiErrorMessage(stayQuery.error)}
        onRetry={() => void stayQuery.refetch()}
      />
    );
  }

  const stay = stayQuery.data;

  return (
    <div className="flex flex-col gap-[22px]">
      <StayHeader stay={stay} />

      <StayTabs tab={tab} onTab={(item) => setParams(item === 'overview' ? {} : { tab: item })} />

      <div key={tab} className="tab-panel">
        {tab === 'overview' && <OverviewTab stay={stay} />}
        {tab === 'vitals' && <VitalsTab stayId={stayId} />}
        {tab === 'imaging' && <ImagingTab stayId={stayId} />}
        {tab === 'notes' && <NotesTab stayId={stayId} />}
        {tab === 'predictions' && <PredictionsTab stayId={stayId} />}
      </div>
    </div>
  );
}

/** The tab row. One underline slides to the open tab instead of jumping. */
function StayTabs({ tab, onTab }: { tab: Tab; onTab: (tab: Tab) => void }) {
  const row = useRef<HTMLElement>(null);
  const [line, setLine] = useState({ left: 0, top: 0, width: 0 });
  useLayoutEffect(() => {
    const place = () => {
      const el = row.current?.querySelector<HTMLElement>('[aria-selected="true"]');
      if (el)
        setLine({
          left: el.offsetLeft,
          top: el.offsetTop + el.offsetHeight,
          width: el.offsetWidth,
        });
    };
    place();
    void document.fonts?.ready.then(place);
    window.addEventListener('resize', place);
    return () => window.removeEventListener('resize', place);
  }, [tab]);

  return (
    <nav
      ref={row}
      className="relative flex flex-wrap gap-1 border-b border-hairline"
      role="tablist"
    >
      {TABS.map((item) => (
        <button
          key={item}
          role="tab"
          aria-selected={tab === item}
          onClick={() => onTab(item)}
          className={cn(
            'h-[46px] px-3.5 capitalize transition',
            tab === item ? 'font-bold text-ink' : 'text-ink-secondary hover:text-ink',
          )}
        >
          {item === 'predictions' ? 'Analyses' : item}
        </button>
      ))}
      <span
        aria-hidden="true"
        className="tab-line"
        style={{ top: line.top, transform: `translateX(${line.left}px) scaleX(${line.width})` }}
      />
    </nav>
  );
}

function StayHeader({ stay }: { stay: StayDetail }) {
  const queryClient = useQueryClient();
  const [editing, setEditing] = useState(false);
  // An Analyze run is stored as a stay with a placeholder ward and bed; show
  // it as an analysis, not as an admission.
  const adhoc = stay.status === 'adhoc';
  const discharged = stay.status === 'discharged';
  const demographics = stay.patient.demographics
    ? `${stay.patient.demographics.age}y · ${stay.patient.demographics.sex} · `
    : '';

  const refresh = () => {
    void queryClient.invalidateQueries({ queryKey: ['stay', stay.id] });
    void queryClient.invalidateQueries({ queryKey: ['dashboard'] });
  };
  const setStatus = useMutation({
    mutationFn: (status: 'active') => patchData(`/stays/${stay.id}/status`, { status }),
    onSuccess: refresh,
  });

  return (
    <Card>
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="page-title text-ink">{stay.patient.pseudoId}</h1>
            <span className="text-sm capitalize text-ink-secondary">
              {adhoc ? 'Analysis' : stay.status}
            </span>
          </div>
          {stay.patient.name && (
            <p className="mt-0.5 text-[15px] font-medium text-ink">{stay.patient.name}</p>
          )}
          {!adhoc && (
            <p className="mt-0.5 text-sm text-ink-muted">
              {demographics}bed {stay.bedLabel}
            </p>
          )}
        </div>

        <div className="order-last flex flex-wrap items-center gap-2 min-[900px]:order-none">
          {!adhoc && !editing && <Button onClick={() => setEditing(true)}>Edit patient</Button>}
          {!adhoc && discharged && (
            <Button disabled={setStatus.isPending} onClick={() => setStatus.mutate('active')}>
              Readmit
            </Button>
          )}
          <Link
            to={`/analyze/new?stayId=${stay.id}`}
            className="press inline-flex h-11 items-center gap-2 rounded-control bg-accent px-4 text-sm font-semibold text-accent-on transition hover:brightness-110"
          >
            New analysis for this patient
          </Link>
        </div>

        {setStatus.error && (
          <p role="alert" className="note-critical w-full px-3 py-2 text-xs">
            {apiErrorMessage(setStatus.error)}
          </p>
        )}

        {editing && (
          <EditPatientForm
            stay={stay}
            onDone={() => {
              setEditing(false);
              refresh();
            }}
            onCancel={() => setEditing(false)}
          />
        )}

        <dl className="flex w-full flex-wrap items-start gap-6">
          <Field label={adhoc ? 'Created' : 'Admitted'}>{shortDateTime(stay.admittedAt)}</Field>
          {stay.dischargedAt && (
            <Field label="Discharged">{shortDateTime(stay.dischargedAt)}</Field>
          )}
          <div>
            <dt className="eyebrow">Inputs</dt>
            <dd className="mt-1">
              <ModalityBadges availability={stay.availability} />
            </dd>
          </div>
        </dl>
      </div>
    </Card>
  );
}

/**
 * Correct name, age, sex or bed (only changed fields are sent), or delete the
 * patient for good after a confirmation.
 */
function EditPatientForm({
  stay,
  onDone,
  onCancel,
}: {
  stay: StayDetail;
  onDone: () => void;
  onCancel: () => void;
}) {
  const [name, setName] = useState(stay.patient.name ?? '');
  const [age, setAge] = useState(
    stay.patient.demographics ? String(stay.patient.demographics.age) : '',
  );
  const [sex, setSex] = useState<'M' | 'F' | ''>(stay.patient.demographics?.sex ?? '');
  const [bed, setBed] = useState(stay.bedLabel);

  const save = useMutation({
    mutationFn: (body: UpdatePatientRequest) => patchData(`/stays/${stay.id}/patient`, body),
    onSuccess: onDone,
  });

  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const [confirmingDelete, setConfirmingDelete] = useState(false);
  const remove = useMutation({
    mutationFn: () => deleteData(`/stays/${stay.id}`),
    onSuccess: () => {
      queryClient.removeQueries({ queryKey: ['stay', stay.id] });
      void queryClient.invalidateQueries();
      void navigate('/patients', { replace: true });
    },
  });
  const who = stay.patient.name ?? stay.patient.pseudoId;

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    const body: UpdatePatientRequest = {};
    if (name.trim() && name.trim() !== (stay.patient.name ?? '')) body.name = name.trim();
    if (age !== '' && Number(age) !== stay.patient.demographics?.age) body.age = Number(age);
    if (sex !== '' && sex !== stay.patient.demographics?.sex) body.sex = sex;
    if (bed.trim() && bed.trim() !== stay.bedLabel) body.bedLabel = bed.trim();
    if (Object.keys(body).length === 0) {
      onCancel();
      return;
    }
    // Age and sex are stored together: send both if either changed.
    if ((body.age !== undefined || body.sex !== undefined) && age !== '' && sex !== '') {
      body.age = Number(age);
      body.sex = sex;
    }
    save.mutate(body);
  };

  const label = 'flex flex-col gap-1.5 text-[13px] font-semibold text-ink';
  return (
    <form
      onSubmit={onSubmit}
      aria-label="Edit patient"
      className="grid w-full items-end gap-3.5 rounded-xl bg-surface-2 p-4 sm:grid-cols-2 lg:grid-cols-[minmax(0,1fr)_110px_130px_140px_auto]"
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
          value={bed}
          onChange={(e) => setBed(e.target.value)}
          className="field-input w-full font-normal"
        />
      </label>
      <div className="flex gap-2">
        <Button type="submit" variant="primary" disabled={save.isPending} className="h-[44px]">
          {save.isPending ? 'Saving…' : 'Save'}
        </Button>
        <Button type="button" variant="ghost" onClick={onCancel} className="h-[44px]">
          Cancel
        </Button>
        {!confirmingDelete && (
          <Button
            type="button"
            variant="danger"
            onClick={() => setConfirmingDelete(true)}
            className="h-[44px]"
          >
            Delete patient
          </Button>
        )}
      </div>
      {confirmingDelete && (
        <div
          role="alertdialog"
          aria-label="Confirm delete"
          className="note-critical flex flex-wrap items-center gap-3 px-3 py-2.5 text-sm sm:col-span-full"
        >
          <span className="flex-1">
            <span aria-hidden="true">⚠ </span>
            Delete <strong>{who}</strong> and all their data and analyses? This cannot be undone.
          </span>
          <Button
            type="button"
            variant="danger"
            disabled={remove.isPending}
            onClick={() => remove.mutate()}
          >
            {remove.isPending ? 'Deleting…' : 'Yes, delete'}
          </Button>
          <Button type="button" variant="ghost" onClick={() => setConfirmingDelete(false)}>
            Keep patient
          </Button>
        </div>
      )}
      {(save.error ?? remove.error) && (
        <p role="alert" className="note-critical px-3 py-2 text-xs sm:col-span-full">
          {apiErrorMessage(save.error ?? remove.error)}
        </p>
      )}
    </form>
  );
}

// ── Overview ────────────────────────────────────────────────────────────────

function OverviewTab({ stay }: { stay: StayDetail }) {
  const mortalityTrajectory = useQuery({
    queryKey: ['trajectory', stay.id, 'mortality'],
    queryFn: () =>
      getData<RiskTrajectory>(`/stays/${stay.id}/risk-trajectory`, { task: 'mortality' }),
  });
  const pneumoniaTrajectory = useQuery({
    queryKey: ['trajectory', stay.id, 'pneumonia'],
    queryFn: () =>
      getData<RiskTrajectory>(`/stays/${stay.id}/risk-trajectory`, { task: 'pneumonia' }),
  });

  return (
    <div className="grid gap-4 lg:grid-cols-[320px_1fr]">
      <div className="flex flex-col gap-4">
        <div className="flex flex-col gap-6">
          <Card bodyClassName="p-4">
            <RiskGauge
              probability={stay.latestPredictions.mortality ?? null}
              label="Mortality"
              sublabel="48-hour"
            />
          </Card>
          <Card bodyClassName="p-4">
            <RiskGauge
              probability={stay.latestPredictions.pneumonia ?? null}
              label="Pneumonia"
              sublabel="first 48 h"
            />
          </Card>
        </div>
      </div>

      <Card title="Risk trajectory">
        {mortalityTrajectory.isLoading || pneumoniaTrajectory.isLoading ? (
          <Skeleton className="h-60 w-full" />
        ) : (mortalityTrajectory.data?.points.length ?? 0) +
            (pneumoniaTrajectory.data?.points.length ?? 0) ===
          0 ? (
          <EmptyState icon="◠" title="No predictions yet" />
        ) : (
          <>
            <RiskTrajectoryChart
              mortality={mortalityTrajectory.data?.points ?? []}
              pneumonia={pneumoniaTrajectory.data?.points ?? []}
              events={mortalityTrajectory.data?.events ?? []}
              threshold={mortalityTrajectory.data?.threshold}
            />
            <p className="mt-2 text-xs text-ink-muted">
              <span aria-hidden="true">▣</span> radiograph · <span aria-hidden="true">▤</span> note
            </p>
          </>
        )}
      </Card>
    </div>
  );
}

// ── Vitals ──────────────────────────────────────────────────────────────────

/** F7: the 17 variables, grouped the way a clinician scans them. */
const VITALS_GROUPS: { title: string; variables: string[] }[] = [
  {
    title: 'Haemodynamics',
    variables: [
      'Heart Rate',
      'Systolic blood pressure',
      'Diastolic blood pressure',
      'Mean blood pressure',
      'Capillary refill rate',
    ],
  },
  {
    title: 'Respiratory',
    variables: ['Respiratory rate', 'Oxygen saturation', 'Fraction inspired oxygen', 'pH'],
  },
  {
    title: 'Neurological (GCS)',
    variables: [
      'Glascow coma scale total',
      'Glascow coma scale eye opening',
      'Glascow coma scale motor response',
      'Glascow coma scale verbal response',
    ],
  },
  { title: 'Other', variables: ['Temperature', 'Glucose', 'Weight', 'Height'] },
];

function VitalsTab({ stayId }: { stayId: string }) {
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['vitals', stayId],
    queryFn: () => getData<VitalsPoint[]>(`/stays/${stayId}/vitals`),
  });

  // The confidence band comes from the most recent completed prediction.
  const { data: predictions } = useQuery({
    queryKey: ['predictions', stayId],
    queryFn: () => getData<Prediction[]>(`/stays/${stayId}/predictions`),
  });
  const latest = predictions?.find((p) => p.status === 'done' && p.result);
  const confidence = latest?.result?.confidence;

  if (isLoading) return <SkeletonRows rows={6} />;
  if (error) return <ErrorState message={apiErrorMessage(error)} onRetry={() => void refetch()} />;
  if (!data || data.length === 0) {
    return (
      <Card>
        <EmptyState icon="▤" title="No vitals recorded" />
      </Card>
    );
  }

  // Show the most recent 48 hours — the window the model actually sees.
  const window = data.slice(-48);

  return (
    <div className="flex flex-col gap-[22px]">
      {confidence?.ehrTimesteps && (
        <Card
          title="Per-hour EHR confidence"
          actions={
            <span className="flex items-center gap-2">
              {latest?.result && !mapIsReal(latest.result, 'ehr') && <SimulatedTag />}
              <ConfidenceScaleLegend />
            </span>
          }
        >
          <EhrConfidenceBand values={confidence.ehrTimesteps} theta={confidence.theta} />
        </Card>
      )}

      {VITALS_GROUPS.map((group) => (
        <Card key={group.title} title={group.title} bodyClassName="p-0">
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="table-head">
                  <th className="sticky left-0">Variable</th>
                  {window.map((point) => (
                    <th key={point.ts} className="px-2 py-2 text-center font-normal">
                      {new Date(point.ts).getHours()}h
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {group.variables.map((variable) => (
                  <tr key={variable} className="border-b border-hairline last:border-0">
                    <th
                      scope="row"
                      className="sticky left-0 whitespace-nowrap bg-surface-1 px-3 py-1.5 text-left text-xs font-medium text-ink-secondary"
                    >
                      {variable}
                      {!EHR_CONTINUOUS_VARIABLES.includes(variable as never) && (
                        <span className="ml-1 text-xs text-ink-muted">(cat)</span>
                      )}
                    </th>
                    {window.map((point) => {
                      const value = point.values[variable as keyof typeof point.values];
                      // A gap is a gap: never interpolated in the UI (F7).
                      return (
                        <td
                          key={point.ts}
                          className={cn(
                            'tnum px-2 py-1.5 text-center text-xs',
                            value === null || value === undefined ? 'text-ink-muted' : 'text-ink',
                          )}
                          title={value === null || value === undefined ? 'Not charted' : undefined}
                        >
                          {value === null || value === undefined
                            ? '·'
                            : typeof value === 'number'
                              ? value
                              : String(value).slice(0, 6)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      ))}
    </div>
  );
}

// ── Imaging ─────────────────────────────────────────────────────────────────

function ImagingTab({ stayId }: { stayId: string }) {
  const [overlay, setOverlay] = useState(0.55);
  const [selected, setSelected] = useState(0);

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['images', stayId],
    queryFn: () => getData<Image[]>(`/stays/${stayId}/images`),
  });
  const { data: predictions } = useQuery({
    queryKey: ['predictions', stayId],
    queryFn: () => getData<Prediction[]>(`/stays/${stayId}/predictions`),
  });

  const gridResult = predictions?.find(
    (p) => p.status === 'done' && p.result?.confidence.cxrPatchGrid,
  )?.result;
  const grid = gridResult?.confidence;

  if (isLoading) return <SkeletonRows rows={3} />;
  if (error) return <ErrorState message={apiErrorMessage(error)} onRetry={() => void refetch()} />;
  if (!data || data.length === 0) {
    return (
      <Card>
        <EmptyState icon="▣" title="No radiographs for this stay" />
      </Card>
    );
  }

  const image = data[Math.min(selected, data.length - 1)]!;

  return (
    <div className="grid gap-4 lg:grid-cols-[1fr_280px]">
      <Card
        title="Chest radiograph"
        subtitle={`${image.view} · ${shortDateTime(image.takenAt)}`}
        actions={
          grid?.cxrPatchGrid ? (
            <span className="flex items-center gap-2">
              {gridResult && !mapIsReal(gridResult, 'cxr') && <SimulatedTag />}
              <ConfidenceScaleLegend />
            </span>
          ) : undefined
        }
      >
        <div className="relative mx-auto aspect-square w-full max-w-xl overflow-hidden rounded-lg bg-black">
          <img
            src={image.url}
            alt={`Synthetic chest radiograph, ${image.view} view`}
            className="h-full w-full object-contain"
          />
          {grid?.cxrPatchGrid && overlay > 0 && (
            <ConfidenceHeatmapOverlay grid={grid.cxrPatchGrid} opacity={overlay} />
          )}
        </div>

        {grid?.cxrPatchGrid ? (
          <div className="mt-4 flex items-center gap-3">
            <label htmlFor="overlay" className="whitespace-nowrap text-xs text-ink-secondary">
              Heatmap opacity
            </label>
            <input
              id="overlay"
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={overlay}
              onChange={(e) => setOverlay(Number(e.target.value))}
              className="flex-1"
            />
            <span className="tnum w-10 text-right text-xs text-ink-muted">
              {Math.round(overlay * 100)}%
            </span>
          </div>
        ) : null}
      </Card>

      <Card title="Series" bodyClassName="p-2">
        <ul className="space-y-1">
          {data.map((item, index) => (
            <li key={item.id}>
              <button
                onClick={() => setSelected(index)}
                className={cn(
                  'flex w-full items-center gap-3 rounded-md p-2 text-left transition',
                  index === selected ? 'bg-surface-3' : 'hover:bg-surface-3',
                )}
              >
                <img
                  src={item.url}
                  alt=""
                  className="h-12 w-12 rounded border border-hairline object-cover"
                />
                <span className="min-w-0">
                  <span className="block text-xs font-medium text-ink">{item.view}</span>
                  <span className="block truncate text-xs text-ink-muted">
                    {shortDateTime(item.takenAt)}
                  </span>
                </span>
              </button>
            </li>
          ))}
        </ul>
      </Card>
    </div>
  );
}

// ── Notes ───────────────────────────────────────────────────────────────────

function NotesTab({ stayId }: { stayId: string }) {
  const [openId, setOpenId] = useState<string | null>(null);

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['notes', stayId],
    queryFn: () => getData<Note[]>(`/stays/${stayId}/notes`),
  });
  const { data: predictions } = useQuery({
    queryKey: ['predictions', stayId],
    queryFn: () => getData<Prediction[]>(`/stays/${stayId}/predictions`),
  });

  const spanResult = predictions?.find(
    (p) => p.status === 'done' && p.result?.confidence.noteSpans,
  )?.result;
  const confidence = spanResult?.confidence;

  const spansByNote = useMemo(() => {
    const map = new Map<
      string,
      typeof confidence extends undefined
        ? never
        : NonNullable<NonNullable<typeof confidence>['noteSpans']>
    >();
    for (const span of confidence?.noteSpans ?? []) {
      const list = map.get(span.noteId) ?? [];
      list.push(span);
      map.set(span.noteId, list);
    }
    return map;
  }, [confidence]);

  if (isLoading) return <SkeletonRows rows={4} />;
  if (error) return <ErrorState message={apiErrorMessage(error)} onRetry={() => void refetch()} />;
  if (!data || data.length === 0) {
    return (
      <Card>
        <EmptyState icon="▤" title="No notes for this stay" />
      </Card>
    );
  }

  return (
    <div className="space-y-3">
      {confidence && (
        <div className="flex justify-end">
          <span className="flex items-center gap-2">
            {spanResult && !mapIsReal(spanResult, 'rr') && <SimulatedTag />}
            <ConfidenceScaleLegend />
          </span>
        </div>
      )}

      {data.map((note) => {
        const spans = spansByNote.get(note.id) ?? [];
        const isOpen = openId === note.id;

        return (
          <Card key={note.id} bodyClassName="p-0">
            <button
              onClick={() => setOpenId(isOpen ? null : note.id)}
              className="flex w-full items-center gap-3 px-4 py-3 text-left hover:bg-softer"
              aria-expanded={isOpen}
            >
              <span className="rounded bg-surface-3 px-2 py-0.5 text-xs font-medium capitalize text-ink-secondary">
                {note.type}
              </span>
              {note.type === 'discharge' && (
                <span className="chip-moderate rounded px-2 py-0.5 text-xs font-medium">
                  <span aria-hidden="true">◆</span> not used for mortality
                </span>
              )}
              <span className="text-xs text-ink-muted">{shortDateTime(note.authoredAt)}</span>
              <span aria-hidden="true" className="ml-auto text-ink-muted">
                {isOpen ? '▾' : '▸'}
              </span>
            </button>

            {isOpen && (
              <div className="border-t border-hairline bg-surface-2 px-4 py-3">
                <NoteReader text={note.text} spans={spans} theta={confidence?.theta ?? 0.75} />
              </div>
            )}
          </Card>
        );
      })}
    </div>
  );
}

// ── Analyses: history and comparison ─────────────────────────────────────────

/** How a run moved against the previous completed run of the same task. */
function changeFrom(current: number, previous: number | null) {
  if (previous === null) return { kind: 'first' as const, points: 0 };
  const points = (current - previous) * 100;
  if (Math.abs(points) < 0.05) return { kind: 'same' as const, points: 0 };
  return { kind: points > 0 ? ('up' as const) : ('down' as const), points };
}

function ChangeCell({ change }: { change: ReturnType<typeof changeFrom> | null }) {
  if (!change) return <span className="text-xs text-ink-muted">N/A</span>;
  if (change.kind === 'first')
    return <span className="text-xs text-ink-muted">First analysis</span>;
  if (change.kind === 'same') {
    return (
      <span className="text-xs text-ink-secondary">
        <span aria-hidden="true">= </span>No change
      </span>
    );
  }
  const up = change.kind === 'up';
  return (
    <span
      className={cn(
        'tnum inline-flex items-center gap-1 text-xs font-semibold',
        up ? 'text-status-ink-critical' : 'text-status-ink-good',
      )}
    >
      <span aria-hidden="true">{up ? '▲' : '▼'}</span>
      {up ? 'Up' : 'Down'} {Math.abs(change.points).toFixed(1)} pts
    </span>
  );
}

function PredictionsTab({ stayId }: { stayId: string }) {
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['predictions', stayId],
    queryFn: () => getData<Prediction[]>(`/stays/${stayId}/predictions`),
  });

  // Oldest first per task, so each completed run can be compared with the one before it.
  const { changes, mortality, pneumonia } = useMemo(() => {
    const done = (data ?? [])
      .filter((p) => p.status === 'done' && p.result)
      .slice()
      .sort((a, b) => new Date(a.cutoffTime).getTime() - new Date(b.cutoffTime).getTime());
    const map = new Map<string, ReturnType<typeof changeFrom>>();
    const last: Record<string, number | null> = { mortality: null, pneumonia: null };
    for (const p of done) {
      const value = p.result!.probability;
      map.set(p.id, changeFrom(value, last[p.task] ?? null));
      last[p.task] = value;
    }
    const points = (task: string) =>
      done
        .filter((p) => p.task === task)
        .map((p) => ({
          predictionId: p.id,
          cutoffTime: p.cutoffTime,
          probability: p.result!.probability,
        }));
    return { changes: map, mortality: points('mortality'), pneumonia: points('pneumonia') };
  }, [data]);

  if (isLoading) return <SkeletonRows rows={6} />;
  if (error) return <ErrorState message={apiErrorMessage(error)} onRetry={() => void refetch()} />;
  if (!data || data.length === 0) {
    return (
      <Card>
        <EmptyState
          icon="◷"
          title="No analyses yet"
          description="Use New analysis for this patient to run the first one."
        />
      </Card>
    );
  }

  return (
    <div className="flex flex-col gap-4">
      {mortality.length + pneumonia.length > 1 && (
        <Card
          title="Comparison over time"
          subtitle="Every completed analysis for this patient, by task."
        >
          <RiskTrajectoryChart mortality={mortality} pneumonia={pneumonia} />
        </Card>
      )}

      <Card bodyClassName="p-0">
        {/* Phones: one card per analysis instead of a sideways-scrolling table. */}
        <ul className="divide-y divide-hairline md:hidden" aria-label="Analysis history">
          {data.map((prediction) => {
            const used = new Set(prediction.inputsUsed);
            return (
              <li key={prediction.id} className="flex flex-col gap-2 px-4 py-3.5 text-sm">
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <div className="font-semibold capitalize text-ink">{prediction.task}</div>
                    <div className="text-xs text-ink-secondary">
                      {shortDateTime(prediction.cutoffTime)}
                    </div>
                  </div>
                  {prediction.status === 'done' ? (
                    <RiskBadge probability={prediction.result?.probability ?? null} />
                  ) : (
                    <span className="text-xs capitalize text-ink-muted">{prediction.status}</span>
                  )}
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <ChangeCell change={changes.get(prediction.id) ?? null} />
                  {prediction.status === 'done' && (
                    <Link
                      to={`/predictions/${prediction.id}`}
                      className="text-xs font-semibold text-accent-ink hover:underline"
                    >
                      View result
                    </Link>
                  )}
                </div>
                <ModalityBadges
                  availability={{
                    ehr: used.has('ehr'),
                    cxr: used.has('cxr'),
                    notes: used.has('rr') || used.has('dn'),
                  }}
                />
                <CommentCell prediction={prediction} stayId={stayId} />
              </li>
            );
          })}
        </ul>
        <div className="hidden overflow-x-auto md:block">
          <table className="w-full min-w-[1000px] text-sm">
            <thead>
              <tr className="table-head">
                <th>Date</th>
                <th>Task</th>
                <th>Risk</th>
                <th>Change from previous</th>
                <th>Inputs used</th>
                <th>Comment</th>
                <th>Status</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {data.map((prediction) => {
                const used = new Set(prediction.inputsUsed);
                return (
                  <tr
                    key={prediction.id}
                    className="border-b border-hairline last:border-0 hover:bg-softer"
                  >
                    <td className="px-4 py-2 text-ink-secondary">
                      {shortDateTime(prediction.cutoffTime)}
                    </td>
                    <td className="px-4 py-2 capitalize text-ink-secondary">{prediction.task}</td>
                    <td className="px-4 py-2">
                      <RiskBadge probability={prediction.result?.probability ?? null} />
                    </td>
                    <td className="px-4 py-2">
                      <ChangeCell change={changes.get(prediction.id) ?? null} />
                    </td>
                    <td className="px-4 py-2">
                      <ModalityBadges
                        availability={{
                          ehr: used.has('ehr'),
                          cxr: used.has('cxr'),
                          notes: used.has('rr') || used.has('dn'),
                        }}
                      />
                    </td>
                    <td className="px-4 py-2 align-top">
                      <CommentCell prediction={prediction} stayId={stayId} />
                    </td>
                    <td className="px-4 py-2">
                      <span
                        className={cn(
                          'capitalize text-ink-secondary',
                          prediction.status === 'failed' &&
                            'font-semibold text-status-ink-critical',
                        )}
                      >
                        {prediction.status}
                      </span>
                    </td>
                    <td className="px-4 py-2 text-right">
                      {prediction.status === 'done' && (
                        <Link
                          to={`/predictions/${prediction.id}`}
                          className="text-xs font-medium text-accent-ink hover:underline"
                        >
                          View result
                        </Link>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}

/** The doctor's comment on one analysis: read, add, edit or clear it in place. */
function CommentCell({ prediction, stayId }: { prediction: Prediction; stayId: string }) {
  const queryClient = useQueryClient();
  const [editing, setEditing] = useState(false);
  const [text, setText] = useState(prediction.comment ?? '');
  const save = useMutation({
    mutationFn: (comment: string) =>
      patchData<Prediction>(`/predictions/${prediction.id}/comment`, { comment }),
    onSuccess: () => {
      setEditing(false);
      void queryClient.invalidateQueries({ queryKey: ['predictions', stayId] });
      void queryClient.invalidateQueries({ queryKey: ['analyses'] });
    },
  });

  if (!editing) {
    return (
      <div className="flex max-w-[260px] items-start gap-2">
        {prediction.comment ? (
          <p className="whitespace-pre-wrap break-words text-xs text-ink">{prediction.comment}</p>
        ) : null}
        <button
          type="button"
          onClick={() => {
            setText(prediction.comment ?? '');
            setEditing(true);
          }}
          className="flex-none text-xs font-semibold text-accent-ink hover:underline"
          aria-label={prediction.comment ? 'Edit comment' : 'Add comment'}
        >
          {prediction.comment ? 'Edit' : 'Add comment'}
        </button>
      </div>
    );
  }

  return (
    <form
      className="flex w-[260px] flex-col gap-1.5"
      onSubmit={(e) => {
        e.preventDefault();
        save.mutate(text.trim());
      }}
    >
      <textarea
        aria-label="Comment on this analysis"
        autoFocus
        rows={3}
        maxLength={ANALYSIS_COMMENT_MAX}
        value={text}
        onChange={(e) => setText(e.target.value)}
        className="field-input w-full resize-y text-xs"
      />
      <div className="flex items-center gap-1.5">
        <Button type="submit" size="sm" variant="primary" disabled={save.isPending}>
          {save.isPending ? 'Saving…' : 'Save'}
        </Button>
        <Button type="button" size="sm" variant="ghost" onClick={() => setEditing(false)}>
          Cancel
        </Button>
        <span className="tnum ml-auto text-xs text-ink-muted">
          {text.length}/{ANALYSIS_COMMENT_MAX}
        </span>
      </div>
      {save.error && (
        <p role="alert" className="text-xs text-status-ink-critical">
          {apiErrorMessage(save.error)}
        </p>
      )}
    </form>
  );
}
