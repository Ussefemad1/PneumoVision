import type { SimulationStatus, TrajectoryPoint, WardDashboard } from '@pneumovision/shared';
import { REPLAY_SPEEDS } from '@pneumovision/shared';
import { useMutation, useQuery } from '@tanstack/react-query';
import { useEffect, useState } from 'react';

import { apiErrorMessage, getData, postData } from '../lib/api.js';
import { cn } from '../lib/cn.js';
import { percent, timeOnly } from '../lib/format.js';
import {
  getSocket,
  type ReplayScoreEvent,
  type SimulationEvent,
  type VitalsEvent,
} from '../lib/socket.js';
import { RiskTrajectoryChart } from '../components/charts.jsx';
import { RiskBadge } from '../components/risk.jsx';
import { Button, Card, EmptyState, Field, Kpi, Segmented } from '../components/ui.jsx';

/** Vitals worth watching tick past during a replay. */
const WATCHED = [
  'Heart Rate',
  'Respiratory rate',
  'Oxygen saturation',
  'Systolic blood pressure',
  'Temperature',
] as const;

/**
 * P1: ICU Replay.
 *
 * Walks a stay's recorded hours forward in wall-clock time, re-scoring
 * periodically, so the surveillance behaviour is visible on retrospective
 * data. Everything here is driven by socket events from the API. The scores
 * live on this screen only: they are not saved to the patient's history.
 */
export function ReplayPage() {
  const [stayId, setStayId] = useState('');
  const [speed, setSpeed] = useState<number>(60);
  const [status, setStatus] = useState<SimulationStatus | null>(null);
  const [ticks, setTicks] = useState<VitalsEvent[]>([]);
  const [scores, setScores] = useState<TrajectoryPoint[]>([]);
  const [error, setError] = useState<string | null>(null);

  const { data: dashboard } = useQuery({
    queryKey: ['dashboard', { ward: '' }],
    queryFn: () => getData<WardDashboard>('/dashboard/ward'),
  });

  const start = useMutation({
    mutationFn: () => postData<SimulationStatus>(`/simulation/stays/${stayId}/start`, { speed }),
    onSuccess: (s) => {
      setStatus(s);
      setError(null);
      setTicks([]);
      setScores([]);
    },
    onError: (err) => setError(apiErrorMessage(err, 'Could not start the replay')),
  });

  const stop = useMutation({
    mutationFn: () => postData<SimulationStatus>(`/simulation/stays/${stayId}/stop`),
    onSuccess: (s) => setStatus(s),
  });

  // Subscribe to the selected stay and wire the three event kinds.
  useEffect(() => {
    if (!stayId) return;
    const socket = getSocket();
    socket.emit('subscribe:stay', stayId);

    const onVitals = (event: VitalsEvent) => {
      if (event.stayId !== stayId) return;
      setTicks((prev) => [...prev.slice(-11), event]);
    };
    const onSimulation = (event: SimulationEvent) => {
      if (event.stayId === stayId) setStatus(event);
    };
    const onScore = (event: ReplayScoreEvent) => {
      if (event.stayId !== stayId) return;
      setScores((prev) => [
        ...prev,
        {
          // Not a saved analysis: the id only keys the chart point.
          predictionId: `replay-${prev.length}`,
          cutoffTime: event.cutoffTime,
          probability: event.probability,
        },
      ]);
    };

    socket.on('vitals:new', onVitals);
    socket.on('simulation:status', onSimulation);
    socket.on('replay:score', onScore);

    return () => {
      socket.emit('unsubscribe:stay', stayId);
      socket.off('vitals:new', onVitals);
      socket.off('simulation:status', onSimulation);
      socket.off('replay:score', onScore);
    };
  }, [stayId]);

  // Stop the replay when leaving the page, so a timer is not left running.
  useEffect(() => {
    const current = stayId;
    return () => {
      if (current) void postData(`/simulation/stays/${current}/stop`).catch(() => undefined);
    };
  }, [stayId]);

  const running = status?.running ?? false;
  const progress = status && status.totalHours > 0 ? status.cursorHour / status.totalHours : 0;
  const latest = scores.at(-1)?.probability ?? null;

  return (
    <div className="flex flex-col gap-[22px]">
      <header>
        <h1 className="text-[28px] font-bold tracking-[-0.02em] text-ink">ICU Replay</h1>
        <p className="mt-1.5 text-ink-secondary">
          Step a past stay forward hour by hour and watch the risk move. Replay scores are shown
          here only and are not saved to the patient&apos;s analyses.
        </p>
      </header>

      <Card>
        <div className="flex flex-wrap items-end gap-3">
          <div className="min-w-[220px] flex-1">
            <label htmlFor="stay" className="eyebrow mb-1.5 block">
              Patient
            </label>
            <select
              id="stay"
              value={stayId}
              onChange={(e) => {
                setStayId(e.target.value);
                setStatus(null);
                setTicks([]);
                setScores([]);
              }}
              className="field-input w-full text-sm"
            >
              <option value="">Select a stay…</option>
              {dashboard?.rows.map((row) => (
                <option key={row.stayId} value={row.stayId}>
                  {row.name ?? row.pseudoId} · bed {row.bedLabel}
                </option>
              ))}
            </select>
          </div>

          <div>
            <span className="eyebrow mb-1.5 block">Speed</span>
            <Segmented
              value={String(speed)}
              onChange={(value) => setSpeed(Number(value))}
              options={REPLAY_SPEEDS.map((option) => ({
                value: String(option),
                label: `×${option}`,
              }))}
              ariaLabel="Replay speed"
            />
          </div>

          <Button
            variant={running ? 'danger' : 'primary'}
            disabled={!stayId || start.isPending}
            onClick={() => (running ? stop.mutate() : start.mutate())}
          >
            {running ? 'Stop replay' : start.isPending ? 'Starting…' : 'Start replay'}
          </Button>
        </div>

        {error && (
          <p role="alert" className="note-critical mt-3 px-3 py-2 text-xs">
            {error}
          </p>
        )}

        {status && (
          <div className="mt-4">
            <div className="mb-1.5 flex items-center justify-between text-xs text-ink-secondary">
              <span>
                Hour {status.cursorHour} of {status.totalHours}
              </span>
              <span>{running ? `running at ×${status.speed}` : 'stopped'}</span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-softer">
              <div
                className="h-full rounded-full bg-accent transition-[width] duration-300 ease-out motion-reduce:transition-none"
                style={{ width: `${Math.min(100, progress * 100)}%` }}
              />
            </div>
          </div>
        )}
      </Card>

      {!stayId ? (
        <Card>
          <EmptyState
            icon="▷"
            title="Pick a patient to replay"
            description="Their recorded hours are fed back through the model in order."
          />
        </Card>
      ) : (
        <>
          {/* All three come from state the page already holds. */}
          {status && (
            <div className="grid grid-cols-[repeat(auto-fit,minmax(200px,1fr))] gap-4">
              <Kpi
                label="Hour"
                value={`${status.cursorHour} of ${status.totalHours}`}
                hint={running ? `Running at ×${status.speed}` : 'Stopped'}
              />
              <Kpi
                label="Current risk"
                value={percent(latest)}
                hint="In-hospital mortality, at the replayed hour"
              />
              <Kpi
                label="Hours replayed"
                value={ticks.length}
                hint="Vitals received this session"
              />
            </div>
          )}
          <div className="grid gap-4 lg:grid-cols-[1fr_320px]">
            <Card
              title="Risk trajectory"
              actions={latest !== null ? <RiskBadge probability={latest} /> : undefined}
            >
              {scores.length === 0 ? (
                <EmptyState
                  icon="◷"
                  title={running ? 'Waiting for the first score…' : 'No scores yet'}
                  description="The model scores the replay every few hours of recorded data."
                />
              ) : (
                <RiskTrajectoryChart mortality={scores} height={260} />
              )}
            </Card>

            <Card title="Live vitals">
              {ticks.length === 0 ? (
                <EmptyState
                  icon="◷"
                  title={running ? 'Waiting for the next hour…' : 'Not running'}
                />
              ) : (
                <ul className="space-y-2">
                  {[...ticks].reverse().map((tick, index) => (
                    <li
                      key={`${tick.ts}-${index}`}
                      className={cn(
                        'rounded-lg border border-hairline p-2.5 transition',
                        index === 0 && 'border-accent bg-softer',
                      )}
                    >
                      <div className="mb-1 text-xs font-medium text-ink-muted">
                        {timeOnly(tick.ts)}
                      </div>
                      <dl className="grid grid-cols-2 gap-x-3 gap-y-1">
                        {WATCHED.map((key) => {
                          const value = tick.values[key];
                          if (value === null || value === undefined) return null;
                          return (
                            <div key={key} className="flex items-baseline justify-between gap-2">
                              <dt className="truncate text-xs text-ink-muted">
                                {key.replace(' blood pressure', ' BP')}
                              </dt>
                              <dd className="tnum text-xs font-medium text-ink">{String(value)}</dd>
                            </div>
                          );
                        })}
                      </dl>
                    </li>
                  ))}
                </ul>
              )}
            </Card>
          </div>
        </>
      )}

      {status && (
        <dl className="flex flex-wrap gap-6 px-1 text-xs">
          <Field label="Replayed hours">
            <span className="tnum">
              {status.cursorHour}/{status.totalHours}
            </span>
          </Field>
          <Field label="Scorings">
            <span className="tnum">{scores.length}</span>
          </Field>
        </dl>
      )}
    </div>
  );
}
