import type { ModelPerformance, TaskPerformance } from '@pneumovision/shared';
import { useQuery } from '@tanstack/react-query';

import { apiErrorMessage, getData } from '../lib/api.js';
import { PrChart, ReliabilityChart, RocChart } from '../components/performanceCharts.jsx';
import { Card, ErrorState, Skeleton } from '../components/ui.jsx';

/**
 * F10: how good the served models are, next to the MedPatch paper.
 *
 * The headline AUROCs are the recorded test results of the two served runs.
 * Curves, intervals and calibration come from the evaluation export
 * (tools/pv/performance.py); without it the page says so instead of drawing
 * anything it does not have.
 */

type TaskKey = 'mortality' | 'pneumonia';

interface Reference {
  label: string;
  /** Recorded test AUROC of the served run (runs manifest). */
  recordedAuroc: number;
  runId: string;
  setting: string;
  paper: {
    auroc: string;
    auprc: string | null;
    setting: string;
    /** Why the comparison is not like-for-like, when it is not. */
    caveat: string | null;
  };
  color: string;
}

/** Paper values quoted from Al Jorf and Shamout, MLHC 2025 (arXiv 2508.09182). */
const REFERENCE: Record<TaskKey, Reference> = {
  mortality: {
    label: 'In-hospital mortality',
    recordedAuroc: 0.865,
    runId: 'r3-fusion-001',
    setting: 'Vitals, chest X-ray and radiology report',
    paper: {
      auroc: '0.876 (0.863 to 0.890)',
      auprc: '0.558 (0.519 to 0.597)',
      setting: 'Vitals, chest X-ray and radiology report (Table 3)',
      caveat: null,
    },
    color: 'var(--series-mortality)',
  },
  pneumonia: {
    label: 'Pneumonia (first 48 h)',
    recordedAuroc: 0.826,
    runId: 'r3-fusion-001 (pneumonia-48h)',
    setting: 'Vitals, chest X-ray and radiology report, first 48 hours',
    paper: {
      auroc: '0.902',
      auprc: '0.564',
      setting: 'Pneumonia as one of 25 conditions, whole stay, four inputs (Table 4)',
      caveat:
        'Not like-for-like: the paper predicts from the whole stay and also reads a fourth input, so its task is easier than predicting from the first 48 hours.',
    },
    color: 'var(--series-pneumonia)',
  },
};

const two = (v: number) => v.toFixed(3);
const ci = (pair: [number, number] | null) =>
  pair ? `(${pair[0].toFixed(3)} to ${pair[1].toFixed(3)})` : '';

export function PerformancePage() {
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['model-performance'],
    queryFn: () => getData<ModelPerformance | null>('/model/performance'),
    staleTime: 10 * 60_000,
  });

  return (
    <div className="flex flex-col gap-[22px]">
      <header>
        <h1 className="text-[28px] font-bold tracking-[-0.02em] text-ink">Model performance</h1>
        <p className="mt-1.5 max-w-3xl text-ink-secondary">
          How well the two served models did on held-out test patients they never saw in training,
          next to the published MedPatch results. AUROC: 0.5 is chance, 1.0 is perfect.
        </p>
      </header>

      {isLoading ? (
        <Skeleton className="h-64 w-full" />
      ) : error ? (
        <ErrorState message={apiErrorMessage(error)} onRetry={() => void refetch()} />
      ) : (
        <>
          {(['mortality', 'pneumonia'] as const).map((task) => (
            <TaskSection key={task} task={task} perf={data?.tasks[task] ?? null} />
          ))}
          {!data && (
            <p role="note" className="note-info px-4 py-3 text-sm">
              Curves, confidence intervals and calibration appear here once the evaluation export is
              installed on the server. The numbers above are the recorded test results.
            </p>
          )}
          {data && (
            <p className="text-xs text-ink-muted">
              Evaluation exported {new Date(data.generatedAt).toLocaleDateString()}. Intervals are
              95% bootstrap intervals. Probabilities are uncalibrated; the reliability diagram shows
              how far they are from observed rates.
            </p>
          )}
        </>
      )}
    </div>
  );
}

function TaskSection({ task, perf }: { task: TaskKey; perf: TaskPerformance | null }) {
  const ref = REFERENCE[task];
  const auroc = perf?.auroc ?? ref.recordedAuroc;
  return (
    <Card title={ref.label} subtitle={ref.setting}>
      <div className="flex flex-col gap-5">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[560px] text-sm">
            <thead>
              <tr className="table-head">
                <th />
                <th>AUROC</th>
                <th>AUPRC</th>
                <th>Test stays</th>
              </tr>
            </thead>
            <tbody>
              <tr className="border-t border-hairline">
                <th scope="row" className="px-3.5 py-2.5 text-left font-semibold text-ink">
                  PneumoVision
                  <span className="block text-xs font-normal text-ink-muted">{ref.runId}</span>
                </th>
                <td className="tnum px-3.5 py-2.5 font-semibold text-ink">
                  {two(auroc)}{' '}
                  <span className="font-normal text-ink-secondary">
                    {perf ? ci(perf.aurocCi) : ''}
                  </span>
                </td>
                <td className="tnum px-3.5 py-2.5 text-ink">
                  {perf ? (
                    <>
                      {two(perf.auprc)}{' '}
                      <span className="text-ink-secondary">{ci(perf.auprcCi)}</span>
                    </>
                  ) : (
                    <span className="text-ink-muted">Not exported</span>
                  )}
                </td>
                <td className="tnum px-3.5 py-2.5 text-ink-secondary">
                  {perf ? `${perf.n} (${perf.positives} positive)` : 'Not exported'}
                </td>
              </tr>
              <tr className="border-t border-hairline">
                <th scope="row" className="px-3.5 py-2.5 text-left font-semibold text-ink">
                  MedPatch paper
                  <span className="block text-xs font-normal text-ink-muted">
                    {ref.paper.setting}
                  </span>
                </th>
                <td className="tnum px-3.5 py-2.5 text-ink">{ref.paper.auroc}</td>
                <td className="tnum px-3.5 py-2.5 text-ink">{ref.paper.auprc ?? 'N/A'}</td>
                <td className="px-3.5 py-2.5 text-ink-muted">N/A</td>
              </tr>
            </tbody>
          </table>
        </div>

        {ref.paper.caveat && (
          <p role="note" className="note-warning px-3 py-2 text-xs text-ink-secondary">
            <span aria-hidden="true">◆ </span>
            {ref.paper.caveat}
          </p>
        )}

        {perf && (
          <div className="grid gap-6 lg:grid-cols-3">
            <RocChart perf={perf} color={ref.color} />
            <PrChart perf={perf} color={ref.color} />
            <ReliabilityChart perf={perf} color={ref.color} />
          </div>
        )}
      </div>
    </Card>
  );
}
