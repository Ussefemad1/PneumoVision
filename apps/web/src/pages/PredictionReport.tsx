import type { Modality, Prediction, StayDetail, Task } from '@pneumovision/shared';
import { TASK_SPEC } from '@pneumovision/shared';
import { useQuery } from '@tanstack/react-query';
import { Link, useParams } from 'react-router-dom';

import { apiErrorMessage, getData } from '../lib/api.js';
import { cn } from '../lib/cn.js';
import { percent, shortDateTime } from '../lib/format.js';
import { riskBand } from '../lib/risk.js';
import { ReceivedInputs } from '../features/analyze/ReceivedInputs.jsx';
import { Explainability } from '../features/report/Explainability.jsx';
import { LogoMark, Wordmark } from '../components/Logo.jsx';
import { RiskGauge } from '../components/risk.jsx';
import { Button, Card, Chip, ErrorState, Skeleton } from '../components/ui.jsx';

const MODALITY_LABELS: Record<string, string> = {
  ehr: 'EHR (vitals)',
  cxr: 'Chest X-ray',
  rr: 'Radiology reports',
  dn: 'Discharge notes',
};

/**
 * The analysis result, written for the doctor: the risk, what each input
 * suggests on its own, how much each counted, and what was used. No model
 * internals (run ids, heads, AUROCs, latency) appear here.
 */
/** The task's name as served. Pneumonia predictions made before the switch
 *  to the first-48-hours model (r3-fusion-002) keep their old name. */
export function taskLabel(task: Task, modelVersion?: string | null): string {
  if (task === 'mortality') return '48-hour mortality';
  return modelVersion?.includes('r3-fusion-002') ? 'Pneumonia phenotype' : 'Pneumonia (first 48 h)';
}

export function PredictionReportPage() {
  const { predictionId = '' } = useParams();

  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['prediction', predictionId],
    queryFn: () => getData<Prediction>(`/predictions/${predictionId}`),
  });

  const { data: stay } = useQuery({
    queryKey: ['stay', data?.stayId],
    queryFn: () => getData<StayDetail>(`/stays/${data!.stayId}`),
    enabled: Boolean(data?.stayId),
  });

  if (isLoading) return <Skeleton className="h-96 w-full" />;
  if (error || !data) {
    return <ErrorState message={apiErrorMessage(error)} onRetry={() => void refetch()} />;
  }

  if (data.status !== 'done' || !data.result) {
    return (
      <Card title="Prediction not available">
        <p className="text-sm text-ink-secondary">
          This prediction is <span className="font-medium">{data.status}</span>.
          {data.error && <span className="block mt-2 text-status-critical">{data.error}</span>}
        </p>
      </Card>
    );
  }

  const result = data.result;
  // Only the modalities this task's model takes: neither served model uses
  // discharge notes (F8), so their absence is not a "reduced input". An older
  // prediction keeps the inputs its model did read (the whole-stay pneumonia
  // phenotype model also read discharge notes).
  const served = TASK_SPEC[data.task].modalities.map((m) => m.toLowerCase() as Modality);
  const taskModalities: Modality[] = [
    ...served,
    ...(['ehr', 'cxr', 'rr', 'dn'] as const).filter(
      (m) =>
        !served.includes(m) &&
        (data.inputsUsed.includes(m) || (result.sources?.[m] ?? null) !== null),
    ),
  ];
  const missing = taskModalities
    .filter((key) => !result.missingness.vector[key])
    .map((key) => MODALITY_LABELS[key] ?? key);

  const sources = result.sources;
  const fusionKind = sources?.fusion ?? 'mock';
  const fusionModel = result.fusionModel;
  // Fusion results stored before the standalone readers carried the fusion's
  // internal votes in `unimodal`: never show those as per-source scores.
  const legacyFusion = fusionModel !== null && fusionModel.standalone === null;
  // How much each input counted in the fused result: the late-fusion weights
  // of the sources themselves, as shares of their total.
  const weights = taskModalities
    .map((key) => ({ key, value: result.alphas[key] }))
    .filter(
      (w): w is { key: Modality; value: number } => typeof w.value === 'number' && w.value > 0,
    );
  const weightTotal = weights.reduce((sum, w) => sum + w.value, 0);
  const band = riskBand(result.probability);

  return (
    <>
      <PrintSheet prediction={data} stay={stay} missing={missing} />
      <div className="space-y-4 print:hidden">
        {/* Header */}
        <div className="flex flex-wrap items-start justify-between gap-3 print:block">
          <div>
            <div className="flex items-center gap-2 text-xs text-ink-secondary">
              {stay && (
                <Link
                  to={stay.status === 'adhoc' ? '/analyze' : `/stays/${data.stayId}`}
                  className="hover:underline"
                >
                  {stay.status === 'adhoc' ? 'Analyses' : stay.patient.pseudoId}
                </Link>
              )}
              <span>/</span>
              <span>{taskLabel(data.task, data.modelVersion)}</span>
            </div>
            <h1 className="mt-1 text-[28px] font-bold tracking-[-0.02em] text-ink">
              Analysis result
            </h1>
          </div>
          <Button size="sm" onClick={() => window.print()} className="print:hidden">
            Print / save as PDF
          </Button>
        </div>

        {/* The result, up front. */}
        <Card
          className="border-2"
          title="Result"
          actions={fusionKind === 'mock' ? <SimulatedChip /> : undefined}
          bodyClassName="flex flex-wrap items-center gap-8 p-6"
        >
          <RiskGauge
            probability={result.probability}
            label={taskLabel(data.task, data.modelVersion)}
          />
          <div className="min-w-[240px] flex-1">
            <div className="eyebrow">{taskLabel(data.task, data.modelVersion)}</div>
            <div className="mt-1 flex flex-wrap items-center gap-3">
              <p className="text-[26px] font-bold tracking-[-0.02em] text-ink">{band.label} risk</p>
              <Chip className={cn(band.chipClass, 'h-7 px-3 text-[13px] font-semibold')}>
                <span aria-hidden="true">{band.icon}</span>
                {band.label}
              </Chip>
            </div>
          </div>

          <dl className="grid shrink-0 grid-cols-[auto_auto] gap-x-5 gap-y-2 text-[13px]">
            {stay && (
              <>
                <dt className="text-ink-secondary">Patient</dt>
                <dd className="font-medium text-ink">{stay.patient.pseudoId}</dd>
              </>
            )}
            <dt className="text-ink-secondary">Analysed on</dt>
            <dd className="tnum text-ink">{shortDateTime(data.createdAt)}</dd>
          </dl>
        </Card>

        {missing.length > 0 && (
          <div role="note" className="note-warning flex items-start gap-2 px-4 py-3 text-sm">
            <span aria-hidden="true" className="text-status-ink-warning">
              ◆
            </span>
            <p>
              <span className="font-medium text-ink">Not all inputs were given</span>
              <span className="text-ink-secondary">
                {' '}
                · Missing: {missing.join(', ')}. The result is based on the rest.
              </span>
            </p>
          </div>
        )}

        <div className="grid gap-4 lg:grid-cols-2 lg:items-start">
          <Card title="By source" subtitle="What each input suggests on its own.">
            <ul className="space-y-2">
              {taskModalities.map((key) => {
                const value = result.unimodal[key];
                const present = result.missingness.vector[key];
                const itemBand = riskBand(value ?? null);
                return (
                  <li
                    key={key}
                    className={cn(
                      'flex items-center gap-3 rounded-lg border border-hairline px-3 py-2.5',
                      !present && 'opacity-60',
                    )}
                  >
                    <div className="min-w-0 flex-1 text-sm font-medium text-ink">
                      {MODALITY_LABELS[key]}
                    </div>
                    {present && typeof value === 'number' && !legacyFusion ? (
                      <div className="text-right">
                        <div className="tnum text-sm font-semibold text-ink">{percent(value)}</div>
                        <div
                          className="flex items-center justify-end gap-1 text-xs"
                          style={{ color: itemBand.inkVar }}
                        >
                          <span aria-hidden="true">{itemBand.icon}</span>
                          {itemBand.label}
                        </div>
                      </div>
                    ) : present ? (
                      <span className="text-xs text-ink-muted">Used in the result</span>
                    ) : (
                      <span className="text-xs text-ink-muted">Not given</span>
                    )}
                  </li>
                );
              })}
            </ul>
          </Card>

          {weights.length > 0 && weightTotal > 0 && (
            <Card title="What the result relied on" subtitle="How much each input counted.">
              <ul className="space-y-3">
                {weights
                  .slice()
                  .sort((a, b) => b.value - a.value)
                  .map((w) => {
                    const share = w.value / weightTotal;
                    return (
                      <li
                        key={w.key}
                        className="grid grid-cols-[9rem_1fr_3.5rem] items-center gap-3"
                      >
                        <span className="truncate text-sm text-ink-secondary">
                          {MODALITY_LABELS[w.key]}
                        </span>
                        <span className="h-2 overflow-hidden rounded-full bg-surface-3">
                          <span
                            className="block h-full rounded-full bg-accent"
                            style={{ width: `${Math.max(2, share * 100)}%` }}
                          />
                        </span>
                        <span className="tnum text-right text-sm text-ink">{percent(share)}</span>
                      </li>
                    );
                  })}
              </ul>
            </Card>
          )}
        </div>

        <Explainability prediction={data} />

        <ReceivedInputs prediction={data} />
      </div>
    </>
  );
}

const INPUT_NAMES: Record<Modality, string> = {
  ehr: 'Vitals',
  cxr: 'Chest X-ray',
  rr: 'Radiology report',
  dn: 'Discharge notes',
};

/**
 * The one-page printout (Print / save as PDF): patient, task, risk, inputs,
 * date, doctor and comment. Hidden on screen; the screen view is hidden in
 * print, so the PDF is exactly this sheet.
 */
function PrintSheet({
  prediction,
  stay,
  missing,
}: {
  prediction: Prediction;
  stay: StayDetail | undefined;
  missing: string[];
}) {
  const result = prediction.result!;
  const band = riskBand(result.probability);
  const demographics = stay?.patient.demographics;
  const rows: [string, React.ReactNode][] = [
    ['Patient ID', stay?.patient.pseudoId ?? 'Unknown'],
    ...(stay?.patient.name ? ([['Name', stay.patient.name]] as [string, string][]) : []),
    ...(demographics
      ? ([
          [
            'Age and sex',
            `${demographics.age} years, ${demographics.sex === 'F' ? 'female' : 'male'}`,
          ],
        ] as [string, string][])
      : []),
    ...(stay && stay.status !== 'adhoc' ? ([['Bed', stay.bedLabel]] as [string, string][]) : []),
    ['Task', taskLabel(prediction.task, prediction.modelVersion)],
    ['Analysed on', shortDateTime(prediction.createdAt)],
    ['Doctor', prediction.requestedByName ?? 'Not recorded'],
    [
      'Inputs used',
      prediction.inputsUsed.length
        ? prediction.inputsUsed.map((m) => INPUT_NAMES[m]).join(', ')
        : 'None',
    ],
  ];
  return (
    <article aria-hidden="true" className="hidden text-[12pt] leading-snug text-black print:block">
      <header className="flex items-center justify-between border-b border-black/30 pb-3">
        <span className="flex items-center gap-2 text-[14pt] font-extrabold">
          <LogoMark size={28} />
          <Wordmark />
        </span>
        <span className="text-[10pt]">Analysis report</span>
      </header>

      <section className="mt-6 flex items-center gap-6 rounded-lg border-2 border-black/40 p-5">
        <div>
          <div className="text-[10pt] uppercase tracking-wide">
            {taskLabel(prediction.task, prediction.modelVersion)}
          </div>
          <div className="tnum mt-1 text-[30pt] font-bold">{percent(result.probability)}</div>
        </div>
        <div className={cn('rounded-full px-4 py-1.5 text-[13pt] font-semibold', band.chipClass)}>
          <span aria-hidden="true">{band.icon} </span>
          {band.label} risk
        </div>
      </section>

      <dl className="mt-6 grid grid-cols-[10rem_1fr] gap-x-4 gap-y-2">
        {rows.map(([label, value]) => (
          <div key={label} className="contents">
            <dt className="font-semibold">{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>

      {missing.length > 0 && (
        <p className="mt-5 rounded border border-black/30 px-3 py-2 text-[10.5pt]">
          Not all inputs were given. Missing: {missing.join(', ')}. The result is based on the rest.
        </p>
      )}

      {prediction.comment && (
        <section className="mt-5">
          <h2 className="text-[11pt] font-semibold">Doctor&apos;s comment</h2>
          <p className="mt-1 whitespace-pre-wrap">{prediction.comment}</p>
        </section>
      )}

      <footer className="mt-10 border-t border-black/30 pt-3 text-[9pt]">
        PneumoVision is a clinical decision-support prototype. This estimate supports clinical
        judgement; it is not a diagnosis. Printed {shortDateTime(new Date().toISOString())}.
      </footer>
    </article>
  );
}

function SimulatedChip({ className }: { className?: string | undefined }) {
  return (
    <span
      title="Simulated: no trained model for this part yet"
      className={cn(
        'inline-flex items-center gap-1 rounded-full border border-dashed border-hairline px-2 py-0.5 text-xs font-medium text-ink-muted',
        className,
      )}
    >
      <span aria-hidden="true">◇</span> Simulated
    </span>
  );
}
