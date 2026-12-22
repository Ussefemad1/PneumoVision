import type { TaskPerformance } from '@pneumovision/shared';
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

import { percentTerse } from '../lib/format.js';

/**
 * F10 charts: ROC, precision-recall and reliability, one task each.
 *
 * One series per chart in the task's own series colour (colour follows the
 * task across the site), a shaded 95% bootstrap band, a dashed reference
 * (chance, prevalence, perfect calibration), one axis pair, a hover tooltip,
 * and the numbers as a table for screen readers and print.
 */

const AXIS_STYLE = { fontSize: 11, fill: 'var(--text-muted)' } as const;
const two = (v: number | null | undefined) =>
  v === null || v === undefined ? 'N/A' : v.toFixed(2);

function Shell({ children }: { children: React.ReactNode }) {
  return (
    <div className="rounded-md border border-hairline bg-surface-1 px-2.5 py-2 text-xs shadow-lg">
      {children}
    </div>
  );
}

function Frame({
  title,
  summary,
  legend,
  children,
  table,
}: {
  title: string;
  summary: string;
  legend: React.ReactNode;
  children: React.ReactNode;
  table: React.ReactNode;
}) {
  return (
    <figure className="m-0 flex min-w-0 flex-col gap-2">
      <figcaption className="text-sm font-semibold text-ink">{title}</figcaption>
      <div className="flex flex-wrap items-center gap-3 text-xs text-ink-secondary">{legend}</div>
      <div role="img" aria-label={summary}>
        {children}
      </div>
      <details className="text-xs text-ink-secondary">
        <summary className="cursor-pointer select-none">Show the numbers</summary>
        <div className="mt-2 max-h-56 overflow-auto rounded-lg border border-hairline">{table}</div>
      </details>
    </figure>
  );
}

function Swatch({ color, label, band }: { color: string; label: string; band?: boolean }) {
  return (
    <span className="flex items-center gap-1.5">
      {band ? (
        <span
          aria-hidden="true"
          className="h-2.5 w-4 rounded-sm"
          style={{ background: color, opacity: 0.18 }}
        />
      ) : (
        <span aria-hidden="true" className="h-0.5 w-4 rounded" style={{ background: color }} />
      )}
      {label}
    </span>
  );
}

function Dashed({ label }: { label: string }) {
  return (
    <span className="flex items-center gap-1.5 text-ink-muted">
      <svg width="16" height="8" aria-hidden="true">
        <line
          x1="0"
          y1="4"
          x2="16"
          y2="4"
          stroke="var(--axis)"
          strokeWidth="2"
          strokeDasharray="4 3"
        />
      </svg>
      {label}
    </span>
  );
}

const axes = (xLabel: string, yLabel: string) => (
  <>
    <CartesianGrid stroke="var(--grid)" strokeDasharray="3 3" />
    <XAxis
      dataKey="x"
      type="number"
      domain={[0, 1]}
      ticks={[0, 0.25, 0.5, 0.75, 1]}
      tickFormatter={percentTerse}
      tick={AXIS_STYLE}
      stroke="var(--axis)"
      label={{
        value: xLabel,
        position: 'insideBottom',
        offset: -2,
        fontSize: 11,
        fill: 'var(--text-muted)',
      }}
      height={36}
    />
    <YAxis
      type="number"
      domain={[0, 1]}
      ticks={[0, 0.25, 0.5, 0.75, 1]}
      tickFormatter={percentTerse}
      tick={AXIS_STYLE}
      stroke="var(--axis)"
      width={46}
      label={{
        value: yLabel,
        angle: -90,
        position: 'insideLeft',
        fontSize: 11,
        fill: 'var(--text-muted)',
        dy: 30,
      }}
    />
  </>
);

function CurveTooltip({ xName, yName }: { xName: string; yName: string }) {
  return (
    <Tooltip
      cursor={{ stroke: 'var(--axis)', strokeDasharray: '3 3' }}
      content={({ active, payload }) => {
        const p = payload?.[0]?.payload as
          { x: number; y: number; band: [number, number] | null } | undefined;
        if (!active || !p) return null;
        return (
          <Shell>
            <div className="tnum text-ink-secondary">
              {xName} {two(p.x)}
            </div>
            <div className="tnum font-medium text-ink">
              {yName} {two(p.y)}
            </div>
            {p.band && (
              <div className="tnum text-ink-muted">
                95% band {two(p.band[0])} to {two(p.band[1])}
              </div>
            )}
          </Shell>
        );
      }}
    />
  );
}

/** ROC curve with its bootstrap band and the chance diagonal. */
export function RocChart({ perf, color }: { perf: TaskPerformance; color: string }) {
  const data = perf.roc.map((p) => ({
    x: p.fpr,
    y: p.tpr,
    band: p.lo !== null && p.hi !== null ? ([p.lo, p.hi] as [number, number]) : null,
  }));
  return (
    <Frame
      title="ROC curve"
      summary={`ROC curve, AUROC ${two(perf.auroc)} on ${perf.n} test stays.`}
      legend={
        <>
          <Swatch color={color} label={`AUROC ${two(perf.auroc)}`} />
          <Swatch color={color} label="95% bootstrap band" band />
          <Dashed label="Chance" />
        </>
      }
      table={
        <table className="w-full text-xs">
          <thead className="sticky top-0 bg-surface-2 text-left">
            <tr>
              <th className="px-2 py-1">False positive rate</th>
              <th className="px-2 py-1">Sensitivity</th>
              <th className="px-2 py-1">95% band</th>
            </tr>
          </thead>
          <tbody>
            {data.map((d) => (
              <tr key={d.x} className="tnum border-t border-hairline">
                <td className="px-2 py-1">{two(d.x)}</td>
                <td className="px-2 py-1">{two(d.y)}</td>
                <td className="px-2 py-1">
                  {d.band ? `${two(d.band[0])} to ${two(d.band[1])}` : 'N/A'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      }
    >
      <ResponsiveContainer width="100%" height={260}>
        <ComposedChart data={data} margin={{ top: 6, right: 12, bottom: 4, left: 0 }}>
          {axes('False positive rate', 'Sensitivity')}
          <ReferenceLine
            segment={[
              { x: 0, y: 0 },
              { x: 1, y: 1 },
            ]}
            stroke="var(--axis)"
            strokeDasharray="4 3"
          />
          <Area
            dataKey="band"
            stroke="none"
            fill={color}
            fillOpacity={0.18}
            isAnimationActive={false}
          />
          <Line
            dataKey="y"
            stroke={color}
            strokeWidth={2}
            dot={false}
            type="stepAfter"
            isAnimationActive={false}
          />
          <CurveTooltip xName="False positive rate" yName="Sensitivity" />
        </ComposedChart>
      </ResponsiveContainer>
    </Frame>
  );
}

/** Precision-recall curve with its band and the prevalence baseline. */
export function PrChart({ perf, color }: { perf: TaskPerformance; color: string }) {
  const data = perf.pr.map((p) => ({
    x: p.recall,
    y: p.precision,
    band: p.lo !== null && p.hi !== null ? ([p.lo, p.hi] as [number, number]) : null,
  }));
  return (
    <Frame
      title="Precision and recall"
      summary={`Precision-recall curve, AUPRC ${two(perf.auprc)}; a random model would score the prevalence, ${two(perf.prevalence)}.`}
      legend={
        <>
          <Swatch color={color} label={`AUPRC ${two(perf.auprc)}`} />
          <Swatch color={color} label="95% bootstrap band" band />
          <Dashed label={`Prevalence ${percentTerse(perf.prevalence)}`} />
        </>
      }
      table={
        <table className="w-full text-xs">
          <thead className="sticky top-0 bg-surface-2 text-left">
            <tr>
              <th className="px-2 py-1">Recall</th>
              <th className="px-2 py-1">Precision</th>
              <th className="px-2 py-1">95% band</th>
            </tr>
          </thead>
          <tbody>
            {data.map((d) => (
              <tr key={d.x} className="tnum border-t border-hairline">
                <td className="px-2 py-1">{two(d.x)}</td>
                <td className="px-2 py-1">{two(d.y)}</td>
                <td className="px-2 py-1">
                  {d.band ? `${two(d.band[0])} to ${two(d.band[1])}` : 'N/A'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      }
    >
      <ResponsiveContainer width="100%" height={260}>
        <ComposedChart data={data} margin={{ top: 6, right: 12, bottom: 4, left: 0 }}>
          {axes('Recall (sensitivity)', 'Precision')}
          <ReferenceLine y={perf.prevalence} stroke="var(--axis)" strokeDasharray="4 3" />
          <Area
            dataKey="band"
            stroke="none"
            fill={color}
            fillOpacity={0.18}
            isAnimationActive={false}
          />
          <Line dataKey="y" stroke={color} strokeWidth={2} dot={false} isAnimationActive={false} />
          <CurveTooltip xName="Recall" yName="Precision" />
        </ComposedChart>
      </ResponsiveContainer>
    </Frame>
  );
}

/** Reliability: mean predicted risk against the observed rate, per bin. */
export function ReliabilityChart({ perf, color }: { perf: TaskPerformance; color: string }) {
  const bins = perf.reliability.bins.filter(
    (b): b is typeof b & { meanPredicted: number; observed: number } =>
      b.n > 0 && b.meanPredicted !== null && b.observed !== null,
  );
  const data = bins.map((b) => ({ x: b.meanPredicted, y: b.observed, n: b.n, lo: b.lo, hi: b.hi }));
  return (
    <Frame
      title="Reliability"
      summary={`Reliability diagram: expected calibration error ${two(perf.reliability.ece)}. Points on the diagonal are perfectly calibrated.`}
      legend={
        <>
          <Swatch color={color} label={`Calibration error ${two(perf.reliability.ece)}`} />
          <Dashed label="Perfect calibration" />
        </>
      }
      table={
        <table className="w-full text-xs">
          <thead className="sticky top-0 bg-surface-2 text-left">
            <tr>
              <th className="px-2 py-1">Predicted range</th>
              <th className="px-2 py-1">Stays</th>
              <th className="px-2 py-1">Mean predicted</th>
              <th className="px-2 py-1">Observed</th>
            </tr>
          </thead>
          <tbody>
            {perf.reliability.bins.map((b) => (
              <tr key={b.lo} className="tnum border-t border-hairline">
                <td className="px-2 py-1">
                  {percentTerse(b.lo)} to {percentTerse(b.hi)}
                </td>
                <td className="px-2 py-1">{b.n}</td>
                <td className="px-2 py-1">{two(b.meanPredicted)}</td>
                <td className="px-2 py-1">{two(b.observed)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      }
    >
      <ResponsiveContainer width="100%" height={260}>
        <ComposedChart data={data} margin={{ top: 6, right: 12, bottom: 4, left: 0 }}>
          {axes('Mean predicted risk', 'Observed rate')}
          <ReferenceLine
            segment={[
              { x: 0, y: 0 },
              { x: 1, y: 1 },
            ]}
            stroke="var(--axis)"
            strokeDasharray="4 3"
          />
          <Line dataKey="y" stroke={color} strokeWidth={2} dot={false} isAnimationActive={false} />
          <Scatter
            dataKey="y"
            fill={color}
            stroke="var(--surface-1)"
            strokeWidth={2}
            shape="circle"
            isAnimationActive={false}
          />
          <Tooltip
            cursor={false}
            content={({ active, payload }) => {
              const p = payload?.[0]?.payload as (typeof data)[number] | undefined;
              if (!active || !p) return null;
              return (
                <Shell>
                  <div className="text-ink-secondary">
                    Predicted {percentTerse(p.lo)} to {percentTerse(p.hi)}
                  </div>
                  <div className="tnum font-medium text-ink">
                    Mean predicted {two(p.x)}, observed {two(p.y)}
                  </div>
                  <div className="tnum text-ink-muted">{p.n} stays</div>
                </Shell>
              );
            }}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </Frame>
  );
}
