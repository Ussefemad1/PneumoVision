import type { CSSProperties } from 'react';
import { percent } from '../lib/format.js';
import { riskBand } from '../lib/risk.js';
import { cn } from '../lib/cn.js';
import { Icon } from './icons.jsx';

/**
 * Risk presentation.
 *
 * Every component here pairs the status colour with a shape glyph and a word,
 * so the band survives greyscale printing and colour-vision deficiency.
 */

export function RiskBadge({
  probability,
  className,
}: {
  probability: number | null | undefined;
  className?: string | undefined;
}) {
  const band = riskBand(probability);
  if (probability === null || probability === undefined) {
    return (
      <span className={cn('text-ink-muted', className)} title="No analysis for this task yet">
        Not scored
      </span>
    );
  }
  return (
    <span className={cn('risk-mark', band.band === 'critical' && 'risk-mark-critical', className)}>
      <RiskSteps probability={probability} />
      <span className="tnum font-bold">{percent(probability)}</span>
      <span className="risk-mark-word">{band.label}</span>
    </span>
  );
}

const LEVEL = { low: 1, moderate: 2, high: 3, critical: 4 } as const;

/** Four rising bars, filled up to the band: the level reads without colour. */
export function RiskSteps({ probability }: { probability: number }) {
  const band = riskBand(probability);
  const level = LEVEL[band.band];
  return (
    <svg
      width="18"
      height="14"
      viewBox="0 0 18 14"
      aria-hidden="true"
      className="risk-steps flex-none"
    >
      {[1, 2, 3, 4].map((n) => (
        <rect
          key={n}
          x={(n - 1) * 5}
          y={14 - (2 + n * 3)}
          width="3"
          height={2 + n * 3}
          fill={n <= level ? `var(--steps-on, var(--step-${band.band}))` : 'var(--steps-off)'}
        />
      ))}
    </svg>
  );
}

const SCALE = ['Low', 'Moderate', 'High', 'Critical'] as const;

/**
 * The 0 to 100% scale with its four bands drawn at their real widths. The
 * marker travels to the score when it first appears; the number itself is
 * never animated, so no wrong value is ever on screen.
 */
export function RiskScale({ probability }: { probability: number }) {
  const band = riskBand(probability);
  return (
    <div className="risk-scale" aria-hidden="true">
      {SCALE.map((label) => (
        <span
          key={label}
          className="risk-scale-band"
          style={label === band.label ? { background: `var(--step-${band.band})` } : undefined}
        />
      ))}
      {SCALE.map((label) => (
        <small key={label} className={label === band.label ? 'font-bold text-ink' : undefined}>
          {label}
        </small>
      ))}
      <span
        className="risk-scale-pin"
        style={
          { left: `${probability * 100}%`, '--from': `${probability * -100}cqw` } as CSSProperties
        }
      />
    </div>
  );
}

/** Headline score for one task: what it is, the number, and the scale. */
export function RiskGauge({
  probability,
  label,
  sublabel,
}: {
  probability: number | null;
  label: string;
  sublabel?: string | undefined;
}) {
  const band = riskBand(probability);
  return (
    <figure
      role="img"
      aria-label={`${label}: ${percent(probability)}${probability === null ? '' : ` (${band.label})`}`}
      className="w-full"
    >
      <figcaption className="eyebrow">
        {label}
        {sublabel && <span className="ml-1.5 font-normal text-ink-muted">{sublabel}</span>}
      </figcaption>
      {probability === null ? (
        <p className="mt-2 text-ink-muted">Not scored</p>
      ) : (
        <>
          <p className="big-number mt-1 text-[64px]">{percent(probability)}</p>
          <RiskScale probability={probability} />
        </>
      )}
    </figure>
  );
}

/**
 * F5: modality availability badges.
 *
 * A present modality is a filled chip with a tick; a missing one is outlined
 * with a dash, so absence reads without colour.
 */
export function ModalityBadges({
  availability,
  className,
}: {
  availability: { ehr: boolean; cxr: boolean; notes: boolean };
  className?: string | undefined;
}) {
  const items = [
    { key: 'ehr', label: 'Vitals', icon: 'pulse', present: availability.ehr },
    { key: 'cxr', label: 'X-ray', icon: 'xray', present: availability.cxr },
    { key: 'notes', label: 'Notes', icon: 'note', present: availability.notes },
  ] as const;
  const missing = items
    .filter((item) => !item.present)
    .map((item) => (item.key === 'cxr' ? 'X-ray' : item.label.toLowerCase()));

  return (
    <span className={cn('inline-flex items-center gap-2.5 whitespace-nowrap', className)}>
      {items.map((item) => (
        <span
          key={item.key}
          role="img"
          aria-label={`${item.label}: ${item.present ? 'available' : 'not available'}`}
          title={`${item.label}: ${item.present ? 'available' : 'not available'}`}
          className={item.present ? 'text-ink' : 'input-missing'}
        >
          <Icon name={item.icon} size={18} />
        </span>
      ))}
      {missing.length > 0 && (
        <span className="text-xs text-ink-muted">No {missing.join(' or ')}</span>
      )}
    </span>
  );
}

/**
 * Sparkline: bare trend, no axes. One series, so no legend — the row it sits
 * in names it. Renders a dash when there is nothing to draw rather than an
 * empty box.
 */
export function Sparkline({
  values,
  width = 96,
  height = 26,
  ariaLabel,
}: {
  values: number[];
  width?: number | undefined;
  height?: number | undefined;
  ariaLabel?: string | undefined;
}) {
  if (values.length < 2) {
    return (
      <span className="text-xs text-ink-muted" title="Not enough scorings yet">
        No trend yet
      </span>
    );
  }

  const band = riskBand(values.at(-1));
  // Fixed 0–1 domain: a sparkline normalised per-row would make a stable
  // patient look as dramatic as a deteriorating one.
  const step = width / (values.length - 1);
  const y = (v: number) => height - 2 - v * (height - 4);
  const points = values.map((v, i) => `${i * step},${y(v)}`).join(' ');
  const last = values.at(-1)!;

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={ariaLabel ?? `Trend, latest ${percent(last)}`}
      className="overflow-visible"
    >
      <polyline
        points={points}
        fill="none"
        stroke={band.cssVar}
        strokeWidth="2"
        strokeLinejoin="round"
        strokeLinecap="round"
      />
      <circle
        cx={(values.length - 1) * step}
        cy={y(last)}
        r="3"
        fill={band.cssVar}
        stroke="var(--surface-1)"
        strokeWidth="1.5"
      />
    </svg>
  );
}
