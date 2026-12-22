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
    <svg width="18" height="14" viewBox="0 0 18 14" aria-hidden="true" className="flex-none">
      {[1, 2, 3, 4].map((n) => (
        <rect
          key={n}
          x={(n - 1) * 5}
          y={14 - (2 + n * 3)}
          width="3"
          height={2 + n * 3}
          fill={n <= level ? 'var(--steps-on, ' + band.cssVar + ')' : 'var(--steps-off)'}
        />
      ))}
    </svg>
  );
}

/**
 * Headline gauge: a semicircular arc plus the number and the band word.
 *
 * The arc is the magnitude channel and the label is the identity channel;
 * neither is load-bearing on its own.
 */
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
  const value = probability ?? 0;

  // Semicircle from 180° to 0°.
  const radius = 54;
  const circumference = Math.PI * radius;
  const dash = circumference * value;

  return (
    <figure className="flex flex-col items-center gap-1">
      <svg
        viewBox="0 0 140 82"
        className="h-[82px] w-[140px]"
        role="img"
        aria-label={`${label}: ${percent(probability)} (${band.label})`}
      >
        <path
          d="M 16 70 A 54 54 0 0 1 124 70"
          fill="none"
          stroke="var(--grid)"
          strokeWidth="11"
          strokeLinecap="round"
        />
        {probability !== null && (
          <path
            d="M 16 70 A 54 54 0 0 1 124 70"
            fill="none"
            stroke={band.cssVar}
            strokeWidth="11"
            strokeLinecap="round"
            strokeDasharray={`${dash} ${circumference}`}
          />
        )}
        <text
          x="70"
          y="60"
          textAnchor="middle"
          className="tnum fill-[var(--text-primary)] text-[22px] font-semibold"
        >
          {percent(probability)}
        </text>
      </svg>
      <figcaption className="text-center">
        <div className="text-sm font-medium text-ink">{label}</div>
        {probability === null ? (
          <div className="mt-0.5 text-xs text-ink-muted">Not scored</div>
        ) : (
          <div
            className="mt-0.5 flex items-center justify-center gap-1 text-xs"
            style={{ color: band.inkVar }}
          >
            <span aria-hidden="true">{band.icon}</span>
            <span className="font-medium">{band.label}</span>
          </div>
        )}
        {sublabel && <div className="mt-0.5 text-xs text-ink-muted">{sublabel}</div>}
      </figcaption>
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
