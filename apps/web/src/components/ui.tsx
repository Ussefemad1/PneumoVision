import type { ReactNode } from 'react';

import { cn } from '../lib/cn.js';
import { Icon, type IconName } from './icons.jsx';

/** Card shell used by every panel, so radius/border/padding stay consistent. */
export function Card({
  title,
  subtitle,
  actions,
  children,
  className,
  bodyClassName,
}: {
  title?: ReactNode | undefined;
  subtitle?: ReactNode | undefined;
  actions?: ReactNode | undefined;
  children: ReactNode;
  className?: string | undefined;
  bodyClassName?: string | undefined;
}) {
  return (
    <section className={cn('card', className)}>
      {(title ?? actions) && (
        <header className="flex min-h-[48px] flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-hairline px-4 py-3">
          <div className="min-w-0">
            {title && <h2 className="text-sm font-semibold leading-5 text-ink">{title}</h2>}
            {subtitle && <p className="mt-0.5 text-xs leading-4 text-ink-muted">{subtitle}</p>}
          </div>
          {actions && <div className="flex shrink-0 items-center gap-2">{actions}</div>}
        </header>
      )}
      <div className={cn('p-4', bodyClassName)}>{children}</div>
    </section>
  );
}

export function Button({
  variant = 'secondary',
  size = 'md',
  className,
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'primary' | 'secondary' | 'ghost' | 'danger' | undefined;
  size?: 'sm' | 'md' | undefined;
}) {
  return (
    <button
      {...props}
      className={cn(
        'inline-flex items-center justify-center gap-1.5 whitespace-nowrap rounded-control font-medium transition',
        'focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2',
        'focus-visible:outline-accent',
        'disabled:cursor-not-allowed disabled:opacity-50',
        size === 'sm'
          ? 'min-h-[30px] px-2.5 py-1 text-xs max-[599px]:min-h-11'
          : 'min-h-9 px-3.5 py-1.5 text-sm max-[599px]:min-h-11',
        variant === 'primary' &&
          'bg-accent text-accent-on shadow-card hover:bg-accent-hover active:translate-y-px',
        variant === 'secondary' &&
          'border border-hairline bg-surface-1 text-ink shadow-card hover:border-hairline-strong hover:bg-surface-hover',
        variant === 'ghost' && 'text-ink-secondary hover:bg-surface-hover hover:text-ink',
        variant === 'danger' &&
          'bg-status-critical text-accent-on hover:brightness-95 active:translate-y-px',
        className,
      )}
    />
  );
}

/** Loading placeholder. Mirrors the shape of what is coming, not a spinner. */
export function Skeleton({ className }: { className?: string | undefined }) {
  return <div className={cn('skeleton rounded-md', className)} aria-hidden="true" />;
}

export function SkeletonRows({
  rows = 5,
  className,
}: {
  rows?: number | undefined;
  className?: string | undefined;
}) {
  return (
    <div className={cn('space-y-2', className)} role="status" aria-label="Loading">
      {Array.from({ length: rows }, (_, i) => (
        <Skeleton key={i} className="h-10 w-full" />
      ))}
    </div>
  );
}

/**
 * Empty state. Always says *what* is missing and what would fill it — an
 * empty panel with no explanation looks broken.
 *
 * `icon` takes an icon name; older call sites pass a Unicode glyph, which maps
 * to a neutral SVG (DESIGN.md: no pictogram characters as icons).
 */
export function EmptyState({
  icon = 'inbox',
  title,
  description,
  action,
}: {
  icon?: string | undefined;
  title: string;
  description?: string | undefined;
  action?: ReactNode | undefined;
}) {
  const name: IconName =
    icon in ICONS_BY_GLYPH ? ICONS_BY_GLYPH[icon]! : isIconName(icon) ? icon : 'inbox';
  return (
    <div className="flex flex-col items-center justify-center gap-2 px-4 py-10 text-center">
      <div className="mb-1 grid h-10 w-10 place-items-center rounded-full border border-hairline bg-surface-3 text-ink-muted">
        <Icon name={name} size={18} />
      </div>
      <p className="text-sm font-medium text-ink">{title}</p>
      {description && <p className="max-w-sm text-xs text-ink-muted">{description}</p>}
      {action && <div className="mt-2">{action}</div>}
    </div>
  );
}

export function ErrorState({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: (() => void) | undefined;
}) {
  return (
    <div role="alert" className="flex flex-col items-center gap-2 px-4 py-10 text-center">
      <div className="mb-1 grid h-10 w-10 place-items-center rounded-full bg-[var(--chip-critical-bg)] text-status-ink-critical">
        <Icon name="alert" size={18} />
      </div>
      <p className="text-sm font-medium text-ink">Could not load this</p>
      <p className="max-w-sm text-xs text-ink-muted">{message}</p>
      {onRetry && (
        <Button size="sm" onClick={onRetry} className="mt-2">
          Try again
        </Button>
      )}
    </div>
  );
}

const ICONS_BY_GLYPH: Record<string, IconName> = {
  '○': 'inbox',
  '◷': 'history',
  '▤': 'note',
  '▣': 'xray',
  '◠': 'chart',
  '▷': 'play',
  '✓': 'check',
  '■': 'alert',
};

function isIconName(value: string): value is IconName {
  return /^[a-z]+$/.test(value);
}

export function Chip({
  children,
  className,
  title,
}: {
  children: ReactNode;
  className?: string | undefined;
  title?: string | undefined;
}) {
  return (
    <span
      title={title}
      className={cn(
        'inline-flex items-center gap-1 whitespace-nowrap rounded-full px-2 py-0.5 text-xs font-medium',
        className,
      )}
    >
      {children}
    </span>
  );
}

/** Label/value pair used across the report and stay headers. */
export function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs text-ink-muted">{label}</dt>
      <dd className="mt-0.5 truncate text-sm text-ink">{children}</dd>
    </div>
  );
}

/**
 * Single headline number. A plain <div>, not a <section>: only Card renders a
 * <section>, because the e2e suite scopes panels by section + heading and a
 * second one would widen or duplicate that match.
 */
export function Kpi({
  label,
  value,
  hint,
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode | undefined;
}) {
  return (
    <div className="card flex flex-col gap-2 p-4">
      <div className="eyebrow">{label}</div>
      <div className="tnum text-[28px] font-semibold leading-none tracking-[-0.02em] text-ink">
        {value}
      </div>
      {hint && <div className="text-xs text-ink-secondary">{hint}</div>}
    </div>
  );
}

/** Segmented single-choice control. Real radios, so arrow keys and SRs work. */
export function Segmented<T extends string>({
  value,
  onChange,
  options,
  ariaLabel,
  className,
}: {
  value: T;
  onChange: (value: T) => void;
  options: readonly { value: T; label: string }[];
  ariaLabel: string;
  className?: string | undefined;
}) {
  return (
    <div
      role="radiogroup"
      aria-label={ariaLabel}
      className={cn(
        'inline-flex flex-wrap gap-0.5 rounded-control border border-hairline bg-surface-3 p-0.5',
        className,
      )}
    >
      {options.map((option) => (
        <button
          key={option.value}
          role="radio"
          aria-checked={value === option.value}
          onClick={() => onChange(option.value)}
          className={cn(
            'h-8 rounded-[5px] px-3 text-[13px] transition max-[599px]:h-10',
            'focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent',
            value === option.value
              ? 'bg-surface-1 font-semibold text-ink shadow-card ring-1 ring-[var(--border)]'
              : 'font-medium text-ink-secondary hover:text-ink',
          )}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}
