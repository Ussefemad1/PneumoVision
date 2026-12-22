import { EHR_VARIABLES, EHR_WINDOW_HOURS } from '@pneumovision/shared';

import { cn } from '../../lib/cn.js';

/** Header-only vitals CSV with the exact column names the upload accepts. */
export function csvTemplate(): string {
  const header = ['hour', ...EHR_VARIABLES].map((v) => (v.includes(',') ? `"${v}"` : v));
  const blank = EHR_VARIABLES.map(() => '');
  // Rows from the earliest hour the window allows down to 0 (the latest hour).
  const rows = Array.from({ length: EHR_WINDOW_HOURS }, (_, i) =>
    [String(i - (EHR_WINDOW_HOURS - 1)), ...blank].join(','),
  );
  return `${[header.join(','), ...rows].join('\n')}\n`;
}

export const CSV_TEMPLATE_NAME = 'pneumovision-vitals-template.csv';

/** A download link for the template. A data: URL, so it needs no request. */
export function CsvTemplateLink({ className }: { className?: string }) {
  return (
    <a
      href={`data:text/csv;charset=utf-8,${encodeURIComponent(csvTemplate())}`}
      download={CSV_TEMPLATE_NAME}
      className={cn(
        'inline-flex h-10 items-center gap-2 rounded-control border border-hairline bg-surface-1 px-3.5 text-sm font-medium text-ink transition hover:bg-surface-3',
        className,
      )}
    >
      Download CSV template
    </a>
  );
}
