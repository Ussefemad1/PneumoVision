import { ANALYZE_LIMITS, parseEhrCsv, type ParsedEhrCsv } from '@pneumovision/shared';

import { readText } from '../../lib/files.js';
import { Button } from '../../components/ui.jsx';
import { CsvTemplateLink } from './CsvTemplateLink.jsx';

/** Vitals come in as an uploaded CSV only: no hand-entered grid, no examples. */

export interface CsvState {
  file: File;
  parsed: ParsedEhrCsv | null;
  /** File-level problem: too big, unreadable, too many rows. */
  error: string | null;
}

const hourLabel = (offset: number) => (offset === 0 ? 'now' : `${offset} h`);

export function EhrPanel({
  csv,
  onCsv,
}: {
  csv: CsvState | null;
  onCsv: (csv: CsvState | null) => void;
}) {
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-surface-2 px-3 py-2.5 text-xs text-ink-secondary">
        <span>
          Start from the template: one row per hour, <code>hour</code> 0 is the latest. Leave a cell
          empty if nothing was charted.
        </span>
        <CsvTemplateLink />
      </div>
      <EhrCsv csv={csv} onCsv={onCsv} />
    </div>
  );
}

// ── CSV ──────────────────────────────────────────────────────────────────────

export async function readCsvFile(file: File): Promise<CsvState> {
  if (file.size > ANALYZE_LIMITS.ehrCsvBytes) {
    return { file, parsed: null, error: 'The CSV is larger than 1 MB.' };
  }
  const parsed = parseEhrCsv(await readText(file));
  const error =
    parsed.rows.length > ANALYZE_LIMITS.ehrRows
      ? `The CSV has ${parsed.rows.length} rows; at most ${ANALYZE_LIMITS.ehrRows} are accepted.`
      : null;
  return { file, parsed, error };
}

export function csvHasErrors(csv: CsvState | null): boolean {
  if (!csv) return false;
  return (
    csv.error !== null ||
    !csv.parsed ||
    csv.parsed.headerError !== null ||
    csv.parsed.rows.some((r) => r.errors.length > 0)
  );
}

function EhrCsv({ csv, onCsv }: { csv: CsvState | null; onCsv: (csv: CsvState | null) => void }) {
  return (
    <div>
      <label className="block">
        <input
          aria-label="EHR CSV file"
          type="file"
          accept=".csv,text/csv"
          className="block w-full text-xs"
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = '';
            if (!file) return;
            void readCsvFile(file).then(onCsv);
          }}
        />
      </label>

      {csv && (
        <div className="mt-3">
          <div className="flex items-center justify-between gap-2">
            <span className="truncate text-xs text-ink-secondary">{csv.file.name}</span>
            <Button size="sm" variant="ghost" onClick={() => onCsv(null)}>
              Remove
            </Button>
          </div>
          {csv.error && <p className="mt-1 text-xs text-status-critical">{csv.error}</p>}
          {csv.parsed?.headerError && (
            <p className="mt-1 text-xs text-status-critical">{csv.parsed.headerError.message}</p>
          )}
          {/* Rows are only listed when one needs fixing. */}
          {csv.parsed && csv.parsed.rows.some((r) => r.errors.length > 0) && (
            <div className="mt-2 max-h-64 overflow-auto rounded-lg border border-hairline">
              <table aria-label="CSV preview" className="w-full text-xs">
                <thead className="sticky top-0 bg-surface-2 text-left">
                  <tr>
                    <th scope="col" className="px-2 py-1">
                      Line
                    </th>
                    <th scope="col" className="px-2 py-1">
                      Time
                    </th>
                    <th scope="col" className="px-2 py-1">
                      Values
                    </th>
                    <th scope="col" className="px-2 py-1">
                      Status
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {csv.parsed.rows
                    .filter((r) => r.errors.length > 0)
                    .map((row) => (
                      <tr key={row.line} className="border-t border-hairline align-top">
                        <td className="px-2 py-1">Line {row.line}</td>
                        <td className="px-2 py-1">
                          {row.time === null
                            ? 'No time'
                            : 'hour' in row.time
                              ? hourLabel(row.time.hour)
                              : row.time.ts}
                        </td>
                        <td className="px-2 py-1">{Object.keys(row.values).length}</td>
                        <td className="px-2 py-1">
                          {row.errors.length === 0 ? (
                            <span className="text-status-good">
                              <span aria-hidden="true">✓</span> OK
                            </span>
                          ) : (
                            <ul className="text-status-critical">
                              {row.errors.map((err, i) => (
                                <li key={i}>
                                  <span aria-hidden="true">✕ </span>
                                  {err.message}
                                </li>
                              ))}
                            </ul>
                          )}
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
