import type { Modality, Prediction, StayDetail } from '@pneumovision/shared';

import { LogoMark } from '../../components/Logo.jsx';
import { percent } from '../../lib/format.js';
import { riskBand } from '../../lib/risk.js';

/**
 * The printed analysis report (Print / save as PDF), laid out like a clinical
 * report: letterhead, patient block, a lab-style result table with reference
 * ranges, the data analysed, interpretation, clinician notes and sign-off.
 *
 * Hidden on screen; in print the screen view is hidden, so the PDF is exactly
 * this. `@page { margin: 0 }` (index.css) drops the browser's own header and
 * footer (date, URL, page count); the sheet supplies its own margins.
 * No model internals appear here (run ids, heads, hashes, AUROCs).
 */

export interface ReportSource {
  key: Modality;
  label: string;
  present: boolean;
  /** What this input suggests on its own; null when not shown. */
  estimate: number | null;
  /** Share of the result this input carried; null when unknown. */
  share: number | null;
}

const NAVY = '#1f3a5f';
const RULE = '#c9d1db';

const BANDS = [
  { label: 'Low', icon: '●', range: 'below 25%', from: 0, to: 0.25 },
  { label: 'Moderate', icon: '◆', range: '25% to 49.9%', from: 0.25, to: 0.5 },
  { label: 'High', icon: '▲', range: '50% to 69.9%', from: 0.5, to: 0.7 },
  { label: 'Critical', icon: '■', range: '70% and above', from: 0.7, to: 1 },
] as const;

const BAND_FILL: Record<string, string> = {
  Low: 'var(--status-good)',
  Moderate: 'var(--status-warning)',
  High: 'var(--status-serious)',
  Critical: 'var(--status-critical)',
};

const TASK_TEXT = {
  mortality: {
    title: 'In-hospital mortality risk',
    window: 'Most recent 48 hours of data before the analysis',
    outcome: 'in-hospital mortality',
  },
  pneumonia: {
    title: 'Pneumonia risk',
    window: 'First 48 hours of the ICU stay',
    outcome: 'pneumonia',
  },
} as const;

/** "22 Dec 2026, 18:56": unambiguous, with the year, as a record needs. */
function fullDate(iso: string | null | undefined): string {
  if (!iso) return 'Not recorded';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return 'Not recorded';
  return d.toLocaleString('en-GB', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function joinNames(names: string[]): string {
  if (names.length <= 1) return names[0] ?? '';
  return `${names.slice(0, -1).join(', ')} and ${names.at(-1)}`;
}

function SectionTitle({ children }: { children: React.ReactNode }) {
  return (
    <h2
      className="mb-2 mt-5 border-b pb-1 text-[8.5pt] font-bold uppercase tracking-[0.12em]"
      style={{ color: NAVY, borderColor: NAVY }}
    >
      {children}
    </h2>
  );
}

function Field({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex gap-2 py-[3px]">
      <dt className="w-[34mm] shrink-0 text-[8.5pt] text-[#55606e]">{label}</dt>
      <dd className="text-[9.5pt] font-medium">{value}</dd>
    </div>
  );
}

export function PrintReport({
  prediction,
  stay,
  sources,
  missing,
}: {
  prediction: Prediction;
  stay: StayDetail | undefined;
  sources: ReportSource[];
  missing: string[];
}) {
  const result = prediction.result!;
  const band = riskBand(result.probability);
  const task = TASK_TEXT[prediction.task];
  const patient = stay?.patient;
  const demographics = patient?.demographics;
  const reportId = `PV-R-${prediction.id.slice(-8).toUpperCase()}`;
  const received = result.received;
  const used = sources.filter((s) => s.present).map((s) => s.label.toLowerCase());
  const markerLeft = `${Math.min(99, Math.max(1, result.probability * 100))}%`;

  const detail = (key: Modality): string => {
    if (key === 'ehr' && received?.ehr) {
      return `${received.ehr.hours} of 48 hours charted, ${received.ehr.variablesPresent.length} of 17 variables`;
    }
    if (key === 'cxr' && received?.cxr) return 'One frontal radiograph';
    if (key === 'rr' || key === 'dn') {
      const n = received?.notes.filter((note) =>
        key === 'rr' ? note.type === 'radiology' : note.type === 'discharge',
      ).length;
      if (n) return `${n} report${n === 1 ? '' : 's'}`;
    }
    return 'Received';
  };

  return (
    <article
      aria-label="Printable analysis report"
      className="hidden bg-white px-[16mm] pb-[12mm] pt-[13mm] font-sans text-[9.5pt] leading-snug text-[#1a1f26] [print-color-adjust:exact] print:block"
    >
      {/* Letterhead */}
      <header className="flex items-start justify-between">
        <div className="flex items-center gap-3">
          <LogoMark size={34} />
          <div>
            <div className="text-[15pt] font-extrabold tracking-[-0.01em]" style={{ color: NAVY }}>
              PneumoVision
            </div>
            <div className="text-[8.5pt] text-[#55606e]">Clinical decision support</div>
          </div>
        </div>
        <div className="text-right">
          <div className="text-[12pt] font-bold" style={{ color: NAVY }}>
            Risk Assessment Report
          </div>
          <div className="mt-0.5 text-[8.5pt] text-[#55606e]">
            Report no. <span className="font-semibold text-[#1a1f26]">{reportId}</span>
          </div>
          <div className="text-[8.5pt] text-[#55606e]">
            Issued {fullDate(new Date().toISOString())}
          </div>
        </div>
      </header>
      <div className="mt-3 h-[3px]" style={{ background: NAVY }} />

      {/* Patient and request */}
      <section
        className="mt-4 grid grid-cols-2 gap-x-8 rounded-[3px] border px-4 py-3"
        style={{ borderColor: RULE }}
      >
        <dl>
          <Field label="Patient name" value={patient?.name ?? 'Not recorded'} />
          <Field label="Patient ID" value={patient?.pseudoId ?? 'Not recorded'} />
          <Field
            label="Age / Sex"
            value={
              demographics
                ? `${demographics.age} years / ${demographics.sex === 'F' ? 'Female' : 'Male'}`
                : 'Not recorded'
            }
          />
          <Field
            label="Location"
            value={stay && stay.status !== 'adhoc' ? `ICU, bed ${stay.bedLabel}` : 'Not recorded'}
          />
        </dl>
        <dl>
          <Field label="Requesting doctor" value={prediction.requestedByName ?? 'Not recorded'} />
          <Field
            label="Admitted"
            value={stay && stay.status !== 'adhoc' ? fullDate(stay.admittedAt) : 'Not recorded'}
          />
          <Field label="Analysed" value={fullDate(prediction.createdAt)} />
          <Field label="Data window" value={task.window} />
        </dl>
      </section>

      {/* Result */}
      <SectionTitle>Result</SectionTitle>
      <table className="w-full border-collapse text-[9.5pt]">
        <thead>
          <tr className="text-left text-[8pt] uppercase tracking-[0.06em] text-[#55606e]">
            <th className="border-b py-1.5 pr-3 font-semibold" style={{ borderColor: RULE }}>
              Assessment
            </th>
            <th className="border-b py-1.5 pr-3 font-semibold" style={{ borderColor: RULE }}>
              Result
            </th>
            <th className="border-b py-1.5 pr-3 font-semibold" style={{ borderColor: RULE }}>
              Category
            </th>
            <th className="border-b py-1.5 font-semibold" style={{ borderColor: RULE }}>
              Reference
            </th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td className="py-2.5 pr-3 align-top font-semibold">{task.title}</td>
            <td className="tnum py-2.5 pr-3 align-top text-[16pt] font-bold leading-none">
              {percent(result.probability)}
            </td>
            <td className="py-2.5 pr-3 align-top">
              <span
                className="inline-flex items-center gap-1.5 rounded-[3px] border px-2 py-0.5 text-[9.5pt] font-bold"
                style={{ borderColor: band.cssVar, color: band.inkVar }}
              >
                <span aria-hidden="true">{band.icon}</span>
                {band.label.toUpperCase()}
              </span>
            </td>
            <td className="py-2.5 align-top text-[8.5pt] leading-[1.45] text-[#55606e]">
              {BANDS.map((b) => (
                <div key={b.label}>
                  <span aria-hidden="true">{b.icon} </span>
                  {b.label}: {b.range}
                </div>
              ))}
            </td>
          </tr>
        </tbody>
      </table>

      {/* Risk scale */}
      <div className="mt-2">
        <div className="relative h-[9px] w-full overflow-hidden rounded-[2px]">
          <div className="flex h-full w-full">
            {BANDS.map((b) => (
              <div
                key={b.label}
                className="h-full"
                style={{
                  width: `${(b.to - b.from) * 100}%`,
                  background: BAND_FILL[b.label],
                  opacity: 0.85,
                }}
              />
            ))}
          </div>
        </div>
        <div className="relative h-[14px]">
          <div
            className="absolute top-0 -translate-x-1/2 text-[9pt] leading-none"
            style={{ left: markerLeft, color: NAVY }}
            aria-hidden="true"
          >
            ▲
          </div>
        </div>
        <div className="tnum flex justify-between text-[7.5pt] text-[#55606e]">
          <span>0%</span>
          <span>25%</span>
          <span>50%</span>
          <span>70%</span>
          <span>100%</span>
        </div>
      </div>

      {/* Data analysed */}
      <SectionTitle>Data analysed</SectionTitle>
      <table className="w-full border-collapse text-[9pt]">
        <thead>
          <tr className="text-left text-[8pt] uppercase tracking-[0.06em] text-[#55606e]">
            {['Input', 'Status', 'Details', 'On its own', 'Weight in result'].map((h) => (
              <th
                key={h}
                className="border-b py-1.5 pr-3 font-semibold"
                style={{ borderColor: RULE }}
              >
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sources.map((s) => {
            const own = s.estimate === null ? null : riskBand(s.estimate);
            return (
              <tr key={s.key} className="border-b" style={{ borderColor: RULE }}>
                <td className="py-1.5 pr-3 font-medium">{s.label}</td>
                <td className="py-1.5 pr-3">{s.present ? 'Analysed' : 'Not provided'}</td>
                <td className="py-1.5 pr-3 text-[#55606e]">{s.present ? detail(s.key) : 'None'}</td>
                <td className="tnum py-1.5 pr-3">
                  {s.present && s.estimate !== null && own
                    ? `${percent(s.estimate)} (${own.label.toLowerCase()})`
                    : 'N/A'}
                </td>
                <td className="tnum py-1.5">
                  {s.present && s.share !== null ? percent(s.share) : 'N/A'}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>

      {/* Interpretation */}
      <SectionTitle>Interpretation</SectionTitle>
      <p className="text-[9.5pt] leading-[1.55]">
        The estimated risk of {task.outcome} is <strong>{percent(result.probability)}</strong>, in
        the <strong>{band.label.toLowerCase()}</strong> risk category. The estimate is based on{' '}
        {used.length ? joinNames(used) : 'no inputs'}.
        {missing.length > 0 && (
          <>
            {' '}
            {joinNames(missing)} {missing.length === 1 ? 'was' : 'were'} not provided; the result
            relies on the remaining inputs and should be read with that in mind.
          </>
        )}
      </p>

      {/* Clinician notes */}
      <SectionTitle>Clinician notes</SectionTitle>
      {prediction.comment ? (
        <p className="whitespace-pre-wrap text-[9.5pt] leading-[1.55]">{prediction.comment}</p>
      ) : (
        <div aria-hidden="true">
          {[0, 1, 2].map((i) => (
            <div key={i} className="h-[8mm] border-b" style={{ borderColor: RULE }} />
          ))}
        </div>
      )}

      {/* Sign-off */}
      <section className="mt-8 grid grid-cols-3 gap-8 text-[8.5pt] text-[#55606e]">
        {['Reviewed by', 'Signature', 'Date'].map((label) => (
          <div key={label}>
            <div className="h-[9mm] border-b border-[#1a1f26]" />
            <div className="mt-1">{label}</div>
          </div>
        ))}
      </section>

      {/* Footer */}
      <footer
        className="mt-8 border-t pt-2 text-[7.5pt] leading-[1.5] text-[#55606e]"
        style={{ borderColor: RULE }}
      >
        <p>
          <strong className="text-[#1a1f26]">For clinical decision support only.</strong> This
          report is generated by PneumoVision, a research prototype. It is not a diagnosis and must
          be interpreted together with the clinical picture by a qualified clinician.
        </p>
        <div className="mt-1 flex justify-between">
          <span>Report no. {reportId}</span>
          <span>Page 1 of 1</span>
        </div>
      </footer>
    </article>
  );
}
