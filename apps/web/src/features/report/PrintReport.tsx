import type { Modality, Prediction, StayDetail } from '@pneumovision/shared';

import { LogoMark } from '../../components/Logo.jsx';
import { percent } from '../../lib/format.js';
import { riskBand } from '../../lib/risk.js';

/**
 * The printed analysis report (Print / save as PDF), laid out like a clinical
 * report: letterhead, patient block, the result with its reference ranges and
 * scale, the data analysed, interpretation, clinician notes and sign-off.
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

/*
 * Fixed colours, not theme tokens: paper is white, so a report printed from
 * the dark theme must look the same as one printed from the light theme.
 */
const INK = '#0a131c';
const MUTED = '#4a5865';
const RULE = '#d3dae1';
const PANEL = '#f0f3f6';
const COBALT = '#1446c8';

/** `fill` is for bars and blocks; `ink` is dark enough for type on white. */
const BANDS = [
  { label: 'Low', range: 'below 25%', from: 0, to: 0.25, fill: '#1d8a4a', ink: '#17703c' },
  {
    label: 'Moderate',
    range: '25% to 49.9%',
    from: 0.25,
    to: 0.5,
    fill: '#c27c00',
    ink: '#8a5800',
  },
  { label: 'High', range: '50% to 69.9%', from: 0.5, to: 0.7, fill: '#d9541e', ink: '#b03f10' },
  { label: 'Critical', range: '70% and above', from: 0.7, to: 1, fill: '#c4161f', ink: '#b3141d' },
] as const;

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
    <h2 className="mb-1.5 mt-[6mm] font-display text-[14pt] font-bold leading-none">{children}</h2>
  );
}

function Field({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex gap-2 py-[2.5px]">
      <dt className="w-[31mm] shrink-0" style={{ color: MUTED }}>
        {label}
      </dt>
      <dd className="font-semibold">{value}</dd>
    </div>
  );
}

/** The app's level meter: four rising bars, filled up to the band. */
function Meter({ level, colour }: { level: number; colour: string }) {
  return (
    <svg width="15" height="12" viewBox="0 0 18 14" aria-hidden="true" className="flex-none">
      {BANDS.map((b, i) => (
        <rect
          key={b.label}
          x={i * 4.75}
          y={14 - (5 + i * 3)}
          width="3.5"
          height={5 + i * 3}
          rx="0.75"
          fill={i <= level ? colour : RULE}
        />
      ))}
    </svg>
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
  const level = BANDS.findIndex((b) => b.label === band.label);
  const tone = BANDS[level] ?? BANDS[0];
  const task = TASK_TEXT[prediction.task];
  const patient = stay?.patient;
  const demographics = patient?.demographics;
  const reportId = `PV-R-${prediction.id.slice(-8).toUpperCase()}`;
  const received = result.received;
  const used = sources
    .filter((s) => s.present)
    .map((s) => s.label.charAt(0).toLowerCase() + s.label.slice(1));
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
      className="hidden bg-white px-[16mm] pb-[10mm] pt-[13mm] font-sans text-[10.5pt] leading-snug [print-color-adjust:exact] print:block"
      style={{ color: INK }}
    >
      {/* Letterhead */}
      <header className="flex items-start justify-between">
        <div className="flex items-center gap-3">
          <LogoMark size={40} />
          <div>
            <div className="font-display text-[21pt] font-extrabold leading-none">
              Pneumo<span style={{ color: COBALT }}>Vision</span>
            </div>
            <div className="mt-1" style={{ color: MUTED }}>
              Clinical decision support
            </div>
          </div>
        </div>
        <div className="text-right" style={{ color: MUTED }}>
          <div className="font-display text-[15pt] font-bold leading-none" style={{ color: INK }}>
            Risk assessment report
          </div>
          <div className="mt-1.5">
            Report no. <span style={{ color: INK }}>{reportId}</span>
          </div>
          <div>Issued {fullDate(new Date().toISOString())}</div>
        </div>
      </header>

      {/* Patient and request */}
      <section
        className="mt-[6mm] grid grid-cols-2 gap-x-6 rounded-[14px] px-5 py-3"
        style={{ background: PANEL }}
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
      <section
        aria-label="Result"
        className="mt-[5mm] rounded-[14px] border px-5 pb-3 pt-4"
        style={{ borderColor: RULE }}
      >
        <div className="flex items-end justify-between gap-8">
          <div>
            <h2 className="font-semibold">{task.title}</h2>
            <div className="mt-2 flex items-end gap-4">
              <span className="font-display text-[54pt] font-extrabold leading-[0.8]">
                {percent(result.probability)}
              </span>
              <span
                className="inline-flex items-center gap-2 rounded-[10px] px-3 py-1.5 font-display text-[14pt] font-bold leading-none"
                style={
                  band.band === 'critical'
                    ? { background: tone.ink, color: '#ffffff' }
                    : { background: PANEL, color: tone.ink }
                }
              >
                <Meter level={level} colour={band.band === 'critical' ? '#ffffff' : tone.fill} />
                {band.label} risk
              </span>
            </div>
          </div>
          <table className="text-[9.5pt] leading-[1.5]">
            <caption className="text-left" style={{ color: MUTED }}>
              Reference ranges
            </caption>
            <tbody>
              {BANDS.map((b, i) => (
                <tr
                  key={b.label}
                  className={i === level ? 'font-bold' : undefined}
                  style={{ color: i === level ? INK : MUTED }}
                >
                  <th scope="row" className="pr-5 text-left font-[inherit]">
                    {b.label}
                  </th>
                  <td>{b.range}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Risk scale, drawn to the true width of each range */}
        <div className="relative mt-5" aria-hidden="true">
          <div className="flex gap-[3px]">
            {BANDS.map((b, i) => (
              <div
                key={b.label}
                className="h-[9px] rounded-full"
                style={{
                  width: `${(b.to - b.from) * 100}%`,
                  background: i === level ? b.fill : RULE,
                }}
              />
            ))}
          </div>
          <div
            className="absolute -top-[5px] h-[19px] w-[4px] -translate-x-1/2 rounded-[2px] outline outline-2 outline-white"
            style={{ left: markerLeft, background: INK }}
          />
        </div>
        <div className="relative mt-1.5 h-[13pt] text-[9pt]" style={{ color: MUTED }}>
          <span className="absolute left-0">0%</span>
          {[25, 50, 70].map((at) => (
            <span key={at} className="absolute -translate-x-1/2" style={{ left: `${at}%` }}>
              {at}%
            </span>
          ))}
          <span className="absolute right-0">100%</span>
        </div>
      </section>

      {/* Data analysed */}
      <SectionTitle>Data analysed</SectionTitle>
      <table className="w-full border-collapse">
        <thead>
          <tr className="text-left text-[9.5pt]" style={{ color: MUTED }}>
            {['Input', 'Details', 'On its own', 'Weight in result'].map((h) => (
              <th
                key={h}
                scope="col"
                className="border-b py-1.5 pr-3 font-normal"
                style={{ borderColor: RULE }}
              >
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sources.map((s) => {
            const own = s.present && s.estimate !== null ? riskBand(s.estimate) : null;
            const share = s.present ? s.share : null;
            return (
              <tr key={s.key} className="border-b" style={{ borderColor: RULE }}>
                <td className="py-2 pr-3 font-semibold">{s.label}</td>
                <td className="py-2 pr-3" style={{ color: MUTED }}>
                  {s.present ? detail(s.key) : 'Not provided'}
                </td>
                <td className="py-2 pr-3">
                  {own && s.estimate !== null ? (
                    <>
                      <strong>{percent(s.estimate)}</strong> {own.label}
                    </>
                  ) : (
                    'N/A'
                  )}
                </td>
                <td className="w-[46mm] py-2">
                  {share === null ? (
                    'N/A'
                  ) : (
                    <span className="flex items-center gap-3">
                      <span
                        className="h-[7px] flex-1 overflow-hidden rounded-full"
                        style={{ background: PANEL }}
                        aria-hidden="true"
                      >
                        <span
                          className="block h-full rounded-full"
                          style={{ width: `${share * 100}%`, background: COBALT }}
                        />
                      </span>
                      <span className="w-[11mm] text-right">{percent(share)}</span>
                    </span>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>

      {/* Interpretation */}
      <SectionTitle>Interpretation</SectionTitle>
      <p className="leading-[1.5]">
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
        <p className="whitespace-pre-wrap leading-[1.5]">{prediction.comment}</p>
      ) : (
        <div
          aria-hidden="true"
          className="h-[24mm] rounded-[14px] border"
          style={{ borderColor: RULE }}
        />
      )}

      {/* Sign-off */}
      <section
        className="mt-[5mm] grid break-inside-avoid grid-cols-3 gap-8"
        style={{ color: MUTED }}
      >
        {['Reviewed by', 'Signature', 'Date'].map((label) => (
          <div key={label}>
            <div className="h-[9mm] border-b" style={{ borderColor: INK }} />
            <div className="mt-1">{label}</div>
          </div>
        ))}
      </section>

      {/* Footer */}
      <footer
        className="mt-[6mm] flex break-inside-avoid items-end justify-between gap-10 border-t pt-2 text-[9pt] leading-[1.4]"
        style={{ borderColor: RULE, color: MUTED }}
      >
        <p>
          <strong style={{ color: INK }}>For clinical decision support only.</strong> This report is
          generated by PneumoVision, a research prototype. It is not a diagnosis and must be
          interpreted together with the clinical picture by a qualified clinician.
        </p>
        <span className="whitespace-nowrap">{reportId}</span>
      </footer>
    </article>
  );
}
