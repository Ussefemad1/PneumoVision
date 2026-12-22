import { EHR_VARIABLES, EHR_WINDOW_HOURS } from '@pneumovision/shared';
import { Link } from 'react-router-dom';

import { RiskBadge } from '../components/risk.jsx';
import { CsvTemplateLink } from '../features/analyze/CsvTemplateLink.jsx';
import { Card } from '../components/ui.jsx';

/**
 * Onboarding and help: how to use the site, what the risk bands mean and what
 * inputs an analysis takes. Written for doctors first, and readable by anyone
 * reviewing the project.
 */

const BANDS: { probability: number; range: string; meaning: string }[] = [
  { probability: 0.1, range: 'Below 25%', meaning: 'Low estimated risk.' },
  { probability: 0.3, range: '25% to 49.9%', meaning: 'Moderate risk: worth watching.' },
  { probability: 0.6, range: '50% to 69.9%', meaning: 'High risk: review the patient.' },
  { probability: 0.8, range: '70% and above', meaning: 'Critical risk: review promptly.' },
];

const STEPS: { title: string; body: React.ReactNode }[] = [
  {
    title: 'Add your patient',
    body: (
      <>
        On <Link to="/patients?add=1">Patients</Link>, choose Add patient and enter their name, age,
        sex and bed. A patient ID (PV-123456) is created for them.
      </>
    ),
  },
  {
    title: 'Run an analysis',
    body: (
      <>
        Choose <Link to="/analyze/new">New analysis</Link>, pick the patient and the task, then add
        any of the inputs below. You need at least one.
      </>
    ),
  },
  {
    title: 'Read the result',
    body: 'The result shows the risk, its band and which inputs were used. Fewer inputs means a less certain estimate.',
  },
  {
    title: 'Follow the patient',
    body: 'Each patient page keeps every analysis, a chart comparing them over time and the change from the previous run. Add a comment to any analysis to record your reasoning.',
  },
  {
    title: 'Discharge',
    body: 'When a patient leaves, use Discharge on their page. They leave the overview but stay under Patients, Discharged, and can be readmitted.',
  },
];

export function HelpPage() {
  return (
    <div className="mx-auto flex w-full max-w-[960px] flex-col gap-[22px]">
      <header>
        <h1 className="text-[28px] font-bold tracking-[-0.02em] text-ink">Help</h1>
        <p className="mt-1.5 text-ink-secondary">
          How PneumoVision works, what its scores mean and what it needs from you.
        </p>
      </header>

      <Card title="What PneumoVision does">
        <div className="flex flex-col gap-3 text-sm text-ink">
          <p>PneumoVision estimates two risks for an ICU patient from the evidence you give it:</p>
          <ul className="flex list-disc flex-col gap-1.5 pl-5">
            <li>
              <span className="font-semibold">Pneumonia (first 48 h):</span> the chance the patient
              has pneumonia, judged from the first 48 hours of their stay.
            </li>
            <li>
              <span className="font-semibold">48-hour mortality:</span> the chance of in-hospital
              death, judged from the latest 48 hours of data.
            </li>
          </ul>
          <p className="note-info px-3 py-2 text-sm">
            It is a decision-support tool. A score supports your clinical judgement; it is not a
            diagnosis.
          </p>
        </div>
      </Card>

      <Card title="Getting started">
        <ol className="flex flex-col gap-3">
          {STEPS.map((step, i) => (
            <li key={step.title} className="flex gap-3">
              <span
                aria-hidden="true"
                className="grid h-7 w-7 flex-none place-items-center rounded-full bg-accent text-[13px] font-bold text-accent-on"
              >
                {i + 1}
              </span>
              <div className="text-sm">
                <div className="font-semibold text-ink">{step.title}</div>
                <div className="mt-0.5 text-ink-secondary [&_a]:font-semibold [&_a]:text-accent-ink [&_a]:underline">
                  {step.body}
                </div>
              </div>
            </li>
          ))}
        </ol>
      </Card>

      <Card
        title="Risk bands"
        subtitle="Every score is shown as a percentage with a band. Each band has its own symbol and label, so colour is never the only cue."
      >
        <ul className="grid gap-3 sm:grid-cols-2">
          {BANDS.map((band) => (
            <li
              key={band.range}
              className="flex items-center gap-3 rounded-xl bg-surface-2 px-3.5 py-3 text-sm"
            >
              <RiskBadge probability={band.probability} />
              <div>
                <div className="font-semibold text-ink">{band.range}</div>
                <div className="text-ink-secondary">{band.meaning}</div>
              </div>
            </li>
          ))}
        </ul>
      </Card>

      <Card
        title="Inputs an analysis takes"
        subtitle="Give whatever you have. Any one input is enough; each extra one makes the estimate more reliable."
      >
        <div className="flex flex-col gap-4 text-sm text-ink">
          <section>
            <h3 className="font-semibold">Chest X-ray</h3>
            <p className="mt-0.5 text-ink-secondary">One frontal radiograph, as JPEG or PNG.</p>
          </section>

          <section>
            <h3 className="font-semibold">Radiology report</h3>
            <p className="mt-0.5 text-ink-secondary">
              The written radiology report, pasted or uploaded as plain text.
            </p>
          </section>

          <section>
            <h3 className="font-semibold">Vitals (CSV upload)</h3>
            <p className="mt-0.5 text-ink-secondary">
              Up to {EHR_WINDOW_HOURS} hourly rows. The first column is <code>hour</code>: 0 is the
              latest hour, -1 the hour before, down to -{EHR_WINDOW_HOURS - 1}. The other columns
              use the variable names below, exactly as written. Leave a cell empty when nothing was
              charted that hour.
            </p>
            <ul className="mt-2 flex flex-wrap gap-1.5">
              {EHR_VARIABLES.map((v) => (
                <li
                  key={v}
                  className="rounded bg-surface-3 px-2 py-0.5 text-xs text-ink-secondary ring-1 ring-hairline"
                >
                  {v}
                </li>
              ))}
            </ul>
            <CsvTemplateLink className="mt-3" />
          </section>
        </div>
      </Card>
    </div>
  );
}
