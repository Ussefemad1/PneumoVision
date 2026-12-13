import { Card, EmptyState } from '../components/ui.jsx';

const PENDING = 'Pending export';

type PerformanceRow = {
  task: string;
  setting: string;
  auroc: string;
  auprc: string;
  pvAuroc?: string;
  pvAuprc?: string;
};

const NOT_IN_PAPER = 'Not in paper';

const HEADLINE: PerformanceRow[] = [
  {
    task: 'Pneumonia, first 48 h (served)',
    setting: 'EHR + CXR + RR',
    auroc: NOT_IN_PAPER,
    auprc: NOT_IN_PAPER,
    pvAuroc: '0.8255',
    pvAuprc: '0.5250',
  },
  {
    task: 'Pneumonia (phenotype, whole stay)',
    setting: 'EHR + CXR',
    auroc: '0.820',
    auprc: '0.396',
  },
  {
    task: 'Pneumonia (phenotype, whole stay)',
    setting: 'All four sources',
    auroc: '0.902',
    auprc: '0.564',
    pvAuroc: '0.9001',
    pvAuprc: '0.5606',
  },
  { task: 'Respiratory failure', setting: 'All four sources', auroc: '0.902', auprc: '0.661' },
  { task: 'Clinical conditions (25)', setting: 'All four sources', auroc: '0.862', auprc: '0.614' },
  {
    task: '48 h mortality',
    setting: 'EHR + CXR + RR',
    auroc: '0.876',
    auprc: '0.558',
    pvAuroc: '0.8649',
    pvAuprc: '0.5397',
  },
];

const MEASURED_RUNS = [
  {
    task: '48 h mortality',
    run: 'r3-fusion-001',
    modalities: 'EHR · CXR · radiology reports',
    macroAuroc: '0.8649',
    macroAuprc: '0.5397',
    targetAuroc: '0.8649',
    aurocCi: '0.8504–0.8785',
    targetAuprc: '0.5397',
    auprcCi: '0.5019–0.5757',
  },
  {
    task: 'Pneumonia, first 48 h (class 21)',
    run: 'r3-fusion-001 · pneumonia-48h',
    modalities: 'EHR · CXR (RAD-DINO) · radiology reports (BioBERT + LoRA)',
    macroAuroc: '0.8000',
    macroAuprc: '0.5608',
    targetAuroc: '0.8255',
    aurocCi: '0.8111–0.8399',
    targetAuprc: '0.5250',
    auprcCi: '0.4914–0.5598',
  },
];

/** Round 1 readers of the served pneumonia model: test split, class 21. */
const PNEUMONIA_READERS: { source: string; encoder: string; auroc: string }[] = [
  { source: 'EHR', encoder: 'LSTM', auroc: '0.789' },
  { source: 'CXR', encoder: 'RAD-DINO (mean pooling)', auroc: '0.747' },
  { source: 'Radiology reports', encoder: 'BioBERT + LoRA', auroc: '0.803' },
];

const ABLATION_RESULTS = [
  {
    task: 'Mortality',
    mainAuroc: '0.8649',
    withoutAuroc: '0.8643',
    mainAuprc: '0.5397',
    withoutAuprc: '0.5396',
  },
  {
    task: 'Pneumonia, first 48 h',
    mainAuroc: '0.8255',
    withoutAuroc: '0.8256',
    mainAuprc: '0.5250',
    withoutAuprc: '0.5254',
  },
];

const SINGLE_SOURCE: { source: string; encoder: string; mortality: string; conditions: string }[] =
  [
    { source: 'EHR', encoder: 'LSTM', mortality: '0.861', conditions: '0.764' },
    { source: 'CXR', encoder: 'ViT', mortality: '0.723', conditions: '0.692' },
    { source: 'Radiology reports', encoder: 'BioBERT', mortality: '0.742', conditions: '0.776' },
    { source: 'Discharge notes', encoder: 'BioBERT', mortality: '—', conditions: '0.856' },
  ];

const PAPER_ABLATIONS: { removed: string; auroc: string; auprc: string }[] = [
  { removed: 'None (full MedPatch)', auroc: '0.876', auprc: '0.558' },
  { removed: 'Unimodal predictions', auroc: '0.850', auprc: '0.484' },
  { removed: 'Missingness module', auroc: '0.875', auprc: '0.552' },
  { removed: 'Calibration', auroc: '0.876', auprc: '0.557' },
  { removed: 'Confidence patching', auroc: '0.876', auprc: '0.549' },
];

export function ModelsPage() {
  return (
    <div className="flex flex-col gap-[22px]">
      <header>
        <h1 className="text-[28px] font-bold tracking-[-0.02em] text-ink">Models</h1>
        <p className="mt-1.5 text-ink-secondary">
          Round 3 model results alongside the MedPatch paper reference.
        </p>
      </header>

      <Card bodyClassName="flex flex-wrap items-center gap-8 p-6">
        <div className="min-w-[260px] flex-1">
          <div className="eyebrow">Active models · Round 3</div>
          <h2 className="mt-1.5 text-[22px] font-bold tracking-[-0.02em] text-ink">
            MedPatch confidence-guided fusion
          </h2>
          <p className="mt-1.5 text-sm text-ink-secondary">
            Mortality: r3-fusion-001 · Pneumonia (first 48 h): r3-fusion-001 (pneumonia-48h)
          </p>
        </div>
        <dl className="grid shrink-0 grid-cols-[auto_auto] gap-x-5 gap-y-2 text-[13px]">
          <dt className="text-ink-secondary">Confidence threshold θ</dt>
          <dd className="tnum text-ink">0.75</dd>
          <dt className="text-ink-secondary">Encoders</dt>
          <dd className="text-ink">
            Mortality: LSTM · ViT-Small · BioBERT
            <br />
            Pneumonia: LSTM · RAD-DINO · BioBERT + LoRA
          </dd>
          <dt className="text-ink-secondary">Selected head</dt>
          <dd className="text-ink">Late · validation-selected</dd>
          <dt className="text-ink-secondary">Probability status</dt>
          <dd className="text-ink">Uncalibrated</dd>
        </dl>
      </Card>

      <Card
        title="Performance · test split"
        subtitle="PneumoVision values come from the exported Round 3 result files. Paper values are read-only references from Al Jorf & Shamout (MLHC 2025)."
        bodyClassName="p-0"
      >
        <div className="w-full min-w-0 overflow-x-auto">
          <table className="w-full min-w-[760px] text-sm">
            <thead>
              <tr className="table-head">
                <th>Task</th>
                <th>Setting</th>
                <th>Paper · AUROC</th>
                <th>Paper · AUPRC</th>
                <th>PneumoVision · AUROC</th>
                <th>PneumoVision · AUPRC</th>
              </tr>
            </thead>
            <tbody>
              {HEADLINE.map((row) => (
                <tr
                  key={`${row.task}-${row.setting}`}
                  className="border-t border-hairline hover:bg-softer"
                >
                  <td className="px-3.5 py-3 pl-5 font-medium text-ink">{row.task}</td>
                  <td className="px-3.5 py-3 text-ink-secondary">{row.setting}</td>
                  <td className="tnum px-3.5 py-3 text-ink">{row.auroc}</td>
                  <td className="tnum px-3.5 py-3 text-ink">{row.auprc}</td>
                  <td className="tnum px-3.5 py-3 text-ink">{row.pvAuroc ?? PENDING}</td>
                  <td className="tnum px-3.5 py-3 pr-5 text-ink">{row.pvAuprc ?? PENDING}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card
        title="Round 3 · exported metrics"
        subtitle="Target-class metrics and macro metrics are reported separately. Confidence intervals are 95% bootstrap intervals for the target AUROC and AUPRC."
        bodyClassName="p-0"
      >
        <div className="w-full min-w-0 overflow-x-auto">
          <table className="w-full min-w-[980px] text-sm">
            <thead>
              <tr className="table-head">
                <th>Task · run</th>
                <th>Macro AUROC</th>
                <th>Macro AUPRC</th>
                <th>Target AUROC</th>
                <th>AUROC · 95% CI</th>
                <th>Target AUPRC</th>
                <th>AUPRC · 95% CI</th>
              </tr>
            </thead>
            <tbody>
              {MEASURED_RUNS.map((row) => (
                <tr key={row.task} className="border-t border-hairline hover:bg-softer">
                  <td className="px-3.5 py-3 pl-5">
                    <div className="font-medium text-ink">{row.task}</div>
                    <div className="mt-0.5 text-xs text-ink-secondary">{row.run}</div>
                    <div className="mt-1 text-xs text-ink-muted">{row.modalities}</div>
                  </td>
                  <td className="tnum px-3.5 py-3 text-ink">{row.macroAuroc}</td>
                  <td className="tnum px-3.5 py-3 text-ink">{row.macroAuprc}</td>
                  <td className="tnum px-3.5 py-3 text-ink">{row.targetAuroc}</td>
                  <td className="tnum px-3.5 py-3 text-ink-secondary">{row.aurocCi}</td>
                  <td className="tnum px-3.5 py-3 text-ink">{row.targetAuprc}</td>
                  <td className="tnum px-3.5 py-3 pr-5 text-ink-secondary">{row.auprcCi}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card title="Missingness-module ablation · Round 3" bodyClassName="p-0">
        <div className="w-full min-w-0 overflow-x-auto">
          <table className="w-full min-w-[720px] text-sm">
            <thead>
              <tr className="table-head">
                <th>Task</th>
                <th>Main · AUROC</th>
                <th>Without module · AUROC</th>
                <th>Main · AUPRC</th>
                <th>Without module · AUPRC</th>
              </tr>
            </thead>
            <tbody>
              {ABLATION_RESULTS.map((row) => (
                <tr key={row.task} className="border-t border-hairline hover:bg-softer">
                  <td className="px-3.5 py-3 pl-5 font-medium text-ink">{row.task}</td>
                  <td className="tnum px-3.5 py-3 text-ink">{row.mainAuroc}</td>
                  <td className="tnum px-3.5 py-3 text-ink">{row.withoutAuroc}</td>
                  <td className="tnum px-3.5 py-3 text-ink">{row.mainAuprc}</td>
                  <td className="tnum px-3.5 py-3 pr-5 text-ink">{row.withoutAuprc}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="px-5 py-3 text-xs text-ink-secondary">
          Removing the missingness module produces negligible changes in both tasks in these
          exports. The full ablation export is still needed to report the other component variants.
        </p>
      </Card>

      <Card
        title="Pneumonia, first 48 h · single-source readers"
        subtitle="The Round 1 readers the served pneumonia model is built from, on the test split, pneumonia class only."
        bodyClassName="p-0"
      >
        <div className="w-full min-w-0 overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="table-head">
                <th>Source</th>
                <th>Encoder</th>
                <th>Pneumonia AUROC</th>
              </tr>
            </thead>
            <tbody>
              {PNEUMONIA_READERS.map((row) => (
                <tr key={row.source} className="border-t border-hairline hover:bg-softer">
                  <td className="px-3.5 py-3 pl-5 font-medium text-ink">{row.source}</td>
                  <td className="px-3.5 py-3 text-ink-secondary">{row.encoder}</td>
                  <td className="tnum px-3.5 py-3 pr-5 text-ink">{row.auroc}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Single-source baselines (paper)" bodyClassName="p-0">
          <div className="w-full min-w-0 overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="table-head">
                  <th>Source</th>
                  <th>Encoder</th>
                  <th>Mortality AUROC</th>
                  <th>Conditions AUROC</th>
                </tr>
              </thead>
              <tbody>
                {SINGLE_SOURCE.map((row) => (
                  <tr key={row.source} className="border-t border-hairline hover:bg-softer">
                    <td className="px-3.5 py-3 pl-5 font-medium text-ink">{row.source}</td>
                    <td className="px-3.5 py-3 text-ink-secondary">{row.encoder}</td>
                    <td className="tnum px-3.5 py-3 text-ink">{row.mortality}</td>
                    <td className="tnum px-3.5 py-3 pr-5 text-ink">{row.conditions}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card title="Ablations · mortality (paper)" bodyClassName="p-0">
          <div className="w-full min-w-0 overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="table-head">
                  <th>Removed component</th>
                  <th>AUROC</th>
                  <th>AUPRC</th>
                </tr>
              </thead>
              <tbody>
                {PAPER_ABLATIONS.map((row) => (
                  <tr key={row.removed} className="border-t border-hairline hover:bg-softer">
                    <td className="px-3.5 py-3 pl-5 font-medium text-ink">{row.removed}</td>
                    <td className="tnum px-3.5 py-3 text-ink">{row.auroc}</td>
                    <td className="tnum px-3.5 py-3 pr-5 text-ink">{row.auprc}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>

      <Card>
        <EmptyState
          icon="◠"
          title="ROC / PR curves and reliability diagram"
          description="The current exports contain aggregate AUROC and AUPRC values only. Per-example predictions and validation probabilities are required to plot ROC/PR curves, reliability diagrams, and ECE without fabricating points."
        />
      </Card>
    </div>
  );
}
