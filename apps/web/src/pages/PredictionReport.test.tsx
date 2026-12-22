import type { Prediction } from '@pneumovision/shared';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { describe, expect, it, vi } from 'vitest';

import type * as ApiModule from '../lib/api.js';
import { PredictionReportPage } from './PredictionReport.js';

const { getData } = vi.hoisted(() => ({ getData: vi.fn() }));

vi.mock('../lib/api.js', async (importOriginal) => ({
  ...(await importOriginal<typeof ApiModule>()),
  getData,
}));

/** A synthetic pneumonia prediction as the fusion mode returns it. */
const prediction: Prediction = {
  id: '64b000000000000000000001',
  stayId: '64b000000000000000000002',
  task: 'pneumonia',
  cutoffTime: '2026-10-17T10:00:00.000Z',
  status: 'done',
  modelVersion: 'medpatch-r3:r3-fusion-001@a241114adabb,r3-fusion-002@294ad302c8ee',
  inputHash: 'x',
  latencyMs: 4170,
  requestedBy: null,
  inputsUsed: ['ehr', 'rr', 'dn'],
  excludedInputs: [],
  error: null,
  createdAt: '2026-10-17T10:00:05.000Z',
  result: {
    probability: 0.4123,
    unimodal: { ehr: 0.317, cxr: null, rr: 0.5, dn: 0.6 },
    joint: { high: 0.45, low: 0.35 },
    missingness: { vector: { ehr: true, cxr: false, rr: true, dn: true }, prediction: 0.2 },
    alphas: { high: 0.3, low: 0.2, miss: 0.1, ehr: 0.15, cxr: null, rr: 0.15, dn: 0.1 },
    confidence: {
      theta: 0.75,
      fractionAbove: { ehr: 0.5, cxr: null, rr: 0.6, dn: 0.7 },
      ehrTimesteps: null,
      cxrPatchGrid: null,
      noteSpans: null,
    },
    received: {
      ehr: { hours: 48, variablesPresent: ['Heart Rate'] },
      cxr: null,
      notes: [],
      mode: 'model',
    },
    sources: {
      fusion: 'trained',
      ehr: {
        kind: 'trained',
        model: 'EHR reader (LSTM), inside r3-fusion-002',
        testAuroc: null,
        confidence: null,
      },
      cxr: null,
      rr: { kind: 'trained', model: 'RR reader', testAuroc: null, confidence: null },
      dn: { kind: 'trained', model: 'DN reader', testAuroc: null, confidence: null },
    },
    fusionModel: {
      runId: 'r3-fusion-002',
      sha256: '294ad302c8ee',
      head: 'late',
      heads: { high: 0.45, low: 0.35, late: 0.4123, combined: 0.404, less_combined: 0.431 },
      bertModelName: 'dmis-lab/biobert-v1.1',
      theta: 0.75,
      modalities: ['EHR', 'CXR', 'RR', 'DN'],
      calibrated: false,
      notes: ['Probability is the raw sigmoid of the late head: an uncalibrated probability.'],
      standalone: 'installed',
      internals: {
        votes: {
          ehr: { logit: 14.2, probability: 1 },
          cxr: null,
          rr: { logit: 9.1, probability: 0.9999 },
          dn: { logit: 11.0, probability: 1 },
        },
        high: { logit: -0.2, probability: 0.45 },
        low: { logit: -0.62, probability: 0.35 },
        missingness: { logit: -31.5, probability: 0 },
      },
    },
  },
};

type FusionModelOverrides = Partial<NonNullable<NonNullable<Prediction['result']>['fusionModel']>>;

function withFusionModel(overrides: FusionModelOverrides): Prediction {
  const result = prediction.result!;
  return {
    ...prediction,
    result: { ...result, fusionModel: { ...result.fusionModel!, ...overrides } },
  };
}

const stay = {
  id: prediction.stayId,
  patientId: '665f1c2b9a1e4c0012345699',
  ward: 'ICU',
  bedLabel: '7',
  admittedAt: '2026-10-16T08:00:00.000Z',
  dischargedAt: null,
  status: 'active',
  availability: { ehr: true, cxr: false, notes: true },
  patient: {
    id: '665f1c2b9a1e4c0012345699',
    pseudoId: 'PV-123456',
    name: 'Synthetic Patient',
    demographics: { age: 64, sex: 'F' },
    createdAt: '2026-10-16T08:00:00.000Z',
  },
  latestPredictions: {},
  openAlertCount: 0,
};

function renderReport(data: Prediction = prediction) {
  getData.mockImplementation((url: string) => {
    if (url.startsWith('/predictions/')) return Promise.resolve(data);
    if (url.endsWith('/images') || url.endsWith('/notes')) return Promise.resolve([]);
    if (url.startsWith('/stays/')) return Promise.resolve(stay);
    return new Promise(() => {});
  });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[`/predictions/${prediction.id}`]}>
        <Routes>
          <Route path="/predictions/:predictionId" element={<PredictionReportPage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe('PredictionReportPage, as a doctor reads it', () => {
  it('shows the risk without any model internals', async () => {
    renderReport();
    expect(await screen.findByText('Analysis result')).toBeInTheDocument();
    // Once on screen and once on the (print-only) sheet.
    expect(screen.getAllByText('41.2%').length).toBeGreaterThan(0);
    for (const technical of [
      /r3-fusion/,
      /MedPatch/,
      /AUROC/,
      /Latency/,
      /Model details/,
      /[Uu]ncalibrated/,
      /Standalone reader/,
      /sha256/,
      /dmis-lab/,
    ]) {
      expect(screen.queryByText(technical)).toBeNull();
    }
  });

  it('shows what each input suggests on its own', async () => {
    renderReport();
    await screen.findByText('Analysis result');
    expect(screen.getByText('31.7%')).toBeInTheDocument(); // EHR on its own, not the 100% vote
    expect(screen.getByText('What the result relied on')).toBeInTheDocument();
  });

  it("never shows an older result's fusion votes as per-source scores", async () => {
    renderReport(withFusionModel({ standalone: null, internals: null }));
    await screen.findByText('Analysis result');
    expect(screen.queryByText('31.7%')).toBeNull();
    expect(screen.getAllByText('Used in the result').length).toBeGreaterThan(0);
  });

  it('prints one sheet with patient, task, risk, inputs, date, doctor and comment', async () => {
    renderReport({ ...prediction, requestedByName: 'Dr Synthetic', comment: 'Recheck in 6 h.' });
    await screen.findByText('Analysis result');
    const sheet = await screen.findByText('Analysis report');
    const article = sheet.closest('article')!;
    expect(article).toHaveTextContent('PV-123456');
    expect(article).toHaveTextContent('Synthetic Patient');
    expect(article).toHaveTextContent('41.2%');
    expect(article).toHaveTextContent('Dr Synthetic');
    expect(article).toHaveTextContent('Recheck in 6 h.');
    expect(article).toHaveTextContent(/Inputs used.*Vitals, Radiology report/);
    expect(article).not.toHaveTextContent(/r3-fusion|AUROC|sha256/);
  });

  it('labels maps the model did not really compute as Simulated', async () => {
    const result = prediction.result!;
    renderReport({
      ...prediction,
      result: {
        ...result,
        confidence: {
          ...result.confidence,
          ehrTimesteps: Array.from({ length: 48 }, () => 0.8),
        },
      },
    });
    await screen.findByText('Where the model was confident');
    // Fusion mode: the service simulates every map.
    expect(screen.getAllByText('Simulated').length).toBeGreaterThan(0);
    expect(screen.getByText(/are illustrations/)).toBeInTheDocument();
  });

  it('shows a real reader map without the Simulated label', async () => {
    const result = prediction.result!;
    renderReport({
      ...prediction,
      result: {
        ...result,
        fusionModel: null,
        sources: {
          ...result.sources!,
          fusion: 'average',
          ehr: {
            kind: 'trained',
            model: 'EHR reader',
            testAuroc: null,
            confidence: 'uncalibrated',
          },
        },
        confidence: {
          ...result.confidence,
          ehrTimesteps: Array.from({ length: 48 }, () => 0.8),
        },
      },
    });
    await screen.findByText('Where the model was confident');
    expect(screen.queryByText('Simulated')).toBeNull();
  });
});
