import type { Prediction } from '@pneumovision/shared';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen } from '@testing-library/react';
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

function renderReport(data: Prediction = prediction) {
  getData.mockImplementation((url: string) =>
    url.startsWith('/predictions/') ? Promise.resolve(data) : new Promise(() => {}),
  );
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

describe('PredictionReportPage in fusion mode', () => {
  it('names the trained MedPatch run and calls the probability uncalibrated', async () => {
    renderReport();
    expect(await screen.findByText(/MedPatch fusion \(Round 3, run r3-fusion-002\)/)).toBeVisible();
    expect(screen.getAllByText('Uncalibrated probability').length).toBeGreaterThan(0);
    expect(screen.queryByText('Calibrated')).toBeNull();
  });

  it('keeps every head and the run in a collapsible "Model details"', async () => {
    renderReport();
    const summary = await screen.findByText('Model details');
    fireEvent.click(summary);
    expect(screen.getByText(/Late fusion \(chosen on validation\)/)).toBeInTheDocument();
    expect(screen.getByText(/r3-fusion-002 · sha256 294ad302c8ee/)).toBeInTheDocument();
    expect(screen.getByText('dmis-lab/biobert-v1.1')).toBeInTheDocument();
    expect(screen.getByText('Mean of high and late')).toBeInTheDocument();
  });

  it('does not show simulated token-confidence shares as model output', async () => {
    renderReport();
    await screen.findByText('Model details');
    expect(screen.queryByText('Above threshold')).toBeNull();
    expect(screen.getByText(/this model does not report it yet/)).toBeInTheDocument();
  });

  it('shows the standalone Round 1 readers under "By source", labelled uncalibrated', async () => {
    renderReport();
    await screen.findByText('Model details');
    expect(screen.getAllByText(/Standalone reader \(Round 1\)/).length).toBe(3);
    expect(screen.getAllByText('· uncalibrated').length).toBe(3);
    expect(screen.getByText('31.7%')).toBeInTheDocument(); // EHR standalone, not the 100% vote
  });

  it('moves the fusion votes, joint and missingness heads into Model details', async () => {
    renderReport();
    fireEvent.click(await screen.findByText('Model details'));
    expect(
      screen.getByText('Inside the MedPatch fusion (late-fusion votes — not probabilities)'),
    ).toBeInTheDocument();
    expect(screen.getByText('EHR vote')).toBeInTheDocument();
    expect(screen.getByText('14.20')).toBeInTheDocument();
    expect(screen.getByText('Missingness head')).toBeInTheDocument();
    expect(screen.getByText(/sees only which\s+inputs are present/)).toBeInTheDocument();
    expect(screen.queryByText('High confidence')).toBeNull();
    expect(screen.queryByText('Missingness branch')).toBeNull();
  });

  it('says so when the standalone readers are not installed', async () => {
    renderReport(withFusionModel({ standalone: 'not-installed' }));
    await screen.findByText('Model details');
    expect(screen.getAllByText('Standalone readers not installed').length).toBe(3);
  });

  it("never shows an older result's fusion votes as per-source scores", async () => {
    renderReport(withFusionModel({ standalone: null, internals: null }));
    await screen.findByText('Model details');
    expect(screen.getAllByText(/Older result: no standalone score/).length).toBe(3);
    expect(screen.queryByText('31.7%')).toBeNull();
  });
});
