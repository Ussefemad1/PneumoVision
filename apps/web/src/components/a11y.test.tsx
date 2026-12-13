import { beforeAll, describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';

import { pageTitle } from '../app/Layout.jsx';
import { RiskTrajectoryChart, trajectorySummary } from './charts.jsx';

describe('pageTitle', () => {
  it('names each page in the browser tab', () => {
    expect(pageTitle('/')).toBe('Ward overview · PneumoVision');
    expect(pageTitle('/analyze/new')).toBe('New analysis · PneumoVision');
    expect(pageTitle('/analyze')).toBe('Analyses · PneumoVision');
    expect(pageTitle('/predictions/abc')).toBe('Prediction report · PneumoVision');
    expect(pageTitle('/nowhere')).toBe('PneumoVision');
  });
});

describe('RiskTrajectoryChart text alternative', () => {
  beforeAll(() => {
    // jsdom has no ResizeObserver; Recharts' ResponsiveContainer needs one.
    globalThis.ResizeObserver ??= class {
      observe() {}
      unobserve() {}
      disconnect() {}
    } as unknown as typeof ResizeObserver;
  });

  const mortality = [
    { cutoffTime: '2026-01-01T00:00:00Z', probability: 0.1 },
    { cutoffTime: '2026-01-01T06:00:00Z', probability: 0.4 },
    { cutoffTime: '2026-01-01T12:00:00Z', probability: 0.3 },
  ];

  it('summarises latest, peak and count', () => {
    const s = trajectorySummary('Mortality', mortality);
    expect(s).toMatch(/latest 30\.0%/);
    expect(s).toMatch(/peak 40\.0%/);
    expect(s).toMatch(/3 predictions/);
    expect(trajectorySummary('Pneumonia', [])).toBe('Pneumonia: no predictions yet.');
  });

  it('exposes the summary and a table of every point to screen readers', () => {
    render(<RiskTrajectoryChart mortality={mortality} />);
    expect(
      screen.getByRole('img', { name: /Risk trajectory\. Mortality: latest 30\.0%/ }),
    ).toBeInTheDocument();
    const table = screen.getByRole('table', { name: /Risk trajectory/ });
    expect(table.querySelectorAll('tbody tr')).toHaveLength(3);
  });
});
