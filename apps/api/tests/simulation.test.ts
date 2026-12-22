import mongoose from 'mongoose';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';

import { PredictionModel, StayModel, VitalsModel } from '../src/db/models.js';
import { createLogger } from '../src/lib/logger.js';
import { ApiError } from '../src/middleware/errorHandler.js';
import { SimulationService } from '../src/modules/simulation/service.js';
import { NullBus } from '../src/realtime/bus.js';
import type { PredictionService, ScoreArgs } from '../src/services/predictionService.js';
import { clearCollections, startMemoryMongo, stopMemoryMongo } from './helpers/mongo.js';

/**
 * ICU Replay: its scores go to the replay screen only. A playback must never
 * add analyses to the patient's history, and must score each hour once.
 * All data here is synthetic.
 */

const logger = createLogger({ level: 'silent', isProduction: true });

class RecordingBus extends NullBus {
  scores: { stayId: string; cutoffTime: string; probability: number }[] = [];
  override replayScore(
    stayId: string,
    score: { task: string; cutoffTime: string; probability: number },
  ): void {
    this.scores.push({ stayId, cutoffTime: score.cutoffTime, probability: score.probability });
  }
}

async function stayWithVitals(hours: number) {
  const stay = await StayModel.create({
    patientId: new mongoose.Types.ObjectId(),
    ward: 'ICU',
    bedLabel: 'R-01',
    admittedAt: new Date('2026-01-01T00:00:00Z'),
    availability: { ehr: hours > 0, cxr: false, notes: false },
  });
  if (hours > 0) {
    await VitalsModel.insertMany(
      Array.from({ length: hours }, (_, h) => ({
        ts: new Date(Date.UTC(2026, 0, 1, h)),
        meta: { stayId: stay._id, source: 'synthetic' },
        values: { 'Heart Rate': 80 + h },
      })),
    );
  }
  return stay;
}

describe('ICU Replay', () => {
  beforeAll(async () => {
    await startMemoryMongo();
  }, 120_000);
  afterAll(async () => {
    await stopMemoryMongo();
  });
  beforeEach(async () => {
    await clearCollections();
    vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] });
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it('refuses a patient with no vital signs, with a clear message', async () => {
    const stay = await stayWithVitals(0);
    const sim = new SimulationService(new NullBus(), {} as PredictionService, logger);
    const err = await sim.start(stay._id, 60, 'req').catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).code).toBe('NO_VITALS');
    expect((err as ApiError).message).toMatch(/no vital signs/i);
  });

  it('sends scores to the screen without saving analyses, one per hour', async () => {
    const stay = await stayWithVitals(40);
    const bus = new RecordingBus();
    const scored: ScoreArgs[] = [];
    const predictions: PredictionService = {
      request: () => Promise.reject(new Error('replay must not save an analysis')),
      // Slower than a tick, as the model is on CPU: overlapping ticks used to
      // score the same hour twice.
      score: async (args) => {
        scored.push(args);
        await new Promise((r) => setTimeout(r, 30));
        return 0.42;
      },
    };
    const sim = new SimulationService(bus, predictions, logger);
    await sim.start(stay._id, 60, 'req');

    for (let i = 0; i < 25; i++) {
      await vi.advanceTimersByTimeAsync(1000);
      await new Promise((r) => setTimeout(r, 40));
    }
    sim.stopAll();

    expect(await PredictionModel.countDocuments()).toBe(0);
    expect(scored.length).toBeGreaterThan(0);
    const cutoffs = scored.map((s) => s.cutoffTime.toISOString());
    expect(new Set(cutoffs).size).toBe(cutoffs.length);
    expect(bus.scores.length).toBe(scored.length);
    expect(bus.scores[0]?.probability).toBe(0.42);
  });
});
