import { mkdtemp, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { describe, expect, it } from 'vitest';

import { createLogger } from '../src/lib/logger.js';
import { readPerformance } from '../src/modules/performance/routes.js';

/**
 * The fixture is SYNTHETIC: written by tools/pv/performance.py's `summarize`
 * on random scores, so this is a contract test between the Python exporter
 * and the shared zod schema the page relies on.
 */
const FIXTURE = fileURLToPath(new URL('./fixtures/performance.synthetic.json', import.meta.url));
const logger = createLogger({ level: 'silent', isProduction: true });

describe('model performance file', () => {
  it('accepts what the Python exporter writes', async () => {
    const perf = await readPerformance(FIXTURE, logger);
    expect(perf).not.toBeNull();
    expect(perf!.tasks.mortality!.roc.length).toBeGreaterThan(10);
    expect(perf!.tasks.pneumonia!.reliability.bins).toHaveLength(10);
  });

  it('answers null when no file is configured, missing, or malformed', async () => {
    expect(await readPerformance(undefined, logger)).toBeNull();
    const dir = await mkdtemp(join(tmpdir(), 'pv-perf-'));
    expect(await readPerformance(join(dir, 'none.json'), logger)).toBeNull();
    const bad = join(dir, 'bad.json');
    await writeFile(bad, '{"generatedAt": "nope", "tasks": {}}');
    expect(await readPerformance(bad, logger)).toBeNull();
    const notJson = join(dir, 'broken.json');
    await writeFile(notJson, '{');
    expect(await readPerformance(notJson, logger)).toBeNull();
  });
});
