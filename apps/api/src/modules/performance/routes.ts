import { readFile } from 'node:fs/promises';

import { modelPerformance, type ModelPerformance } from '@pneumovision/shared';
import { Router } from 'express';

import type { Env } from '../../config/env.js';
import { asyncHandler, ok } from '../../lib/http.js';
import type { Logger } from '../../lib/logger.js';
import { requireRole } from '../../middleware/auth.js';

/**
 * F10: the served models' test-set performance. The file is produced offline
 * by `tools/pv/performance.py` and holds aggregate statistics only. When it is
 * not installed (or fails validation) the answer is `null` and the page shows
 * the recorded headline numbers alone; a broken file never breaks the API.
 */
export function performanceRoutes(env: Env, logger: Logger): Router {
  const router = Router();

  router.get(
    '/model/performance',
    requireRole('doctor', 'admin'),
    asyncHandler(async (_req, res) => {
      ok(res, await readPerformance(env.MODEL_PERFORMANCE_FILE, logger));
    }),
  );

  return router;
}

export async function readPerformance(
  path: string | undefined,
  logger: Logger,
): Promise<ModelPerformance | null> {
  if (!path) return null;
  let raw: string;
  try {
    raw = await readFile(path, 'utf8');
  } catch {
    return null; // not installed yet
  }
  let json: unknown;
  try {
    json = JSON.parse(raw);
  } catch {
    logger.warn('model performance file is not valid JSON');
    return null;
  }
  const parsed = modelPerformance.safeParse(json);
  if (parsed.success) return parsed.data;
  logger.warn({ issue: parsed.error.issues[0]?.message }, 'model performance file is invalid');
  return null;
}
