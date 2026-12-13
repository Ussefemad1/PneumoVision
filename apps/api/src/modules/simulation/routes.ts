import { startSimulationRequest } from '@pneumovision/shared';
import { Router } from 'express';

import { ownedStay } from '../../lib/access.js';
import { asyncHandler, objectIdParam, ok } from '../../lib/http.js';
import { requireRole } from '../../middleware/auth.js';
import type { SimulationService } from './service.js';

/** ICU Replay control (P1). */
export function simulationRoutes(simulation: SimulationService): Router {
  const router = Router();
  const allowed = requireRole('doctor');

  router.post(
    '/simulation/stays/:stayId/start',
    allowed,
    asyncHandler(async (req, res) => {
      const stayId = objectIdParam(req, 'stayId');
      await ownedStay(req.user!, stayId);
      const { speed } = startSimulationRequest.parse(req.body ?? {});
      ok(res, await simulation.start(stayId, speed, req.requestId));
    }),
  );

  router.post(
    '/simulation/stays/:stayId/stop',
    allowed,
    asyncHandler(async (req, res) => {
      const stayId = objectIdParam(req, 'stayId');
      await ownedStay(req.user!, stayId);
      ok(res, simulation.stop(stayId));
    }),
  );

  router.get(
    '/simulation/stays/:stayId/status',
    allowed,
    asyncHandler(async (req, res) => {
      const stayId = objectIdParam(req, 'stayId');
      await ownedStay(req.user!, stayId);
      ok(res, simulation.statusOf(String(stayId)));
    }),
  );

  return router;
}
