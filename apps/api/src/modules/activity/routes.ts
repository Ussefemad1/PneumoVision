import { paginationQuery, type ActivityEvent } from '@pneumovision/shared';
import { Router } from 'express';

import { asyncHandler, ok } from '../../lib/http.js';
import { requireRole } from '../../middleware/auth.js';
import { ActivityModel } from './model.js';

/** GET /activity — newest first, paginated. Admin only. */
export function activityRoutes(): Router {
  const router = Router();

  router.get(
    '/activity',
    requireRole('admin'),
    asyncHandler(async (req, res) => {
      const { page, limit } = paginationQuery.parse(req.query);
      const [docs, total] = await Promise.all([
        ActivityModel.find()
          .sort({ at: -1, _id: -1 })
          .skip((page - 1) * limit)
          .limit(limit)
          .lean(),
        ActivityModel.estimatedDocumentCount(),
      ]);
      const data: ActivityEvent[] = docs.map((d) => ({
        id: String(d._id),
        at: d.at.toISOString(),
        action: d.action,
        actor:
          d.actorId && d.actorName && d.actorRole
            ? { id: String(d.actorId), name: d.actorName, role: d.actorRole }
            : null,
        summary: d.summary,
      }));
      ok(res, data, { page, limit, total, totalPages: Math.max(1, Math.ceil(total / limit)) });
    }),
  );

  return router;
}
