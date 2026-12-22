import {
  CLINICAL_ROLES,
  analysisCommentRequest,
  createPredictionRequest,
  predictionsQuery,
} from '@pneumovision/shared';
import { Router } from 'express';
import { Types } from 'mongoose';

import {
  ImageModel,
  NoteModel,
  PatientModel,
  PredictionModel,
  StayModel,
  UserModel,
} from '../../db/models.js';
import { canSeeStay, ownedStay } from '../../lib/access.js';
import { asyncHandler, assertNoOperators, objectIdParam, ok } from '../../lib/http.js';
import { serializePrediction } from '../../lib/serialize.js';
import { requireRole } from '../../middleware/auth.js';
import { ApiError } from '../../middleware/errorHandler.js';
import { ALERT_DISPLAY_THRESHOLD } from '../../services/alertEngine.js';
import { gatherInputs } from '../../services/predictionInputs.js';
import type { PredictionService } from '../../services/predictionService.js';
import { recordActivity } from '../activity/record.js';

export function predictionRoutes(service: PredictionService): Router {
  const router = Router();
  const clinical = requireRole(...CLINICAL_ROLES);

  /**
   * Requests a prediction.
   *
   * Returns 201 with the finished prediction in the demo, where scoring runs
   * in-process. TODO(phase-6): under BullMQ this becomes 202 with a queued
   * document, and the client waits for the `prediction:done` socket event —
   * which it already listens for, so the UI needs no change.
   */
  router.post(
    '/stays/:stayId/predictions',
    clinical,
    asyncHandler(async (req, res) => {
      const stayId = objectIdParam(req, 'stayId');
      const body = createPredictionRequest.parse(req.body ?? {});

      await ownedStay(req.user!, stayId);

      const cutoffTime = body.cutoffTime ? new Date(body.cutoffTime) : new Date();
      if (Number.isNaN(cutoffTime.getTime())) {
        throw ApiError.badRequest('INVALID_CUTOFF', 'cutoffTime is not a valid date');
      }

      // A run with nothing before the cut-off would score the model's prior
      // alone and present it as this patient's risk, then alert and log on
      // it. Refuse it before anything is stored.
      const inputs = await gatherInputs(stayId, body.task, cutoffTime);
      if (inputs.used.length === 0) {
        throw ApiError.badRequest(
          'NO_MODALITY',
          `This patient has no ${body.task} inputs before the cut-off: nothing to analyze`,
        );
      }

      const prediction = await service.request({
        stayId,
        task: body.task,
        cutoffTime,
        requestedBy: req.user ? new Types.ObjectId(req.user.id) : null,
        requestId: req.requestId,
      });

      await recordActivity(req.user, 'prediction.run', `Ran a ${body.task} prediction on a stay`);
      res.status(prediction.status === 'done' ? 201 : 202);
      ok(res, serializePrediction(prediction.toObject() as Record<string, unknown>));
    }),
  );

  /**
   * Sets or clears (empty string) the doctor's comment on one analysis. The
   * text stays on the prediction: the activity log records only that a
   * comment changed, never what it says.
   */
  router.patch(
    '/predictions/:predictionId/comment',
    clinical,
    asyncHandler(async (req, res) => {
      const predictionId = objectIdParam(req, 'predictionId');
      assertNoOperators(req.body);
      const { comment } = analysisCommentRequest.parse(req.body ?? {});
      const doc = await PredictionModel.findById(predictionId);
      if (!doc || !(await canSeeStay(req.user!.id, String(doc.stayId)))) {
        throw ApiError.notFound('Prediction');
      }
      doc.comment = comment === '' ? null : comment;
      await doc.save();

      const stay = await StayModel.findById(doc.stayId).select('patientId').lean();
      const patient = stay
        ? await PatientModel.findById(stay.patientId).select('pseudoId').lean()
        : null;
      await recordActivity(
        req.user,
        'analysis.comment',
        `${comment === '' ? 'Cleared the comment on' : 'Commented on'} a ${doc.task} analysis for ${patient?.pseudoId ?? 'a patient'}`,
      );
      ok(res, serializePrediction(doc.toObject() as Record<string, unknown>));
    }),
  );

  router.get(
    '/stays/:stayId/predictions',
    clinical,
    asyncHandler(async (req, res) => {
      const stayId = objectIdParam(req, 'stayId');
      await ownedStay(req.user!, stayId);
      const { task } = predictionsQuery.parse(req.query);

      const docs = await PredictionModel.find({ stayId, ...(task ? { task } : {}) })
        .sort({ cutoffTime: -1 })
        .limit(100)
        .lean();

      ok(res, docs.map(serializePrediction));
    }),
  );

  router.get(
    '/predictions/:predictionId',
    clinical,
    asyncHandler(async (req, res) => {
      const predictionId = objectIdParam(req, 'predictionId');
      const doc = await PredictionModel.findById(predictionId).lean();
      if (!doc) throw ApiError.notFound('Prediction');
      if (!(await canSeeStay(req.user!.id, String(doc.stayId)))) {
        throw ApiError.notFound('Prediction');
      }
      // The report's print sheet names the doctor who ran it.
      const requester = doc.requestedBy
        ? await UserModel.findById(doc.requestedBy).select('name').lean()
        : null;
      ok(res, { ...serializePrediction(doc), requestedByName: requester?.name ?? null });
    }),
  );

  /**
   * P2: the risk trajectory, plus markers for when a radiograph or note
   * arrived so a clinician can see what new evidence moved the curve.
   */
  router.get(
    '/stays/:stayId/risk-trajectory',
    clinical,
    asyncHandler(async (req, res) => {
      const stayId = objectIdParam(req, 'stayId');
      await ownedStay(req.user!, stayId);
      const task = predictionsQuery.parse(req.query).task ?? 'mortality';

      const [predictions, images, notes] = await Promise.all([
        PredictionModel.find({ stayId, task, status: 'done' }).sort({ cutoffTime: 1 }).lean(),
        ImageModel.find({ stayId }).sort({ takenAt: 1 }).lean(),
        NoteModel.find({ stayId }).sort({ authoredAt: 1 }).lean(),
      ]);

      ok(res, {
        task,
        points: predictions
          .filter((p) => p.result)
          .map((p) => ({
            predictionId: String(p._id),
            cutoffTime: p.cutoffTime.toISOString(),
            probability: p.result!.probability,
          })),
        events: [
          ...images.map((i) => ({
            at: i.takenAt.toISOString(),
            kind: 'cxr' as const,
            label: `${i.view} radiograph`,
          })),
          ...notes.map((n) => ({
            at: n.authoredAt.toISOString(),
            kind: 'note' as const,
            label: `${n.type} note`,
          })),
        ].sort((a, b) => a.at.localeCompare(b.at)),
        threshold: ALERT_DISPLAY_THRESHOLD,
      });
    }),
  );

  return router;
}
