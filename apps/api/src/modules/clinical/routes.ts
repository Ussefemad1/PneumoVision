import { createReadStream } from 'node:fs';
import { rm, stat } from 'node:fs/promises';

import {
  CLINICAL_ROLES,
  createPatientRequest,
  DEFAULT_WARD,
  paginationQuery,
  updatePatientRequest,
  updateStayStatusRequest,
  vitalsQuery,
  type CreatedPatient,
} from '@pneumovision/shared';
import { Router } from 'express';
import { Types } from 'mongoose';

import type { Env } from '../../config/env.js';
import {
  AlertModel,
  ImageModel,
  NoteModel,
  PatientModel,
  PredictionModel,
  StayModel,
  VitalsModel,
} from '../../db/models.js';
import { asyncHandler, assertNoOperators, objectIdParam, ok } from '../../lib/http.js';
import { ownedStay, stayScope } from '../../lib/access.js';
import { resolveImagePath } from '../../lib/imageStore.js';
import {
  serializeImage,
  serializeNote,
  serializePatient,
  serializeStay,
  serializeVitals,
} from '../../lib/serialize.js';
import { requireRole } from '../../middleware/auth.js';
import { ApiError } from '../../middleware/errorHandler.js';
import { recordActivity } from '../activity/record.js';
import { createAdhocPatient } from '../analyze/routes.js';

/**
 * Patients, stays, and the three modality collections.
 *
 * TODO(phase-4): POST/PATCH/DELETE for each of these, CSV vitals import,
 * multipart image upload with magic-byte validation, and MinIO-backed
 * storage. The demo is read-only over seeded data.
 */
export function clinicalRoutes(env: Env, imageUrlFor: (id: string) => string): Router {
  const router = Router();
  const clinical = requireRole(...CLINICAL_ROLES);

  // ── Patients ───────────────────────────────────────────────────────────
  router.get(
    '/patients',
    clinical,
    asyncHandler(async (req, res) => {
      const { page, limit } = paginationQuery.parse(req.query);
      const search = typeof req.query.search === 'string' ? req.query.search.trim() : '';

      // Only patients with a stay assigned to this doctor.
      const mine = await StayModel.find(stayScope(req.user!)).select('patientId').lean();
      // Anchored, escaped prefix match — never a user-built regex.
      const filter = {
        _id: { $in: mine.map((s) => s.patientId) },
        ...(search
          ? { pseudoId: new RegExp(`^${search.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`, 'i') }
          : {}),
      };

      const [docs, total] = await Promise.all([
        PatientModel.find(filter)
          .sort({ pseudoId: 1 })
          .skip((page - 1) * limit)
          .limit(limit)
          .lean(),
        PatientModel.countDocuments(filter),
      ]);

      ok(res, docs.map(serializePatient), {
        page,
        limit,
        total,
        totalPages: Math.max(1, Math.ceil(total / limit)),
      });
    }),
  );

  /**
   * A doctor adds a patient: a generated pseudonymous id and an active stay
   * assigned to that doctor. Analyses are then run on this patient, so every
   * run for one person sits under one record.
   */
  router.post(
    '/patients',
    clinical,
    asyncHandler(async (req, res) => {
      assertNoOperators(req.body);
      const input = createPatientRequest.parse(req.body);
      const me = new Types.ObjectId(req.user!.id);
      const patient = await createAdhocPatient(me);
      patient.demographics = { age: input.age, sex: input.sex };
      patient.name = input.name ?? null;
      await patient.save();
      const ward = input.ward ?? DEFAULT_WARD;
      const stay = await StayModel.create({
        patientId: patient._id,
        ward,
        bedLabel: input.bedLabel,
        admittedAt: new Date(),
        status: 'active',
        availability: { ehr: false, cxr: false, notes: false },
        doctorId: me,
      });
      await recordActivity(
        req.user,
        'patient.create',
        `Added patient ${patient.pseudoId} (bed ${input.bedLabel})`,
      );
      const body: CreatedPatient = { stayId: String(stay._id), pseudoId: patient.pseudoId };
      res.status(201);
      ok(res, body);
    }),
  );

  /**
   * A doctor corrects their patient's details: name, age and sex on the
   * patient, the bed on the stay. Age and sex are stored together, so a
   * patient with no demographics yet needs both at once.
   */
  router.patch(
    '/stays/:stayId/patient',
    clinical,
    asyncHandler(async (req, res) => {
      const stayId = objectIdParam(req, 'stayId');
      assertNoOperators(req.body);
      const input = updatePatientRequest.parse(req.body ?? {});
      const owned = await ownedStay(req.user!, stayId);
      const patient = await PatientModel.findById(owned.patientId);
      if (!patient) throw ApiError.notFound('Patient');

      if (input.name !== undefined) patient.name = input.name;
      if (input.age !== undefined || input.sex !== undefined) {
        const age = input.age ?? patient.demographics?.age;
        const sex = input.sex ?? patient.demographics?.sex;
        if (age === undefined || sex === undefined) {
          throw ApiError.badRequest('INVALID_INPUT', 'Give both age and sex for this patient');
        }
        patient.demographics = { age, sex: sex };
      }
      await patient.save();
      if (input.bedLabel !== undefined) {
        await StayModel.updateOne({ _id: stayId }, { $set: { bedLabel: input.bedLabel } });
      }

      // Which fields changed, never their values.
      await recordActivity(
        req.user,
        'patient.update',
        `Edited patient ${patient.pseudoId} (${Object.keys(input).join(', ')})`,
      );
      ok(res, { stayId: String(stayId), pseudoId: patient.pseudoId });
    }),
  );

  /**
   * A doctor deletes their patient for good: the stay with its vitals,
   * images (files too), notes, analyses and alerts, then the patient record
   * if no other stay uses it. The activity log keeps only the pseudo-ID.
   */
  router.delete(
    '/stays/:stayId',
    clinical,
    asyncHandler(async (req, res) => {
      const stayId = objectIdParam(req, 'stayId');
      const owned = await ownedStay(req.user!, stayId);
      const patient = await PatientModel.findById(owned.patientId).select('pseudoId').lean();

      const images = await ImageModel.find({ stayId }).select('filePath').lean();
      await Promise.all([
        PredictionModel.deleteMany({ stayId }),
        AlertModel.deleteMany({ stayId }),
        VitalsModel.deleteMany({ 'meta.stayId': stayId }),
        NoteModel.deleteMany({ stayId }),
        ImageModel.deleteMany({ stayId }),
      ]);
      await Promise.all(
        images.map((image) =>
          rm(resolveImagePath(env, image.filePath), { force: true }).catch(() => undefined),
        ),
      );
      await StayModel.deleteOne({ _id: stayId });
      if ((await StayModel.countDocuments({ patientId: owned.patientId })) === 0) {
        await PatientModel.deleteOne({ _id: owned.patientId });
      }

      await recordActivity(
        req.user,
        'patient.delete',
        `Deleted patient ${patient?.pseudoId ?? ''}`.trim(),
      );
      ok(res, { stayId: String(stayId), deleted: true });
    }),
  );

  /** Discharge a stay (it leaves the overview and the active list) or readmit it. */
  router.patch(
    '/stays/:stayId/status',
    clinical,
    asyncHandler(async (req, res) => {
      const stayId = objectIdParam(req, 'stayId');
      assertNoOperators(req.body);
      const { status } = updateStayStatusRequest.parse(req.body ?? {});
      const owned = await ownedStay(req.user!, stayId);
      if (owned.status === 'adhoc') {
        throw ApiError.badRequest('INVALID_STATUS', 'A one-off analysis cannot be discharged');
      }
      if (owned.status !== status) {
        await StayModel.updateOne(
          { _id: stayId },
          {
            $set: {
              status,
              dischargedAt: status === 'discharged' ? new Date() : null,
            },
          },
        );
        const patient = await PatientModel.findById(owned.patientId).select('pseudoId').lean();
        await recordActivity(
          req.user,
          status === 'discharged' ? 'patient.discharge' : 'patient.readmit',
          `${status === 'discharged' ? 'Discharged' : 'Readmitted'} patient ${patient?.pseudoId ?? ''}`.trim(),
        );
      }
      ok(res, { stayId: String(stayId), status });
    }),
  );

  // ── Stays ──────────────────────────────────────────────────────────────
  router.get(
    '/stays/:stayId',
    clinical,
    asyncHandler(async (req, res) => {
      const stayId = objectIdParam(req, 'stayId');
      const stay = await ownedStay(req.user!, stayId);

      const patient = await PatientModel.findById(stay.patientId).lean();
      if (!patient) throw ApiError.notFound('Patient');

      const [latestMortality, latestPneumonia, openAlertCount] = await Promise.all([
        PredictionModel.findOne({ stayId, task: 'mortality', status: 'done' })
          .sort({ cutoffTime: -1 })
          .lean(),
        PredictionModel.findOne({ stayId, task: 'pneumonia', status: 'done' })
          .sort({ cutoffTime: -1 })
          .lean(),
        AlertModel.countDocuments({ stayId, status: 'open' }),
      ]);

      ok(res, {
        ...serializeStay(stay),
        patient: serializePatient(patient),
        latestPredictions: {
          mortality: latestMortality?.result?.probability ?? null,
          pneumonia: latestPneumonia?.result?.probability ?? null,
        },
        openAlertCount,
      });
    }),
  );

  // ── Vitals ─────────────────────────────────────────────────────────────
  router.get(
    '/stays/:stayId/vitals',
    clinical,
    asyncHandler(async (req, res) => {
      const stayId = objectIdParam(req, 'stayId');
      await ownedStay(req.user!, stayId);
      const { from, to } = vitalsQuery.parse(req.query);

      const range: Record<string, Date> = {};
      if (from) range.$gte = new Date(from);
      if (to) range.$lte = new Date(to);

      const docs = await VitalsModel.find({
        'meta.stayId': stayId,
        ...(Object.keys(range).length > 0 ? { ts: range } : {}),
      })
        .sort({ ts: 1 })
        .lean();

      ok(res, docs.map(serializeVitals));
    }),
  );

  // ── Images ─────────────────────────────────────────────────────────────
  router.get(
    '/stays/:stayId/images',
    clinical,
    asyncHandler(async (req, res) => {
      const stayId = objectIdParam(req, 'stayId');
      await ownedStay(req.user!, stayId);
      const docs = await ImageModel.find({ stayId }).sort({ takenAt: -1 }).lean();
      ok(
        res,
        docs.map((d) => serializeImage(d, imageUrlFor)),
      );
    }),
  );

  /**
   * Streams the image bytes.
   *
   * TODO(phase-4): replaced by `GET /images/:id/url` returning a 5-minute
   * presigned MinIO URL. Until then the API serves the file itself, and the
   * path is resolved from the database record only — never from user input —
   * then re-checked to be inside the demo directory.
   */
  router.get(
    '/images/:imageId/file',
    clinical,
    asyncHandler(async (req, res) => {
      const imageId = objectIdParam(req, 'imageId');
      const image = await ImageModel.findById(imageId).lean();
      if (!image) throw ApiError.notFound('Image');
      await ownedStay(req.user!, image.stayId);

      let resolved: string;
      try {
        resolved = resolveImagePath(env, image.filePath);
      } catch {
        throw ApiError.badRequest('INVALID_PATH', 'Image path escapes the demo directory');
      }

      try {
        await stat(resolved);
      } catch {
        throw ApiError.notFound('Image file');
      }

      // Uploads may be JPEG; the extension was chosen from the sniffed bytes.
      res.setHeader('Content-Type', /\.jpe?g$/i.test(image.filePath) ? 'image/jpeg' : 'image/png');
      res.setHeader('Cache-Control', 'private, max-age=300');
      createReadStream(resolved).pipe(res);
    }),
  );

  // ── Notes ──────────────────────────────────────────────────────────────
  router.get(
    '/stays/:stayId/notes',
    clinical,
    asyncHandler(async (req, res) => {
      const stayId = objectIdParam(req, 'stayId');
      await ownedStay(req.user!, stayId);
      const docs = await NoteModel.find({ stayId }).sort({ authoredAt: -1 }).lean();
      ok(res, docs.map(serializeNote));
    }),
  );

  return router;
}
