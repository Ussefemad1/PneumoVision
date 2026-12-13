import { assignStayRequest, type StayAssignment } from '@pneumovision/shared';
import { Router } from 'express';
import { Types } from 'mongoose';

import { PatientModel, StayModel, UserModel } from '../../db/models.js';
import { asyncHandler, assertNoOperators, objectIdParam, ok } from '../../lib/http.js';
import type { Logger } from '../../lib/logger.js';
import { requireRole } from '../../middleware/auth.js';
import { ApiError } from '../../middleware/errorHandler.js';
import { recordActivity } from '../activity/record.js';

/** Active doctors, oldest account first (a stable round-robin order). */
async function activeDoctors() {
  return UserModel.find({ role: 'doctor', isActive: true })
    .sort({ createdAt: 1, _id: 1 })
    .select('name')
    .lean();
}

/**
 * Gives every unassigned stay a doctor: an ad-hoc stay to the doctor who
 * created its patient, a ward stay round-robin across the active doctors.
 * Idempotent (assigned stays are left alone); runs at API start-up. With no
 * doctor yet, stays stay unassigned until the admin assigns them.
 */
export async function assignUnownedStays(logger?: Logger): Promise<number> {
  const doctors = await activeDoctors();
  if (doctors.length === 0) return 0;
  const doctorIds = new Set(doctors.map((d) => String(d._id)));
  const unowned = await StayModel.find({ doctorId: null })
    .sort({ admittedAt: 1, _id: 1 })
    .select('patientId status')
    .lean();
  let next = 0;
  let assigned = 0;
  for (const stay of unowned) {
    let doctorId: Types.ObjectId | null = null;
    if (stay.status === 'adhoc') {
      const patient = await PatientModel.findById(stay.patientId).select('createdBy').lean();
      if (patient?.createdBy && doctorIds.has(String(patient.createdBy))) {
        doctorId = patient.createdBy;
      }
    }
    if (!doctorId) {
      doctorId = doctors[next % doctors.length]!._id;
      next++;
    }
    await StayModel.updateOne({ _id: stay._id, doctorId: null }, { $set: { doctorId } });
    assigned++;
  }
  if (assigned > 0) logger?.info({ assigned }, 'unassigned stays given to doctors');
  return assigned;
}

/**
 * Patient assignment (admin only). Lists ward stays with their doctor — only
 * pseudonymous ids, ward and bed, never clinical data — and lets the admin
 * move one to another doctor or spread them evenly across the doctors.
 * Ad-hoc Analyze stays always belong to the doctor who ran them.
 */
export function assignmentRoutes(): Router {
  const router = Router();
  const admin = requireRole('admin');

  async function list(): Promise<StayAssignment[]> {
    const stays = await StayModel.find({ status: { $ne: 'adhoc' } })
      .sort({ ward: 1, bedLabel: 1 })
      .lean();
    const [patients, doctors] = await Promise.all([
      PatientModel.find({ _id: { $in: stays.map((s) => s.patientId) } })
        .select('pseudoId')
        .lean(),
      UserModel.find({ _id: { $in: stays.map((s) => s.doctorId).filter(Boolean) } })
        .select('name')
        .lean(),
    ]);
    const pseudo = new Map(patients.map((p) => [String(p._id), p.pseudoId]));
    const names = new Map(doctors.map((d) => [String(d._id), d.name]));
    return stays.map((s) => ({
      stayId: String(s._id),
      pseudoId: pseudo.get(String(s.patientId)) ?? 'PV-000000',
      ward: s.ward,
      bedLabel: s.bedLabel,
      status: s.status,
      doctor:
        s.doctorId && names.has(String(s.doctorId))
          ? { id: String(s.doctorId), name: names.get(String(s.doctorId))! }
          : null,
    }));
  }

  router.get(
    '/assignments',
    admin,
    asyncHandler(async (_req, res) => {
      ok(res, await list());
    }),
  );

  router.patch(
    '/assignments/:stayId',
    admin,
    asyncHandler(async (req, res) => {
      assertNoOperators(req.body);
      const stayId = objectIdParam(req, 'stayId');
      const { doctorId } = assignStayRequest.parse(req.body);
      const stay = await StayModel.findOne({ _id: stayId, status: { $ne: 'adhoc' } });
      if (!stay) throw ApiError.notFound('Stay');
      let doctorName = 'nobody';
      if (doctorId) {
        const doctor = await UserModel.findOne({ _id: doctorId, role: 'doctor', isActive: true })
          .select('name')
          .lean();
        if (!doctor) throw ApiError.badRequest('NOT_A_DOCTOR', 'Assign to an active doctor');
        doctorName = doctor.name;
      }
      stay.doctorId = doctorId ? new Types.ObjectId(doctorId) : null;
      await stay.save();
      const patient = await PatientModel.findById(stay.patientId).select('pseudoId').lean();
      await recordActivity(
        req.user,
        'patient.assign',
        `${patient?.pseudoId ?? 'A patient'} (${stay.ward} · ${stay.bedLabel}) → ${doctorName}`,
      );
      ok(res, await list());
    }),
  );

  router.post(
    '/assignments/distribute',
    admin,
    asyncHandler(async (req, res) => {
      const doctors = await activeDoctors();
      if (doctors.length === 0) {
        throw ApiError.badRequest('NO_DOCTORS', 'Add a doctor before assigning patients');
      }
      const stays = await StayModel.find({ status: { $ne: 'adhoc' } })
        .sort({ ward: 1, bedLabel: 1 })
        .select('_id')
        .lean();
      await Promise.all(
        stays.map((s, i) =>
          StayModel.updateOne(
            { _id: s._id },
            { $set: { doctorId: doctors[i % doctors.length]!._id } },
          ),
        ),
      );
      await recordActivity(
        req.user,
        'patient.assign',
        `Spread ${stays.length} ward patients evenly across ${doctors.length} doctors`,
      );
      ok(res, await list());
    }),
  );

  return router;
}
