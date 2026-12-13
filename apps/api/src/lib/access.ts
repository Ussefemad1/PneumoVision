import type { CurrentUser } from '@pneumovision/shared';
import { Types } from 'mongoose';

import { StayModel } from '../db/models.js';
import { ApiError } from '../middleware/errorHandler.js';

/**
 * Object-level access: a doctor sees only the stays assigned to them
 * (`stay.doctorId`). A stay that is not theirs answers 404, never 403, so its
 * existence is not disclosed. Admins do not reach clinical routes at all
 * (requireRole), so every caller here is a doctor.
 */
export function stayScope(user: CurrentUser): { doctorId: Types.ObjectId } {
  return { doctorId: new Types.ObjectId(user.id) };
}

/** The stay, if it is assigned to this doctor; otherwise 404. */
export async function ownedStay(user: CurrentUser, stayId: Types.ObjectId) {
  const stay = await StayModel.findOne({ _id: stayId, ...stayScope(user) }).lean();
  if (!stay) throw ApiError.notFound('Stay');
  return stay;
}

/** Ids of every stay assigned to this doctor. */
export async function ownedStayIds(user: CurrentUser): Promise<Types.ObjectId[]> {
  const stays = await StayModel.find(stayScope(user)).select('_id').lean();
  return stays.map((s) => s._id);
}

/** True when the stay is assigned to this doctor (for sockets and services). */
export async function canSeeStay(userId: string, stayId: string): Promise<boolean> {
  if (!Types.ObjectId.isValid(userId) || !Types.ObjectId.isValid(stayId)) return false;
  return Boolean(
    await StayModel.exists({
      _id: new Types.ObjectId(stayId),
      doctorId: new Types.ObjectId(userId),
    }),
  );
}
