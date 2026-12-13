import { RETIRED_ROLES } from '@pneumovision/shared';
import type { Logger } from '../../lib/logger.js';

import { UserModel } from './model.js';

/**
 * Two-role model: accounts stored with a retired role (clinician, radiologist,
 * researcher) become `doctor`. Idempotent; runs at every API start.
 */
export async function migrateRetiredRoles(logger?: Logger): Promise<number> {
  const res = await UserModel.collection.updateMany(
    { role: { $in: [...RETIRED_ROLES] } },
    { $set: { role: 'doctor' } },
  );
  if (res.modifiedCount > 0) {
    logger?.info({ migrated: res.modifiedCount }, 'accounts moved to the doctor role');
  }
  return res.modifiedCount;
}
