import type { ActivityAction, CurrentUser } from '@pneumovision/shared';

import { ActivityModel } from './model.js';

/**
 * Appends one activity entry. Best effort: a failed write never fails the
 * request it describes, so it is awaited but its error is swallowed.
 */
export async function recordActivity(
  actor: CurrentUser | null | undefined,
  action: ActivityAction,
  summary: string,
): Promise<void> {
  try {
    await ActivityModel.create({
      action,
      summary: summary.slice(0, 300),
      actorId: actor?.id ?? null,
      actorName: actor?.name ?? null,
      actorRole: actor?.role ?? null,
    });
  } catch {
    /* the activity log is never load-bearing */
  }
}
