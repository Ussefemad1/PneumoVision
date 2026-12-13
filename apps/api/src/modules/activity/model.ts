import { ACTIVITY_ACTIONS, ROLES } from '@pneumovision/shared';
import { Schema, model, type HydratedDocument, type InferSchemaType } from 'mongoose';

/**
 * Activity log for the admin's Activity page: who did what, when. Holds no
 * clinical content (no note text, no vitals, no scores) — only a short
 * human-readable summary that names accounts and pseudonymous patient ids.
 */
const activitySchema = new Schema(
  {
    at: { type: Date, required: true, default: () => new Date() },
    action: { type: String, required: true, enum: ACTIVITY_ACTIONS },
    actorId: { type: Schema.Types.ObjectId, ref: 'User', default: null },
    actorName: { type: String, default: null, maxlength: 120 },
    actorRole: { type: String, default: null, enum: ROLES },
    summary: { type: String, required: true, maxlength: 300 },
  },
  { strict: 'throw', versionKey: false },
);

activitySchema.index({ at: -1 });

export type ActivityDoc = HydratedDocument<InferSchemaType<typeof activitySchema>>;
export const ActivityModel = model('Activity', activitySchema);
