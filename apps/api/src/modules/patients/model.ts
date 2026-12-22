import { Schema, model, type HydratedDocument, type InferSchemaType } from 'mongoose';

/**
 * Patient record. The `pseudoId` (PV-000123) is the stable handle; `name` is
 * an optional display name the treating doctor enters when adding them.
 *
 * TODO(phase-4): replace `demographics` with `demographicsEnc`, an AES-256-GCM
 * envelope carrying { age, sex } plus the key version. Plain for the demo so
 * the seed stays inspectable.
 */
const patientSchema = new Schema(
  {
    pseudoId: {
      type: String,
      required: true,
      unique: true,
      match: /^PV-\d{6}$/,
    },
    // Null for ad-hoc Analyze patients: nothing is known, so nothing is stored
    // (never a placeholder age of 0).
    demographics: {
      type: new Schema(
        {
          age: { type: Number, required: true, min: 0, max: 120 },
          sex: { type: String, required: true, enum: ['M', 'F'] },
        },
        { _id: false },
      ),
      default: null,
    },
    // Entered by the doctor who adds the patient. Null on older records and
    // on ad-hoc Analyze patients.
    name: { type: String, trim: true, maxlength: 80, default: null },
    createdBy: { type: Schema.Types.ObjectId, ref: 'User', default: null },
  },
  { timestamps: true, strict: 'throw' },
);

export type PatientDoc = HydratedDocument<InferSchemaType<typeof patientSchema>>;
export const PatientModel = model('Patient', patientSchema);
