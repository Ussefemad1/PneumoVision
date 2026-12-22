import { z } from 'zod';

import {
  CXR_CONTENT_TYPES,
  MODALITIES,
  NOTE_TYPES,
  PREDICTION_STATUSES,
  STAY_STATUSES,
  TASKS,
} from '../constants.js';
import { EHR_WINDOW_HOURS } from '../generated/ehr-variables.js';
import { isoDateTime, objectId } from './common.js';

/** A calibrated probability. Only ever displayed after temperature scaling (F3). */
export const probability = z.number().min(0).max(1);

/**
 * An optional probability that always parses to `number | null`, never
 * `undefined`. The inference service omits absent branches entirely; the
 * database and the UI both want an explicit null, so normalise once here
 * rather than at every call site.
 */
const nullableProbability = probability.nullish().transform((v) => v ?? null);

const nullableNumber = z
  .number()
  .nullish()
  .transform((v) => v ?? null);

export const taskSchema = z.enum(TASKS);
export const modalitySchema = z.enum(MODALITIES);

// ── F1: per-modality predictions ─────────────────────────────────────────────

export const unimodalScores = z.object({
  ehr: nullableProbability,
  cxr: nullableProbability,
  rr: nullableProbability,
  dn: nullableProbability,
});
export type UnimodalScores = z.infer<typeof unimodalScores>;

// ── F4: confidence-based patching ────────────────────────────────────────────

export const jointScores = z.object({
  high: probability,
  low: probability,
});
export type JointScores = z.infer<typeof jointScores>;

// ── F5: missingness module ───────────────────────────────────────────────────

export const missingness = z.object({
  vector: z.object({
    ehr: z.boolean(),
    cxr: z.boolean(),
    rr: z.boolean(),
    dn: z.boolean(),
  }),
  prediction: probability,
});
export type Missingness = z.infer<typeof missingness>;

// ── F6: late-fusion α weights ────────────────────────────────────────────────

/**
 * Softmax-normalised weights over the branches that contributed. Branches for
 * absent modalities are null, not zero — the fusion masks them out entirely,
 * and the contribution chart must not imply they were weighed and discarded.
 */
export const alphas = z.object({
  high: z.number(),
  low: z.number(),
  miss: z.number(),
  ehr: nullableNumber,
  cxr: nullableNumber,
  rr: nullableNumber,
  dn: nullableNumber,
});
export type Alphas = z.infer<typeof alphas>;

// ── F2: token-level confidence maps ──────────────────────────────────────────

export const noteSpan = z.object({
  noteId: z.string(),
  start: z.number().int().min(0),
  end: z.number().int().min(0),
  confidence: probability,
});
export type NoteSpan = z.infer<typeof noteSpan>;

export const confidenceMaps = z.object({
  theta: probability,
  fractionAbove: z.object({
    ehr: nullableProbability,
    cxr: nullableProbability,
    rr: nullableProbability,
    dn: nullableProbability,
  }),
  /** One confidence per hour of the 48-hour window. */
  ehrTimesteps: z
    .array(probability)
    .length(EHR_WINDOW_HOURS)
    .nullish()
    .transform((v) => v ?? null),
  /** Square ViT patch grid, row-major. CLS token excluded. */
  cxrPatchGrid: z
    .array(z.array(probability))
    .nullish()
    .transform((v) => v ?? null),
  noteSpans: z
    .array(noteSpan)
    .nullish()
    .transform((v) => v ?? null),
});
export type ConfidenceMaps = z.infer<typeof confidenceMaps>;

// ── Inference request: the radiograph ────────────────────────────────────────

/**
 * The CXR as sent to the inference service: the bytes themselves, base64 in
 * the HMAC-signed body, so the signature covers the pixels and the service
 * never needs to reach back into the API. `presignedUrl` is reserved for a
 * future object-storage path and is not sent today.
 */
export const inferenceCxrInput = z.object({
  imageId: z.string(),
  contentType: z.enum(CXR_CONTENT_TYPES),
  sha256: z.string().regex(/^[0-9a-f]{64}$/),
  dataB64: z.string(),
  presignedUrl: z.string().url().optional(),
});
export type InferenceCxrInput = z.infer<typeof inferenceCxrInput>;

// ── What the model received ──────────────────────────────────────────────────

/**
 * Proof of what reached the model, computed by the inference service from the
 * decoded request — not what the API believes it sent. Counts and hashes
 * only; never note text.
 */
export const receivedInputs = z.object({
  ehr: z
    .object({
      /** Hourly bins (of 48) with at least one charted value. */
      hours: z.number().int().min(0),
      variablesPresent: z.array(z.string()),
    })
    .nullable(),
  cxr: z
    .object({
      sha256: z.string().regex(/^[0-9a-f]{64}$/),
      width: z.number().int().positive(),
      height: z.number().int().positive(),
    })
    .nullable(),
  notes: z.array(
    z.object({
      id: z.string(),
      type: z.enum(NOTE_TYPES),
      tokens: z.number().int().min(0),
      chunks: z.number().int().min(0),
    }),
  ),
  /** `readers`: trained single-modality readers with a simulated fusion. */
  mode: z.enum(['mock', 'readers', 'model']),
});
export type ReceivedInputs = z.infer<typeof receivedInputs>;

/** Where one modality's unimodal score came from. */
export const modalitySource = z.object({
  kind: z.enum(['trained', 'mock']),
  /** Reader name, when trained. */
  model: z
    .string()
    .nullish()
    .transform((v) => v ?? null),
  /** The reader's held-out test AUROC for this task, when trained. */
  testAuroc: nullableNumber,
  /** Token confidences from a trained confidence head; `calibrated` after temperature scaling. */
  confidence: z
    .enum(['calibrated', 'uncalibrated'])
    .nullish()
    .transform((v) => v ?? null),
});
export type ModalitySource = z.infer<typeof modalitySource>;

/**
 * Provenance of every number in a result, so the report can label trained
 * and simulated parts honestly while both coexist.
 */
export const resultSources = z.object({
  /**
   * The fused probability. `average`: the plain mean of the trained readers'
   * scores (not MedPatch), used until the fusion is trained. Joint,
   * missingness, alphas and confidence maps are simulated unless `trained`.
   */
  fusion: z.enum(['trained', 'average', 'mock']),
  ehr: modalitySource.nullish().transform((v) => v ?? null),
  cxr: modalitySource.nullish().transform((v) => v ?? null),
  rr: modalitySource.nullish().transform((v) => v ?? null),
  dn: modalitySource.nullish().transform((v) => v ?? null),
});
export type ResultSources = z.infer<typeof resultSources>;

/** An input withheld from the model by F8 leakage control. */
export const excludedInput = z.object({
  /** `upload`: submitted to /analyze and never stored. `stay`: on record, filtered out. */
  source: z.enum(['upload', 'stay']),
  type: z.enum(NOTE_TYPES),
  reason: z.literal('outcome-leakage'),
});
export type ExcludedInput = z.infer<typeof excludedInput>;

/** A fusion-internal output: its raw logit and its sigmoid. */
export const logitProb = z.object({ logit: z.number(), probability });
export type LogitProb = z.infer<typeof logitProb>;

/**
 * Inside CMSMAFusion, for "Model details" only. None of these is a standalone
 * probability: the per-modality votes are trained only through the weighted
 * late-fusion sum (unconstrained scale, they saturate), and the missingness
 * head sees only which inputs are present.
 */
export const fusionInternals = z.object({
  // Absent modalities are null once stored.
  votes: z.record(z.string(), logitProb.nullable()),
  high: logitProb,
  low: logitProb,
  missingness: logitProb,
});
export type FusionInternals = z.infer<typeof fusionInternals>;

/** Which trained MedPatch fusion model produced a result (fusion mode). */
export const fusionModelInfo = z.object({
  runId: z.string(),
  /** First 12 hex characters of the checkpoint's sha256. */
  sha256: z.string(),
  /** The head chosen on validation; its probability is the headline. */
  head: z.enum(['high', 'low', 'late', 'combined', 'less_combined']),
  /** Every head's probability for this task's output. */
  heads: z.record(z.string(), probability),
  bertModelName: z.string(),
  theta: probability,
  modalities: z.array(z.string()),
  /** False: a raw sigmoid. Round 2b calibrated the confidence heads only. */
  calibrated: z.boolean(),
  /** Plain-language caveats for this request. */
  notes: z.array(z.string()),
  /**
   * The Round 1 standalone readers behind "By source". Null on results stored
   * before they existed (those showed the fusion's internal votes there).
   */
  standalone: z
    .enum(['installed', 'partial', 'not-installed'])
    .nullish()
    .transform((v) => v ?? null),
  internals: fusionInternals.nullish().transform((v) => v ?? null),
});
export type FusionModelInfo = z.infer<typeof fusionModelInfo>;

// ── The full result ──────────────────────────────────────────────────────────

export const predictionResult = z.object({
  /**
   * The headline number: the fused prediction. In fusion mode, the head
   * chosen on validation, uncalibrated (see `fusionModel`).
   */
  probability,
  unimodal: unimodalScores,
  joint: jointScores,
  missingness,
  alphas,
  confidence: confidenceMaps,
  /** Null only on predictions stored before the service reported it. */
  received: receivedInputs.nullish().transform((v) => v ?? null),
  /** Null only on predictions stored before the service reported it. */
  sources: resultSources.nullish().transform((v) => v ?? null),
  /** Set in fusion mode (the Round 3 models); null otherwise. */
  fusionModel: fusionModelInfo.nullish().transform((v) => v ?? null),
});
export type PredictionResult = z.infer<typeof predictionResult>;

export const predictionStatus = z.enum(PREDICTION_STATUSES);

export const prediction = z.object({
  id: objectId,
  stayId: objectId,
  task: taskSchema,
  cutoffTime: isoDateTime,
  status: predictionStatus,
  modelVersion: z.string(),
  /** Hash of the exact inputs, so a prediction stays reproducible (P6). */
  inputHash: z.string(),
  latencyMs: z.number().int().min(0).nullable(),
  requestedBy: objectId.nullable(),
  /** Modalities that actually carried data into the model. */
  inputsUsed: z.array(modalitySchema),
  /** Inputs withheld by F8, shown on the report so the omission is visible. */
  excludedInputs: z.array(excludedInput),
  /** The doctor's free-text comment on this analysis. Null (or absent) when none. */
  comment: z.string().nullish(),
  /** Display name of the doctor who ran it; only on the single-result endpoint. */
  requestedByName: z.string().nullish(),
  result: predictionResult.nullable(),
  error: z.string().nullable(),
  createdAt: isoDateTime,
});
export type Prediction = z.infer<typeof prediction>;

export const createPredictionRequest = z.object({
  task: taskSchema,
  /** Defaults to now. Only data strictly before this instant is sent (F8). */
  cutoffTime: isoDateTime.optional(),
});
export type CreatePredictionRequest = z.infer<typeof createPredictionRequest>;

// ── Ad-hoc analysis ──────────────────────────────────────────────────────────

/** Fields of the `POST /analyze` multipart body (files travel separately). */
export const analyzeFields = z.object({
  task: taskSchema,
  /** Attach to this stay; omitted means a fresh ad-hoc stay. */
  stayId: objectId.optional(),
});

/** One entry of `ehrJson.rows`: an hour offset (0 = submission) or a timestamp. */
export const analyzeEhrRow = z.union([
  z.object({ hour: z.number(), values: z.record(z.unknown()) }).strict(),
  z.object({ ts: isoDateTime, values: z.record(z.unknown()) }).strict(),
]);
export const analyzeEhrJson = z.object({ rows: z.array(analyzeEhrRow) }).strict();

export const analyzeNote = z
  .object({
    type: z.enum(NOTE_TYPES),
    text: z.string().trim().min(1).max(100_000),
  })
  .strict();

export const analyzeExcluded = z.object({
  source: z.enum(['notesJson', 'notes']),
  /** Position within its source (the notesJson array, or the note files). */
  index: z.number().int().min(0),
  type: z.enum(NOTE_TYPES),
  reason: z.literal('outcome-leakage'),
});
export type AnalyzeExcluded = z.infer<typeof analyzeExcluded>;

export const analyzeResponse = z.object({
  predictionId: objectId,
  stayId: objectId,
  stayStatus: z.enum(STAY_STATUSES),
  status: predictionStatus,
  excluded: z.array(analyzeExcluded),
});
export type AnalyzeResponse = z.infer<typeof analyzeResponse>;

/**
 * One row of `GET /analyses`: an ad-hoc run the current user submitted.
 * A summary only — the full result is one click away on the report.
 */
export const analysisSummary = z.object({
  predictionId: objectId,
  stayId: objectId,
  pseudoId: z.string(),
  task: taskSchema,
  status: predictionStatus,
  /** Null until the prediction is done, and on failure. */
  probability: probability.nullable(),
  inputsUsed: z.array(modalitySchema),
  /** Inputs withheld by F8 (discharge notes for mortality). */
  excludedCount: z.number().int().min(0),
  modelVersion: z.string(),
  error: z.string().nullable(),
  createdAt: isoDateTime,
  /** Who submitted it. Admins see everyone's runs; others only their own. */
  requestedBy: z.object({ id: objectId, name: z.string() }).nullable(),
  /** The doctor's comment on this analysis, if any. */
  comment: z.string().nullish(),
});
export type AnalysisSummary = z.infer<typeof analysisSummary>;

/** Longest comment a doctor can leave on one analysis. */
export const ANALYSIS_COMMENT_MAX = 500;

/** Set or clear (empty string) the comment on an analysis. */
export const analysisCommentRequest = z
  .object({ comment: z.string().trim().max(ANALYSIS_COMMENT_MAX) })
  .strict();
export type AnalysisCommentRequest = z.infer<typeof analysisCommentRequest>;

/** Minimum risk filters, matching the web's risk bands. */
export const ANALYSIS_MIN_RISK = { moderate: 0.25, high: 0.5, critical: 0.7 } as const;
export const ANALYSIS_SORTS = ['newest', 'oldest', 'highest', 'lowest'] as const;
export type AnalysisSort = (typeof ANALYSIS_SORTS)[number];

/** `GET /analyses` filters; pagination comes from paginationQuery. */
export const analysesFilter = z.object({
  task: taskSchema.optional(),
  minRisk: z.enum(['moderate', 'high', 'critical']).optional(),
  /** Submitted at or after this instant. */
  from: isoDateTime.optional(),
  /** Submitted at or before this instant. */
  to: isoDateTime.optional(),
  sort: z.enum(ANALYSIS_SORTS).default('newest'),
});
export type AnalysesFilter = z.infer<typeof analysesFilter>;

export const predictionsQuery = z.object({
  task: taskSchema.optional(),
});

// ── P2: risk trajectory ──────────────────────────────────────────────────────

export const trajectoryPoint = z.object({
  predictionId: objectId,
  cutoffTime: isoDateTime,
  probability,
});
export type TrajectoryPoint = z.infer<typeof trajectoryPoint>;

export const riskTrajectory = z.object({
  task: taskSchema,
  points: z.array(trajectoryPoint),
  /** Markers for when a CXR or note arrived, drawn on the trajectory chart. */
  events: z.array(
    z.object({
      at: isoDateTime,
      kind: z.enum(['cxr', 'note']),
      label: z.string(),
    }),
  ),
  threshold: probability,
});
export type RiskTrajectory = z.infer<typeof riskTrajectory>;

// ── P4: ward dashboard ───────────────────────────────────────────────────────

export const wardRow = z.object({
  stayId: objectId,
  pseudoId: z.string(),
  name: z.string().nullable(),
  ward: z.string(),
  bedLabel: z.string(),
  age: z.number().int(),
  sex: z.enum(['M', 'F']),
  availability: z.object({ ehr: z.boolean(), cxr: z.boolean(), notes: z.boolean() }),
  mortality: probability.nullable(),
  pneumonia: probability.nullable(),
  /** Recent mortality probabilities, oldest first, for the sparkline. */
  sparkline: z.array(probability),
  openAlerts: z.number().int().min(0),
  lastScoredAt: isoDateTime.nullable(),
});
export type WardRow = z.infer<typeof wardRow>;

export const wardDashboard = z.object({
  wards: z.array(z.string()),
  rows: z.array(wardRow),
});
export type WardDashboard = z.infer<typeof wardDashboard>;

// ── P1: ICU replay ───────────────────────────────────────────────────────────

export const simulationStatus = z.object({
  stayId: objectId,
  running: z.boolean(),
  speed: z.number().int().positive(),
  /** Hours of the stay replayed so far. */
  cursorHour: z.number().int().min(0),
  totalHours: z.number().int().min(0),
});
export type SimulationStatus = z.infer<typeof simulationStatus>;

export const startSimulationRequest = z.object({
  speed: z.number().int().positive().max(240).default(60),
});
export type StartSimulationRequest = z.infer<typeof startSimulationRequest>;

// ── F10: model performance ───────────────────────────────────────────────────

const ciPair = z.tuple([probability, probability]).nullable();
const band = { lo: probability.nullable(), hi: probability.nullable() };

/**
 * One task's test-set performance, as `tools/pv/performance.py` writes it:
 * aggregate statistics only, never a per-stay score.
 */
export const taskPerformance = z.object({
  runId: z.string(),
  task: z.string(),
  head: z.string(),
  modalities: z.string(),
  split: z.literal('test'),
  n: z.number().int().positive(),
  positives: z.number().int().min(0),
  prevalence: probability,
  auroc: probability,
  aurocCi: ciPair,
  auprc: probability,
  auprcCi: ciPair,
  bootstrapIters: z.number().int().min(0),
  roc: z.array(z.object({ fpr: probability, tpr: probability, ...band })).max(100),
  pr: z.array(z.object({ recall: probability, precision: probability, ...band })).max(100),
  reliability: z.object({
    bins: z
      .array(
        z.object({
          lo: probability,
          hi: probability,
          n: z.number().int().min(0),
          meanPredicted: probability.nullable(),
          observed: probability.nullable(),
        }),
      )
      .max(50),
    ece: probability,
  }),
});
export type TaskPerformance = z.infer<typeof taskPerformance>;

export const modelPerformance = z.object({
  generatedAt: isoDateTime,
  tasks: z.object({
    mortality: taskPerformance.optional(),
    pneumonia: taskPerformance.optional(),
  }),
});
export type ModelPerformance = z.infer<typeof modelPerformance>;
