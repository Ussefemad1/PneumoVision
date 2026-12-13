import { rm } from 'node:fs/promises';

import { loadEnv } from '../config/env.js';
import { connectMongo, disconnectMongo } from '../db/connect.js';
import {
  AlertModel,
  ImageModel,
  NoteModel,
  PatientModel,
  PredictionModel,
  StayModel,
  VitalsModel,
} from '../db/models.js';
import { resolveImagePath } from '../lib/imageStore.js';
import { createLogger } from '../lib/logger.js';

/**
 * Deletes every patient and everything recorded about them: stays, vitals,
 * images (records and files), notes, predictions and alerts. Accounts and the
 * activity log are kept. Irreversible, so it refuses to run without --yes.
 *
 *   docker compose exec api node apps/api/dist/cli/reset-clinical.js --yes
 */
export async function resetClinicalData(env = loadEnv()): Promise<Record<string, number>> {
  const images = await ImageModel.find().select('filePath').lean();
  for (const image of images) {
    try {
      await rm(resolveImagePath(env, image.filePath), { force: true });
    } catch {
      /* a missing or out-of-tree file is skipped */
    }
  }
  const counts: Record<string, number> = {};
  for (const [name, model] of [
    ['alerts', AlertModel],
    ['predictions', PredictionModel],
    ['notes', NoteModel],
    ['images', ImageModel],
    ['vitals', VitalsModel],
    ['stays', StayModel],
    ['patients', PatientModel],
  ] as const) {
    counts[name] = (await (model as typeof AlertModel).deleteMany({})).deletedCount;
  }
  return counts;
}

async function main(argv: string[]): Promise<number> {
  if (!argv.includes('--yes')) {
    console.error(
      'usage: reset-clinical.js --yes\n' +
        'Deletes ALL patients, stays, vitals, images, notes, predictions and alerts.\n' +
        'User accounts and the activity log are kept. This cannot be undone.',
    );
    return 2;
  }
  const env = loadEnv();
  const logger = createLogger({ level: 'warn', isProduction: env.NODE_ENV === 'production' });
  await connectMongo(env.MONGO_URI, logger);
  try {
    const counts = await resetClinicalData(env);
    process.stdout.write(
      `deleted: ${Object.entries(counts)
        .map(([k, v]) => `${v} ${k}`)
        .join(', ')}\n`,
    );
    return 0;
  } finally {
    await disconnectMongo();
  }
}

// Run only as a script, not when imported by the tests.
if (process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, '/'))) {
  main(process.argv.slice(2)).then(
    (code) => process.exit(code),
    (err: unknown) => {
      console.error(err);
      process.exit(1);
    },
  );
}
