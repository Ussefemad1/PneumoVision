import { generateKeyPairSync } from 'node:crypto';

import { Router } from 'express';
import request from 'supertest';
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest';

import { createApp } from '../src/app.js';
import { loadEnv } from '../src/config/env.js';
import {
  ActivityModel,
  PatientModel,
  PredictionModel,
  StayModel,
  UserModel,
  VitalsModel,
} from '../src/db/models.js';
import { hashPassword } from '../src/lib/password.js';
import { createLogger } from '../src/lib/logger.js';
import { loadKeys } from '../src/lib/tokens.js';
import { requireAuth } from '../src/middleware/auth.js';
import { activityRoutes } from '../src/modules/activity/routes.js';
import { authRoutes } from '../src/modules/auth/routes.js';
import { clinicalRoutes } from '../src/modules/clinical/routes.js';
import { dashboardRoutes } from '../src/modules/dashboard/routes.js';
import { migrateRetiredRoles } from '../src/modules/users/migrate.js';
import { userRoutes } from '../src/modules/users/routes.js';
import { clearCollections, startMemoryMongo, stopMemoryMongo } from './helpers/mongo.js';

/**
 * The two-role model: admin manages accounts and reads the activity log;
 * doctor does the clinical work. Synthetic accounts only.
 */

const PASSWORD = 'correct-horse-battery';
let app: ReturnType<typeof createApp>;
let suiteEnv: ReturnType<typeof loadEnv>;

function testKeys() {
  const { privateKey, publicKey } = generateKeyPairSync('ed25519');
  return {
    priv: Buffer.from(privateKey.export({ type: 'pkcs8', format: 'pem' }) as string).toString(
      'base64',
    ),
    pub: Buffer.from(publicKey.export({ type: 'spki', format: 'pem' }) as string).toString(
      'base64',
    ),
  };
}

beforeAll(async () => {
  await startMemoryMongo();
  const keyPair = testKeys();
  const env = loadEnv({
    DEMO_MODE: 'true',
    NODE_ENV: 'test',
    LOG_LEVEL: 'silent',
    WEB_ORIGIN: 'http://localhost:5173',
    JWT_PRIVATE_KEY_B64: keyPair.priv,
    JWT_PUBLIC_KEY_B64: keyPair.pub,
    INFERENCE_URL: 'http://127.0.0.1:8000',
    INFERENCE_HMAC_SECRET: 'c'.repeat(32),
    SEED_ADMIN_PASSWORD: PASSWORD,
    SEED_CLINICIAN_PASSWORD: PASSWORD,
  });
  suiteEnv = env;
  const logger = createLogger({ level: 'silent', isProduction: true });
  const keys = loadKeys(env);
  const apiRouter = Router();
  apiRouter.use('/auth', authRoutes(env, keys));
  apiRouter.use(requireAuth(keys, env));
  apiRouter.use(dashboardRoutes());
  apiRouter.use(userRoutes());
  apiRouter.use(activityRoutes());
  apiRouter.use(clinicalRoutes(env, (id) => `/img/${id}`));
  app = createApp({ env, logger, apiRouter });
}, 180_000);

afterAll(async () => {
  await clearCollections();
  await stopMemoryMongo();
});

beforeEach(async () => {
  await clearCollections();
  await UserModel.create([
    {
      email: 'admin@pv.local',
      passwordHash: await hashPassword(PASSWORD),
      name: 'Administrator',
      role: 'admin',
    },
    {
      email: 'doctor@pv.local',
      passwordHash: await hashPassword(PASSWORD),
      name: 'Dr One',
      role: 'doctor',
    },
  ]);
});

async function cookieFor(email: string, password = PASSWORD): Promise<string> {
  const res = await request(app).post('/api/v1/auth/login').send({ email, password });
  expect(res.status).toBe(200);
  return (res.headers['set-cookie'] as unknown as string[]).map((c) => c.split(';')[0]).join('; ');
}

describe('roles', () => {
  it('moves retired roles to doctor, idempotently', async () => {
    await UserModel.collection.insertMany([
      { email: 'a@pv.local', name: 'A', role: 'clinician', isActive: true, passwordHash: 'x' },
      { email: 'b@pv.local', name: 'B', role: 'radiologist', isActive: true, passwordHash: 'x' },
      { email: 'c@pv.local', name: 'C', role: 'researcher', isActive: true, passwordHash: 'x' },
    ]);
    expect(await migrateRetiredRoles()).toBe(3);
    expect(await migrateRetiredRoles()).toBe(0);
    const roles = (await UserModel.find().select('role').lean()).map((u) => u.role).sort();
    expect(roles).toEqual(['admin', 'doctor', 'doctor', 'doctor', 'doctor']);
  });

  it('keeps an admin out of clinical data and a doctor out of admin pages', async () => {
    const admin = await cookieFor('admin@pv.local');
    const doctor = await cookieFor('doctor@pv.local');
    expect((await request(app).get('/api/v1/dashboard/ward').set('Cookie', admin)).status).toBe(
      403,
    );
    expect((await request(app).get('/api/v1/dashboard/ward').set('Cookie', doctor)).status).toBe(
      200,
    );
    expect((await request(app).get('/api/v1/users').set('Cookie', doctor)).status).toBe(403);
    expect((await request(app).get('/api/v1/activity').set('Cookie', doctor)).status).toBe(403);
  });
});

describe('user administration', () => {
  it('creates a doctor with a one-time password that signs in', async () => {
    const admin = await cookieFor('admin@pv.local');
    const res = await request(app)
      .post('/api/v1/users')
      .set('Cookie', admin)
      .send({ email: 'New.Doc@pv.local', name: 'Dr New' });
    expect(res.status).toBe(201);
    expect(res.body.data.user).toMatchObject({
      email: 'new.doc@pv.local',
      role: 'doctor',
      isActive: true,
    });
    expect(res.body.data.password).toHaveLength(24);
    await cookieFor('new.doc@pv.local', res.body.data.password as string);

    const dup = await request(app)
      .post('/api/v1/users')
      .set('Cookie', admin)
      .send({ email: 'new.doc@pv.local', name: 'Dr Dup' });
    expect(dup.status).toBe(409);
  });

  it('deactivates, renames and resets; a deactivated account cannot sign in', async () => {
    const admin = await cookieFor('admin@pv.local');
    const doctor = await UserModel.findOne({ email: 'doctor@pv.local' });
    const id = String(doctor!._id);

    const off = await request(app)
      .patch(`/api/v1/users/${id}`)
      .set('Cookie', admin)
      .send({ isActive: false, name: 'Dr Renamed' });
    expect(off.status).toBe(200);
    expect(off.body.data).toMatchObject({ isActive: false, name: 'Dr Renamed' });
    const blocked = await request(app)
      .post('/api/v1/auth/login')
      .send({ email: 'doctor@pv.local', password: PASSWORD });
    expect(blocked.status).toBe(401);

    await request(app).patch(`/api/v1/users/${id}`).set('Cookie', admin).send({ isActive: true });
    const reset = await request(app)
      .post(`/api/v1/users/${id}/reset-password`)
      .set('Cookie', admin);
    expect(reset.status).toBe(200);
    await cookieFor('doctor@pv.local', reset.body.data.password as string);
  });

  it('never lets the site lose its last admin', async () => {
    const admin = await cookieFor('admin@pv.local');
    const self = await UserModel.findOne({ email: 'admin@pv.local' });
    const res = await request(app)
      .patch(`/api/v1/users/${String(self!._id)}`)
      .set('Cookie', admin)
      .send({ isActive: false });
    expect(res.status).toBe(400);
    expect(res.body.error.code).toBe('SELF_LOCKOUT');
  });

  it('rejects a chosen password, an admin account and a promotion', async () => {
    const admin = await cookieFor('admin@pv.local');
    const withPassword = await request(app)
      .post('/api/v1/users')
      .set('Cookie', admin)
      .send({ email: 'x@pv.local', name: 'Dr X', password: 'chosen' });
    expect(withPassword.status).toBe(400);
    const asAdmin = await request(app)
      .post('/api/v1/users')
      .set('Cookie', admin)
      .send({ email: 'y@pv.local', name: 'Mr Y', role: 'admin' });
    expect(asAdmin.status).toBe(400);
    const promote = await request(app)
      .patch(`/api/v1/users/${String((await UserModel.findOne({ role: 'doctor' }))!._id)}`)
      .set('Cookie', admin)
      .send({ role: 'admin' });
    expect(promote.status).toBe(400);
  });
});

describe('activity log', () => {
  it('records sign-ins and account changes, newest first, without passwords', async () => {
    const admin = await cookieFor('admin@pv.local');
    await request(app)
      .post('/api/v1/users')
      .set('Cookie', admin)
      .send({ email: 'log@pv.local', name: 'Dr Log' });
    await request(app)
      .post('/api/v1/auth/login')
      .send({ email: 'doctor@pv.local', password: 'wrong-password-here' });

    const res = await request(app).get('/api/v1/activity').set('Cookie', admin);
    expect(res.status).toBe(200);
    const actions = (res.body.data as { action: string }[]).map((e) => e.action);
    expect(actions).toEqual(['auth.login_failed', 'user.create', 'auth.login']);
    expect(res.body.data[1].actor.name).toBe('Administrator');
    expect(JSON.stringify(res.body.data)).not.toContain('wrong-password-here');
    expect(res.body.meta.total).toBe(3);
    expect(await ActivityModel.countDocuments()).toBe(3);
  });
});

describe('each doctor has their own patients', () => {
  async function wardStay(bed: string, doctorId: unknown = null) {
    const patient = await PatientModel.create({
      pseudoId: `PV-${String(Math.floor(Math.random() * 900_000) + 100_000)}`,
      demographics: { age: 60, sex: 'F' },
    });
    return StayModel.create({
      patientId: patient._id,
      ward: 'ICU-A',
      bedLabel: bed,
      admittedAt: new Date(Date.now() - 3_600_000),
      availability: { ehr: true, cxr: false, notes: false },
      doctorId,
    });
  }

  it("shows a doctor only their own stays and 404s another doctor's", async () => {
    const one = await UserModel.findOne({ email: 'doctor@pv.local' });
    const two = await UserModel.create({
      email: 'two@pv.local',
      passwordHash: await hashPassword(PASSWORD),
      name: 'Dr Two',
      role: 'doctor',
    });
    const mine = await wardStay('A-01', one!._id);
    const theirs = await wardStay('A-02', two._id);
    const doctor = await cookieFor('doctor@pv.local');

    const ward = await request(app).get('/api/v1/dashboard/ward').set('Cookie', doctor);
    expect(ward.body.data.rows.map((r: { stayId: string }) => r.stayId)).toEqual([
      String(mine._id),
    ]);
    expect(
      (
        await request(app)
          .get(`/api/v1/stays/${String(mine._id)}`)
          .set('Cookie', doctor)
      ).status,
    ).toBe(200);
    expect(
      (
        await request(app)
          .get(`/api/v1/stays/${String(theirs._id)}`)
          .set('Cookie', doctor)
      ).status,
    ).toBe(404);
    expect(
      (
        await request(app)
          .get(`/api/v1/stays/${String(theirs._id)}/notes`)
          .set('Cookie', doctor)
      ).status,
    ).toBe(404);
    const patients = await request(app).get('/api/v1/patients').set('Cookie', doctor);
    expect(patients.body.data).toHaveLength(1);
  });
});

describe('patient-first workflow', () => {
  it('lets a doctor add a patient that only they can see', async () => {
    const doctor = await cookieFor('doctor@pv.local');
    const res = await request(app)
      .post('/api/v1/patients')
      .set('Cookie', doctor)
      .send({ ward: 'ICU-A', bedLabel: '4', age: 61, sex: 'M' });
    expect(res.status).toBe(201);
    expect(res.body.data.pseudoId).toMatch(/^PV-\d{6}$/);

    const stay = await request(app)
      .get(`/api/v1/stays/${res.body.data.stayId as string}`)
      .set('Cookie', doctor);
    expect(stay.status).toBe(200);
    expect(stay.body.data.patient.demographics).toEqual({ age: 61, sex: 'M' });

    const admin = await cookieFor('admin@pv.local');
    expect(
      (
        await request(app)
          .post('/api/v1/patients')
          .set('Cookie', admin)
          .send({ ward: 'A', bedLabel: '1', age: 50, sex: 'F' })
      ).status,
    ).toBe(403);
  });

  it('lets a doctor edit their patient, logging which fields but not the values', async () => {
    const doctor = await cookieFor('doctor@pv.local');
    const created = await request(app)
      .post('/api/v1/patients')
      .set('Cookie', doctor)
      .send({ name: 'Synthetic Person', bedLabel: '4', age: 61, sex: 'M' });
    const stayId = created.body.data.stayId as string;

    const res = await request(app)
      .patch(`/api/v1/stays/${stayId}/patient`)
      .set('Cookie', doctor)
      .send({ name: 'Synthetic Renamed', age: 62, bedLabel: '9' });
    expect(res.status).toBe(200);

    const stay = await request(app).get(`/api/v1/stays/${stayId}`).set('Cookie', doctor);
    expect(stay.body.data.patient.name).toBe('Synthetic Renamed');
    expect(stay.body.data.patient.demographics).toEqual({ age: 62, sex: 'M' });
    expect(stay.body.data.bedLabel).toBe('9');

    const log = await ActivityModel.findOne({ action: 'patient.update' }).lean();
    expect(log!.summary).not.toContain('Synthetic');

    expect(
      (await request(app).patch(`/api/v1/stays/${stayId}/patient`).set('Cookie', doctor).send({}))
        .status,
    ).toBe(400);
  });

  it('discharges a patient off the overview and readmits them', async () => {
    const doctor = await cookieFor('doctor@pv.local');
    const created = await request(app)
      .post('/api/v1/patients')
      .set('Cookie', doctor)
      .send({ name: 'Synthetic Person', bedLabel: '4', age: 61, sex: 'M' });
    const stayId = created.body.data.stayId as string;
    const ward = (query?: Record<string, string>) =>
      request(app)
        .get('/api/v1/dashboard/ward')
        .query(query ?? {})
        .set('Cookie', doctor);

    const off = await request(app)
      .patch(`/api/v1/stays/${stayId}/status`)
      .set('Cookie', doctor)
      .send({ status: 'discharged' });
    expect(off.status).toBe(200);
    expect((await ward()).body.data.rows).toHaveLength(0);
    const discharged = await ward({ status: 'discharged' });
    expect(discharged.body.data.rows).toHaveLength(1);
    expect(discharged.body.data.rows[0].name).toBe('Synthetic Person');
    const stay = await request(app).get(`/api/v1/stays/${stayId}`).set('Cookie', doctor);
    expect(stay.body.data.status).toBe('discharged');
    expect(stay.body.data.dischargedAt).not.toBeNull();

    await request(app)
      .patch(`/api/v1/stays/${stayId}/status`)
      .set('Cookie', doctor)
      .send({ status: 'active' });
    expect((await ward()).body.data.rows).toHaveLength(1);
    expect(await ActivityModel.countDocuments({ action: 'patient.discharge' })).toBe(1);
    expect(await ActivityModel.countDocuments({ action: 'patient.readmit' })).toBe(1);
  });

  it("does not let a doctor edit or discharge another doctor's patient", async () => {
    const doctor = await cookieFor('doctor@pv.local');
    const created = await request(app)
      .post('/api/v1/patients')
      .set('Cookie', doctor)
      .send({ bedLabel: '4', age: 61, sex: 'M' });
    const stayId = created.body.data.stayId as string;
    await UserModel.create({
      email: 'second@pv.local',
      name: 'Dr Second',
      role: 'doctor',
      isActive: true,
      passwordHash: await hashPassword(PASSWORD),
    });
    const other = await cookieFor('second@pv.local');
    const edit = await request(app)
      .patch(`/api/v1/stays/${stayId}/patient`)
      .set('Cookie', other)
      .send({ bedLabel: '1' });
    expect(edit.status).toBe(404);
    const discharge = await request(app)
      .patch(`/api/v1/stays/${stayId}/status`)
      .set('Cookie', other)
      .send({ status: 'discharged' });
    expect(discharge.status).toBe(404);
  });

  it('deletes a patient with all their data, only for their own doctor', async () => {
    const doctor = await cookieFor('doctor@pv.local');
    const created = await request(app)
      .post('/api/v1/patients')
      .set('Cookie', doctor)
      .send({ name: 'Synthetic Person', bedLabel: '4', age: 61, sex: 'M' });
    const stayId = created.body.data.stayId as string;
    const stay = await StayModel.findById(stayId).lean();
    await VitalsModel.create({
      ts: new Date(),
      meta: { stayId: stay!._id, source: 'synthetic' },
      values: { 'Heart Rate': 80 },
    });
    await PredictionModel.create({
      stayId: stay!._id,
      task: 'mortality',
      cutoffTime: new Date(),
      status: 'failed',
      modelVersion: 'test',
    });

    await UserModel.create({
      email: 'second@pv.local',
      name: 'Dr Second',
      role: 'doctor',
      isActive: true,
      passwordHash: await hashPassword(PASSWORD),
    });
    const other = await cookieFor('second@pv.local');
    expect((await request(app).delete(`/api/v1/stays/${stayId}`).set('Cookie', other)).status).toBe(
      404,
    );
    expect(await StayModel.countDocuments()).toBe(1);

    const res = await request(app).delete(`/api/v1/stays/${stayId}`).set('Cookie', doctor);
    expect(res.status).toBe(200);
    expect(await StayModel.countDocuments()).toBe(0);
    expect(await PatientModel.countDocuments()).toBe(0);
    expect(await PredictionModel.countDocuments()).toBe(0);
    expect(await VitalsModel.countDocuments()).toBe(0);
    expect((await request(app).get(`/api/v1/stays/${stayId}`).set('Cookie', doctor)).status).toBe(
      404,
    );
    const log = await ActivityModel.findOne({ action: 'patient.delete' }).lean();
    expect(log!.summary).toMatch(/^Deleted patient PV-\d{6}$/);
    expect(log!.summary).not.toContain('Synthetic');
  });

  it('seeds only the admin on the live site, once', async () => {
    const { seedAdmin } = await import('../src/demo/seed.js');
    const env = { ...suiteEnv, SEED_ADMIN_EMAIL: 'boot@pv.local' };
    const logger = createLogger({ level: 'silent', isProduction: true });
    expect(await seedAdmin(env, logger)).toBe(true);
    expect(await seedAdmin(env, logger)).toBe(false);
    expect(await StayModel.countDocuments()).toBe(0);
  });

  it('wipes every patient record but keeps the accounts', async () => {
    const { resetClinicalData } = await import('../src/cli/reset-clinical.js');
    const doctor = await cookieFor('doctor@pv.local');
    await request(app)
      .post('/api/v1/patients')
      .set('Cookie', doctor)
      .send({ ward: 'ICU-A', bedLabel: '1', age: 50, sex: 'F' });
    const counts = await resetClinicalData(suiteEnv);
    expect(counts.patients).toBe(1);
    expect(counts.stays).toBe(1);
    expect(await PatientModel.countDocuments()).toBe(0);
    expect(await UserModel.countDocuments()).toBe(2);
  });
});
