import { loginRequest } from '@pneumovision/shared';
import { Router, type Request, type Response } from 'express';
import { rateLimit } from 'express-rate-limit';

import type { Env } from '../../config/env.js';
import { UserModel } from '../../db/models.js';
import { asyncHandler, ok } from '../../lib/http.js';
import { verifyPassword } from '../../lib/password.js';
import {
  ACCESS_COOKIE,
  accessCookieOptions,
  signAccessToken,
  type TokenKeys,
} from '../../lib/tokens.js';
import { requireAuth } from '../../middleware/auth.js';
import { ApiError } from '../../middleware/errorHandler.js';
import { recordActivity } from '../activity/record.js';

const DEFAULT_MAX_FAILED_ATTEMPTS = 5;
const DEFAULT_LOCKOUT_DURATION_MS = 15 * 60_000;

/** Authentication throttling and per-account lockout settings. */
export interface AuthOptions {
  /** Failed logins allowed per client IP per 15 minutes. */
  failedLoginsPer15Min?: number;
  /** Consecutive invalid passwords before the account is temporarily locked. */
  maxFailedAttempts?: number;
  /** Duration of a per-account lockout. */
  lockoutDurationMs?: number;
}

export function authRoutes(
  env: Env,
  keys: TokenKeys,
  {
    failedLoginsPer15Min = 10,
    maxFailedAttempts = DEFAULT_MAX_FAILED_ATTEMPTS,
    lockoutDurationMs = DEFAULT_LOCKOUT_DURATION_MS,
  }: AuthOptions = {},
): Router {
  const router = Router();
  const auth = requireAuth(keys, env);

  // IP-level brake, retained as a separate layer from per-account lockout.
  const loginLimiter = rateLimit({
    windowMs: 15 * 60_000,
    limit: failedLoginsPer15Min,
    skipSuccessfulRequests: true,
    standardHeaders: 'draft-8',
    legacyHeaders: false,
    handler: (req: Request, res: Response) => {
      res.status(429).json({
        error: {
          code: 'RATE_LIMITED',
          message: 'Too many failed sign-in attempts. Try again in 15 minutes.',
          requestId: req.requestId,
        },
      });
    },
  });

  router.post(
    '/login',
    loginLimiter,
    asyncHandler(async (req, res) => {
      const { email, password } = loginRequest.parse(req.body);
      const user = await UserModel.findOne({ email: email.toLowerCase() }).select('+passwordHash');

      // Verify even for unknown, inactive, or locked accounts to reduce timing
      // differences that could otherwise help enumerate valid email addresses.
      const stored =
        user?.passwordHash ??
        '$argon2id$v=19$m=19456,t=2,p=1$aaaaaaaaaaaaaaaa$aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
      const valid = await verifyPassword(stored, password);
      const now = new Date();
      const isLocked = Boolean(user?.lockedUntil && user.lockedUntil > now);

      if (!user || !user.isActive || isLocked || !valid) {
        if (user?.isActive && !isLocked && !valid) {
          // Expired lockouts start a fresh consecutive-failure window.
          if (user.lockedUntil && user.lockedUntil <= now) {
            await UserModel.updateOne(
              { _id: user._id, lockedUntil: { $lte: now } },
              { $set: { failedLoginCount: 0, lockedUntil: null } },
            );
          }

          // Increment atomically so concurrent failed requests cannot overwrite
          // each other's counters.
          const updated = await UserModel.findOneAndUpdate(
            {
              _id: user._id,
              isActive: true,
              $or: [
                { lockedUntil: null },
                { lockedUntil: { $exists: false } },
                { lockedUntil: { $lte: now } },
              ],
            },
            { $inc: { failedLoginCount: 1 } },
            { new: true, projection: { failedLoginCount: 1 } },
          );

          if (updated && updated.failedLoginCount >= maxFailedAttempts) {
            await UserModel.updateOne(
              { _id: user._id, lockedUntil: null },
              { $set: { lockedUntil: new Date(Date.now() + lockoutDurationMs) } },
            );
          }
        }

        if (user) {
          await recordActivity(
            null,
            'auth.login_failed',
            `Failed sign-in for ${user.email}${isLocked ? ' (account locked)' : ''}`,
          );
        }
        // Keep the response generic; do not disclose whether an account exists
        // or is currently locked.
        throw ApiError.unauthorized('Incorrect email or password');
      }

      await UserModel.updateOne(
        { _id: user._id },
        { $set: { failedLoginCount: 0, lockedUntil: null, lastLoginAt: now } },
      );

      const token = await signAccessToken(
        { sub: String(user._id), email: user.email, name: user.name, role: user.role },
        keys,
        env,
      );

      await recordActivity(
        { id: String(user._id), email: user.email, name: user.name, role: user.role },
        'auth.login',
        `${user.name} signed in`,
      );
      res.cookie(ACCESS_COOKIE, token, accessCookieOptions(env, 15 * 60 * 1000));
      ok(res, {
        id: String(user._id),
        email: user.email,
        name: user.name,
        role: user.role,
      });
    }),
  );

  router.post('/logout', (_req, res) => {
    res.clearCookie(ACCESS_COOKIE, { ...accessCookieOptions(env, 0), maxAge: undefined });
    ok(res, { ok: true });
  });

  router.get('/me', auth, (req, res) => {
    ok(res, req.user);
  });

  return router;
}
