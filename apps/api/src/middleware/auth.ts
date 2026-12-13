import type { CurrentUser, Role } from '@pneumovision/shared';
import type { NextFunction, Request, RequestHandler, Response } from 'express';

import type { Env } from '../config/env.js';
import { ACCESS_COOKIE, verifyAccessToken, type TokenKeys } from '../lib/tokens.js';
import { UserModel } from '../db/models.js';
import { ApiError } from './errorHandler.js';

declare global {
  // eslint-disable-next-line @typescript-eslint/no-namespace
  namespace Express {
    interface Request {
      /** Set by `requireAuth`. Absent on public routes. */
      user?: CurrentUser;
    }
  }
}

/**
 * Verifies the access token and reloads the account on every request.
 * This makes account deactivation and role changes effective immediately,
 * rather than waiting for an already-issued JWT to expire.
 */
export function requireAuth(keys: TokenKeys, env: Env): RequestHandler {
  return (req, _res, next) => {
    void (async () => {
      const cookies = req.cookies as Record<string, string | undefined> | undefined;
      const token = cookies?.[ACCESS_COOKIE];
      if (!token) {
        next(ApiError.unauthorized('Not signed in'));
        return;
      }

      let claims;
      try {
        claims = await verifyAccessToken(token, keys, env);
      } catch {
        next(ApiError.unauthorized('Session expired or invalid'));
        return;
      }

      try {
        const user = await UserModel.findById(claims.sub).select('email name role isActive').lean();
        if (!user || !user.isActive) {
          next(ApiError.unauthorized('Account is inactive or no longer exists'));
          return;
        }

        req.user = {
          id: String(user._id),
          email: user.email,
          name: user.name,
          role: user.role,
        };
        next();
      } catch (error) {
        next(error);
      }
    })().catch(next);
  };
}

/**
 * Role gate. Deny by default: a route without `requireRole` is reachable by
 * any authenticated user, so every patient-data route names its roles.
 */
export function requireRole(...allowed: Role[]) {
  return function rbac(req: Request, _res: Response, next: NextFunction): void {
    if (!req.user) {
      next(ApiError.unauthorized());
      return;
    }
    if (!allowed.includes(req.user.role)) {
      next(ApiError.forbidden(`Requires one of: ${allowed.join(', ')}`));
      return;
    }
    next();
  };
}
