import {
  createUserRequest,
  updateUserRequest,
  type UserAccount,
  type UserWithPassword,
} from '@pneumovision/shared';
import { Router } from 'express';

import { generatePassword } from '../../cli/users.js';
import { asyncHandler, assertNoOperators, objectIdParam, ok } from '../../lib/http.js';
import { hashPassword } from '../../lib/password.js';
import { requireRole } from '../../middleware/auth.js';
import { ApiError } from '../../middleware/errorHandler.js';
import { recordActivity } from '../activity/record.js';
import { UserModel } from './model.js';

interface UserLean {
  _id: unknown;
  email: string;
  name: string;
  role: UserAccount['role'];
  isActive: boolean;
  lastLoginAt?: Date | null;
  createdAt?: Date;
}

export function toAccount(u: UserLean): UserAccount {
  return {
    id: String(u._id),
    email: u.email,
    name: u.name,
    role: u.role,
    isActive: u.isActive,
    lastLoginAt: u.lastLoginAt ? u.lastLoginAt.toISOString() : null,
    createdAt: (u.createdAt ?? new Date(0)).toISOString(),
  };
}

/**
 * User administration (admin only). Passwords are generated server-side and
 * returned exactly once; they are never accepted from the browser, so they
 * cannot be weak or reused.
 *
 * An admin cannot deactivate or demote their own account, and the last active
 * admin cannot be removed, so the site can never lose its last administrator.
 */
export function userRoutes(): Router {
  const router = Router();
  const admin = requireRole('admin');

  router.get(
    '/users',
    admin,
    asyncHandler(async (_req, res) => {
      const users = await UserModel.find()
        .sort({ isActive: -1, role: 1, name: 1 })
        .select('email name role isActive lastLoginAt createdAt')
        .lean();
      ok(res, users.map(toAccount));
    }),
  );

  router.post(
    '/users',
    admin,
    asyncHandler(async (req, res) => {
      assertNoOperators(req.body);
      const input = createUserRequest.parse(req.body);
      if (await UserModel.exists({ email: input.email })) {
        throw ApiError.conflict('EMAIL_TAKEN', `An account with ${input.email} already exists`);
      }
      const password = generatePassword();
      const user = await UserModel.create({
        ...input,
        passwordHash: await hashPassword(password),
      });
      await recordActivity(
        req.user,
        'user.create',
        `Created ${input.role} account ${input.name} (${input.email})`,
      );
      const body: UserWithPassword = { user: toAccount(user.toObject()), password };
      res.status(201);
      ok(res, body);
    }),
  );

  router.patch(
    '/users/:userId',
    admin,
    asyncHandler(async (req, res) => {
      assertNoOperators(req.body);
      const id = objectIdParam(req, 'userId');
      const input = updateUserRequest.parse(req.body);
      const user = await UserModel.findById(id);
      if (!user) throw ApiError.notFound('User');

      const self = String(user._id) === req.user!.id;
      const losingAdmin =
        user.role === 'admin' &&
        user.isActive &&
        ((input.role !== undefined && input.role !== 'admin') || input.isActive === false);
      if (self && losingAdmin) {
        throw ApiError.badRequest(
          'SELF_LOCKOUT',
          'You cannot deactivate or demote your own account',
        );
      }
      if (losingAdmin) {
        const admins = await UserModel.countDocuments({ role: 'admin', isActive: true });
        if (admins <= 1) {
          throw ApiError.badRequest('LAST_ADMIN', 'The last active admin cannot be removed');
        }
      }

      const changes: string[] = [];
      if (input.name !== undefined && input.name !== user.name) {
        changes.push(`renamed to ${input.name}`);
        user.name = input.name;
      }
      if (input.role !== undefined && input.role !== user.role) {
        changes.push(`role ${user.role} → ${input.role}`);
        user.role = input.role;
      }
      if (input.isActive !== undefined && input.isActive !== user.isActive) {
        changes.push(input.isActive ? 'reactivated' : 'deactivated');
        user.isActive = input.isActive;
        if (input.isActive) {
          user.failedLoginCount = 0;
          user.lockedUntil = null;
        }
      }
      if (changes.length > 0) {
        await user.save();
        await recordActivity(
          req.user,
          'user.update',
          `${user.name} (${user.email}): ${changes.join(', ')}`,
        );
      }
      ok(res, toAccount(user.toObject()));
    }),
  );

  router.post(
    '/users/:userId/reset-password',
    admin,
    asyncHandler(async (req, res) => {
      const id = objectIdParam(req, 'userId');
      const user = await UserModel.findById(id);
      if (!user) throw ApiError.notFound('User');
      const password = generatePassword();
      user.passwordHash = await hashPassword(password);
      user.failedLoginCount = 0;
      user.lockedUntil = null;
      await user.save();
      await recordActivity(
        req.user,
        'user.reset_password',
        `Reset the password of ${user.name} (${user.email})`,
      );
      const body: UserWithPassword = { user: toAccount(user.toObject()), password };
      ok(res, body);
    }),
  );

  return router;
}
