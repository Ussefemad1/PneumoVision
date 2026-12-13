import type { CreateUserRequest, Role, UserAccount, UserWithPassword } from '@pneumovision/shared';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useState, type FormEvent } from 'react';

import { useAuth } from '../app/auth.jsx';
import { apiErrorMessage, getData, patchData, postData } from '../lib/api.js';
import { cn } from '../lib/cn.js';
import { relativeTime } from '../lib/format.js';
import { Icon } from '../components/icons.jsx';
import { Button, Card, EmptyState, ErrorState, SkeletonRows } from '../components/ui.jsx';

const ROLE_LABEL: Record<Role, string> = { admin: 'Admin', doctor: 'Doctor' };

/**
 * Admin only: every account on the site. Add a doctor or an admin, reset a
 * password, change a role, deactivate or reactivate. Passwords are generated
 * by the server and shown here exactly once.
 */
export function UsersPage() {
  const { user: me } = useAuth();
  const queryClient = useQueryClient();
  const [issued, setIssued] = useState<{ title: string; data: UserWithPassword } | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const users = useQuery({
    queryKey: ['users'],
    queryFn: () => getData<UserAccount[]>('/users'),
  });

  const refresh = () => void queryClient.invalidateQueries({ queryKey: ['users'] });

  const update = useMutation({
    mutationFn: (vars: { id: string; body: Partial<Pick<UserAccount, 'role' | 'isActive'>> }) =>
      patchData<UserAccount>(`/users/${vars.id}`, vars.body),
    onSuccess: () => {
      setActionError(null);
      refresh();
    },
    onError: (err) => setActionError(apiErrorMessage(err)),
  });

  const reset = useMutation({
    mutationFn: (id: string) => postData<UserWithPassword>(`/users/${id}/reset-password`),
    onSuccess: (data) => {
      setActionError(null);
      setIssued({ title: `New password for ${data.user.name}`, data });
    },
    onError: (err) => setActionError(apiErrorMessage(err)),
  });

  const list = users.data ?? [];
  const doctors = list.filter((u) => u.role === 'doctor' && u.isActive).length;
  const admins = list.filter((u) => u.role === 'admin' && u.isActive).length;

  return (
    <div className="flex flex-col gap-[22px]">
      <header>
        <h1 className="text-[28px] font-bold tracking-[-0.02em] text-ink">Users</h1>
        <p className="mt-1.5 text-ink-secondary">
          Who can sign in, and as what. Doctors do the clinical work; admins manage the site.
        </p>
      </header>

      {issued && <IssuedPassword {...issued} onClose={() => setIssued(null)} />}

      <AddUser
        onCreated={(data) => {
          setIssued({ title: `${ROLE_LABEL[data.user.role]} account created`, data });
          refresh();
        }}
      />

      <Card
        title="Accounts"
        subtitle={users.data ? `${doctors} active doctors · ${admins} active admins` : undefined}
        bodyClassName="p-0"
      >
        {actionError && (
          <p role="alert" className="note-critical mx-4 mt-4 px-3 py-2 text-xs">
            {actionError}
          </p>
        )}
        {users.isLoading ? (
          <div className="p-5">
            <SkeletonRows rows={4} />
          </div>
        ) : users.error ? (
          <ErrorState message={apiErrorMessage(users.error)} onRetry={() => void users.refetch()} />
        ) : list.length === 0 ? (
          <EmptyState title="No accounts" />
        ) : (
          <div className="w-full min-w-0 overflow-x-auto">
            <table className="w-full min-w-[720px] text-sm">
              <thead>
                <tr className="table-head">
                  <th>Name</th>
                  <th>Role</th>
                  <th>Status</th>
                  <th>Last sign-in</th>
                  <th>
                    <span className="sr-only">Actions</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {list.map((u) => {
                  const self = u.id === me?.id;
                  return (
                    <tr key={u.id} className="border-t border-hairline hover:bg-softer">
                      <td className="px-3.5 py-3 pl-5">
                        <div className="font-semibold text-ink">
                          {u.name}
                          {self && <span className="ml-1.5 text-xs text-ink-muted">(you)</span>}
                        </div>
                        <div className="text-xs text-ink-secondary">{u.email}</div>
                      </td>
                      <td className="px-3.5 py-3">
                        <select
                          aria-label={`Role of ${u.name}`}
                          value={u.role}
                          disabled={self || update.isPending}
                          onChange={(e) =>
                            update.mutate({ id: u.id, body: { role: e.target.value as Role } })
                          }
                          className="field-input h-9 w-auto"
                        >
                          <option value="doctor">Doctor</option>
                          <option value="admin">Admin</option>
                        </select>
                      </td>
                      <td className="px-3.5 py-3">
                        <span
                          className={cn(
                            'inline-flex h-6 items-center gap-1 rounded-full px-2.5 text-xs font-semibold',
                            u.isActive ? 'chip-low' : 'chip-neutral',
                          )}
                        >
                          <span aria-hidden="true">{u.isActive ? '●' : '○'}</span>
                          {u.isActive ? 'Active' : 'Deactivated'}
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-3.5 py-3 text-xs text-ink-secondary">
                        {u.lastLoginAt ? relativeTime(u.lastLoginAt) : 'never'}
                      </td>
                      <td className="px-3.5 py-3 pr-5">
                        <div className="flex justify-end gap-1.5 whitespace-nowrap">
                          <Button
                            size="sm"
                            variant="ghost"
                            disabled={reset.isPending}
                            onClick={() => {
                              if (
                                window.confirm(
                                  `Reset the password of ${u.name}? Their current password stops working.`,
                                )
                              )
                                reset.mutate(u.id);
                            }}
                          >
                            Reset password
                          </Button>
                          {!self && (
                            <Button
                              size="sm"
                              variant={u.isActive ? 'secondary' : 'primary'}
                              disabled={update.isPending}
                              onClick={() => {
                                if (
                                  !u.isActive ||
                                  window.confirm(
                                    `Deactivate ${u.name}? They are signed out at once.`,
                                  )
                                )
                                  update.mutate({ id: u.id, body: { isActive: !u.isActive } });
                              }}
                            >
                              {u.isActive ? 'Deactivate' : 'Reactivate'}
                            </Button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}

function AddUser({ onCreated }: { onCreated: (data: UserWithPassword) => void }) {
  const [form, setForm] = useState<CreateUserRequest>({ name: '', email: '', role: 'doctor' });
  const create = useMutation({
    mutationFn: (body: CreateUserRequest) => postData<UserWithPassword>('/users', body),
    onSuccess: (data) => {
      setForm({ name: '', email: '', role: 'doctor' });
      onCreated(data);
    },
  });

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    create.mutate(form);
  };

  return (
    <Card title="Add a user" subtitle="A password is generated and shown once.">
      <form
        onSubmit={onSubmit}
        className="grid items-end gap-3.5 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_220px_auto]"
      >
        <label className="flex flex-col gap-1.5 text-[13px] font-semibold text-ink">
          Full name
          <input
            required
            minLength={2}
            value={form.name}
            onChange={(e) => setForm({ ...form, name: e.target.value })}
            placeholder="Dr. Mariam Adel"
            className="field-input w-full text-sm font-normal"
          />
        </label>
        <label className="flex flex-col gap-1.5 text-[13px] font-semibold text-ink">
          Email
          <input
            required
            type="email"
            value={form.email}
            onChange={(e) => setForm({ ...form, email: e.target.value })}
            placeholder="name@hospital.org"
            className="field-input w-full text-sm font-normal"
          />
        </label>
        <label className="flex flex-col gap-1.5 text-[13px] font-semibold text-ink">
          Role
          <select
            value={form.role}
            onChange={(e) => setForm({ ...form, role: e.target.value as Role })}
            className="field-input w-full font-normal"
          >
            <option value="doctor">Doctor — clinical work</option>
            <option value="admin">Admin — manages the site</option>
          </select>
        </label>
        <Button
          type="submit"
          variant="primary"
          disabled={create.isPending}
          className="h-[44px] whitespace-nowrap"
        >
          <Icon name="plus" size={16} strokeWidth={2} />
          {create.isPending ? 'Adding…' : 'Add user'}
        </Button>
      </form>
      {create.error && (
        <p role="alert" className="note-critical mt-3 px-3 py-2 text-xs">
          {apiErrorMessage(create.error)}
        </p>
      )}
    </Card>
  );
}

/** The one time a password is visible. Copy it, then dismiss. */
function IssuedPassword({
  title,
  data,
  onClose,
}: {
  title: string;
  data: UserWithPassword;
  onClose: () => void;
}) {
  const [copied, setCopied] = useState(false);
  const copy = () => {
    void navigator.clipboard
      ?.writeText(data.password)
      .then(() => setCopied(true))
      .catch(() => setCopied(false));
  };
  return (
    <div role="status" className="note-warning flex flex-wrap items-center gap-4 px-4 py-3.5">
      <div className="min-w-0 flex-1">
        <p className="text-sm font-semibold text-ink">{title}</p>
        <p className="mt-0.5 text-xs text-ink-secondary">
          {data.user.email} · give them this password now; it is not shown again.
        </p>
      </div>
      <code className="tnum rounded-control bg-surface-1 px-3 py-2 font-mono text-sm text-ink">
        {data.password}
      </code>
      <Button size="sm" onClick={copy}>
        {copied ? 'Copied' : 'Copy'}
      </Button>
      <Button size="sm" variant="ghost" onClick={onClose}>
        Done
      </Button>
    </div>
  );
}
