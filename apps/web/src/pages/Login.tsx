import { useState, type FormEvent } from 'react';
import { Navigate, useNavigate } from 'react-router-dom';

import { useAuth } from '../app/auth.jsx';
import { apiErrorMessage } from '../lib/api.js';
import { Button } from '../components/ui.jsx';
import { Icon } from '../components/icons.jsx';
import { LogoMark, Wordmark } from '../components/Logo.jsx';

/**
 * Sign-in: a form column beside a quiet artwork panel (apps/web/DESIGN.md).
 * The lungs artwork is decorative (alt=""). The two variants are swapped with
 * Tailwind's `dark:` variant — an asset swap, not a colour; lib/theme.ts
 * mirrors a `.dark` class as well as stamping `data-theme`.
 */
export function LoginPage() {
  const { user, isLoading, login } = useAuth();
  const navigate = useNavigate();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  if (!isLoading && user) return <Navigate to="/" replace />;

  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    setError(null);
    setSubmitting(true);
    login(email, password)
      .then(() => navigate('/', { replace: true }))
      .catch((err: unknown) => setError(apiErrorMessage(err, 'Sign-in failed')))
      .finally(() => setSubmitting(false));
  };

  return (
    <div className="grid min-h-screen bg-surface-1 min-[960px]:grid-cols-[minmax(420px,520px)_1fr]">
      <div className="flex flex-col px-6 py-8 min-[560px]:px-12">
        <div className="flex items-center gap-2.5">
          <span
            aria-hidden="true"
            className="grid h-9 w-9 place-items-center rounded-control bg-accent"
          >
            <LogoMark size={26} onDark />
          </span>
          <span className="text-[17px] font-bold tracking-[-0.01em] text-ink">
            <Wordmark />
          </span>
        </div>

        <div className="mx-auto flex w-full max-w-[360px] flex-1 flex-col justify-center py-12">
          <h1 className="text-[26px] font-semibold leading-8 tracking-[-0.02em] text-ink">
            Sign in
          </h1>
          <p className="mt-1.5 text-sm text-ink-secondary">
            Multimodal risk scores for pneumonia and mortality, with the reasoning behind each one.
          </p>

          <form onSubmit={onSubmit} className="mt-8 flex flex-col gap-4">
            <label
              className="flex flex-col gap-1.5 text-[13px] font-medium text-ink"
              htmlFor="email"
            >
              Email
              <input
                id="email"
                type="email"
                autoComplete="username"
                placeholder="name@hospital.org"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="field-input w-full font-normal"
              />
            </label>

            <label
              className="flex flex-col gap-1.5 text-[13px] font-medium text-ink"
              htmlFor="password"
            >
              Password
              <input
                id="password"
                type="password"
                autoComplete="current-password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="field-input w-full font-normal"
              />
            </label>

            {error && (
              <p
                role="alert"
                className="note-critical flex items-start gap-2 px-3 py-2.5 text-[13px]"
              >
                <Icon name="alert" size={16} className="mt-px flex-none" />
                {error}
              </p>
            )}

            <Button
              type="submit"
              variant="primary"
              className="mt-2 h-10 w-full"
              disabled={submitting}
            >
              {submitting ? 'Signing in…' : 'Sign in'}
            </Button>

            {/* TODO(phase-3): TOTP step at /login/mfa, mandatory for admin. */}
          </form>
        </div>
      </div>

      <div
        aria-hidden="true"
        className="relative hidden overflow-hidden border-l border-hairline bg-surface-2 min-[960px]:block"
      >
        <img
          src="/brand/lungs-light.png"
          alt=""
          className="pointer-events-none absolute left-1/2 top-1/2 w-[900px] max-w-none -translate-x-1/2 -translate-y-1/2 opacity-60 dark:hidden"
        />
        <img
          src="/brand/lungs-dark.png"
          alt=""
          className="pointer-events-none absolute left-1/2 top-1/2 hidden w-[900px] max-w-none -translate-x-1/2 -translate-y-1/2 opacity-40 dark:block"
        />
        <div className="absolute inset-x-0 bottom-0 p-10">
          <div className="popover max-w-[420px] p-5">
            <div className="eyebrow">MedPatch confidence-guided fusion</div>
            <p className="mt-1.5 text-sm text-ink">
              Vitals, chest X-rays and radiology reports, fused into one score — with each
              source&apos;s own reading shown beside it.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
