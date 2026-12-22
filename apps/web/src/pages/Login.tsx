import { useState, type FormEvent } from 'react';
import { Navigate, useNavigate } from 'react-router-dom';

import { useAuth } from '../app/auth.jsx';
import { apiErrorMessage } from '../lib/api.js';
import { Button } from '../components/ui.jsx';
import { LogoMark, Wordmark } from '../components/Logo.jsx';

/**
 * Sign-in. The lungs artwork is purely decorative (alt="") and sits behind a
 * radial glow; the heading block gets its own halo so the wordmark stays
 * readable over the artwork in both themes.
 *
 * The two artwork variants are swapped with Tailwind's `dark:` variant — the
 * one place it is still the right tool, because this is an asset swap, not a
 * colour. It covers both theme paths: lib/theme.ts mirrors a `.dark` class as
 * well as stamping `data-theme`.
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
    <div className="login">
      <div className="login-film" aria-hidden="true" />
      <div className="login-panel">
        <div className="login-brand">
          <LogoMark size={44} />
          <h1>
            <Wordmark />
          </h1>
          <p>See the reasoning behind every risk score.</p>
        </div>
        <form
          onSubmit={onSubmit}
          className="flex w-full flex-col gap-[18px]"
        >
          <label className="flex flex-col gap-2 text-[13px] font-semibold text-ink" htmlFor="email">
            Email
            <input
              id="email"
              type="email"
              autoComplete="username"
              placeholder="name@hospital.org"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="field-input w-full text-sm font-normal"
            />
          </label>

          <label
            className="flex flex-col gap-2 text-[13px] font-semibold text-ink"
            htmlFor="password"
          >
            Password
            <input
              id="password"
              type="password"
              autoComplete="current-password"
              placeholder="••••••••"
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="field-input w-full text-sm font-normal"
            />
          </label>

          {error && (
            <p
              role="alert"
              className="note-critical flex items-start gap-2 px-3.5 py-3 text-[13px]"
            >
              <span aria-hidden="true">■</span>
              {error}
            </p>
          )}

          <Button type="submit" variant="primary" className="h-[50px] w-full" disabled={submitting}>
            {submitting ? 'Signing in…' : 'Sign in'}
          </Button>

          {/* TODO(phase-3): TOTP step at /login/mfa, mandatory for admin. */}
        </form>
      </div>
    </div>
  );
}
