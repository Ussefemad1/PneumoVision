import { useState, type FormEvent } from 'react';
import { Navigate, useNavigate } from 'react-router-dom';

import { useAuth } from '../app/auth.jsx';
import { apiErrorMessage } from '../lib/api.js';
import { Button } from '../components/ui.jsx';
import { DotLungs } from '../components/DotLungs.jsx';
import { LogoMark, Wordmark } from '../components/Logo.jsx';

/** Sign-in: lungs made of dots gather on the left, the form sits on the right. */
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
      <DotLungs fit="contain" duration={2600} className="login-film" />
      <div className="login-panel">
        <div className="login-brand">
          <LogoMark size={44} />
          <h1 className="page-title">
            <Wordmark />
          </h1>
          <p>See the reasoning behind every risk score.</p>
        </div>
        <form onSubmit={onSubmit} className="flex w-full flex-col gap-[18px]">
          <label className="flex flex-col gap-2 text-sm font-semibold text-ink" htmlFor="email">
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

          <label className="flex flex-col gap-2 text-sm font-semibold text-ink" htmlFor="password">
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
