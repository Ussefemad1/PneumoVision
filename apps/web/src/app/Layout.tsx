import { useEffect, useRef, type RefObject } from 'react';
import { flushSync } from 'react-dom';
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom';

import { cn } from '../lib/cn.js';
import { resolvedTheme, useTheme } from '../lib/theme.js';
import { Icon, type IconName } from '../components/icons.jsx';
import { LogoMark, Wordmark } from '../components/Logo.jsx';
import { useAuth } from './auth.jsx';

/**
 * App shell: a navy sidebar beside the content column.
 *
 * Below 900px the sidebar becomes a wrapping top bar rather than a drawer —
 * there is no hamburger and nothing is hidden behind a toggle, so every
 * destination stays one tap away and nothing a test asserts on can be
 * responsively hidden.
 */

type NavItem = { to: string; label: string; icon: IconName; end?: boolean | undefined };

/** A doctor's workspace: the clinical pages. */
const DOCTOR_NAV: NavItem[] = [
  { to: '/', label: 'Overview', icon: 'grid', end: true },
  { to: '/patients', label: 'Patients', icon: 'users' },
  { to: '/analyze', label: 'Analyses', icon: 'history' },
  { to: '/help', label: 'Help', icon: 'info' },
];

/** An admin's workspace: accounts, oversight, the activity log. No patient data. */
const ADMIN_NAV: NavItem[] = [
  { to: '/users', label: 'Users', icon: 'shield' },
  { to: '/analyze', label: 'All analyses', icon: 'history' },
  { to: '/activity', label: 'Activity log', icon: 'pulse' },
  { to: '/help', label: 'Help', icon: 'info' },
];

/** Browser-tab title per route, so a page change is announced and history entries are distinct. */
const PAGE_TITLES: [RegExp, string][] = [
  [/^\/$/, 'Dashboard'],
  [/^\/patients/, 'Patients'],
  [/^\/analyze\/new/, 'New analysis'],
  [/^\/analyze/, 'Analyses'],
  [/^\/help/, 'Help'],
  [/^\/users/, 'Users'],
  [/^\/activity/, 'Activity log'],
  [/^\/replay/, 'ICU Replay'],
  [/^\/stays\//, 'Patient stay'],
  [/^\/predictions\//, 'Analysis result'],
];

export function pageTitle(pathname: string): string {
  const hit = PAGE_TITLES.find(([re]) => re.test(pathname));
  return hit ? `${hit[1]} · PneumoVision` : 'PneumoVision';
}

/**
 * On every route change after the first: set the tab title and move keyboard
 * focus to the new page's heading (or <main> while it is still loading), so
 * screen-reader users hear that the page changed and keyboard users do not
 * stay stranded in the sidebar.
 */
function useRouteAnnouncement(mainRef: RefObject<HTMLElement | null>) {
  const { pathname } = useLocation();
  const first = useRef(true);
  useEffect(() => {
    document.title = pageTitle(pathname);
    if (first.current) {
      first.current = false;
      return;
    }
    const main = mainRef.current;
    if (!main) return;
    const heading = main.querySelector<HTMLElement>('h1');
    const target = heading ?? main;
    // The new page fades in and settles upward, so the change is easy to follow.
    if (!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
      main.animate?.(
        [
          { opacity: 0, transform: 'translateY(12px)' },
          { opacity: 1, transform: 'none' },
        ],
        { duration: 300, easing: 'cubic-bezier(0.2, 0.8, 0.2, 1)' },
      );
    }
    if (heading && !heading.hasAttribute('tabindex')) heading.setAttribute('tabindex', '-1');
    target.focus({ preventScroll: false });
  }, [pathname, mainRef]);
}

/** Up to two initials, for the avatar. Falls back to a dash, never empty. */
function initials(name: string | undefined): string {
  const parts = (name ?? '').trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return '?';
  return parts
    .slice(0, 2)
    .map((p) => p[0]?.toUpperCase() ?? '')
    .join('');
}

export function Layout() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const isDoctor = user?.role === 'doctor';
  const nav = isDoctor ? DOCTOR_NAV : ADMIN_NAV;
  const mainRef = useRef<HTMLElement>(null);
  useRouteAnnouncement(mainRef);
  const { pathname } = useLocation();
  // Which main entry is open: the blue block slides to it (rows are 42px + 2px).
  const current = nav.findIndex((item) =>
    item.end ? pathname === item.to : pathname === item.to || pathname.startsWith(`${item.to}/`),
  );

  const navClass = ({ isActive }: { isActive: boolean }) =>
    cn(
      'flex h-[42px] items-center gap-3 rounded-control px-3 text-[17px] transition',
      isActive
        ? 'nav-active font-bold text-white'
        : 'font-medium text-sidebar-muted hover:bg-sidebar-active hover:text-sidebar-ink',
    );

  return (
    <div className="flex min-h-screen flex-col min-[900px]:flex-row">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-50 focus:rounded-control focus:bg-surface-1 focus:px-4 focus:py-2.5 focus:text-sm focus:font-semibold focus:text-ink focus:shadow-card focus:outline focus:outline-2 focus:outline-offset-2 focus:outline-[var(--accent)]"
      >
        Skip to main content
      </a>
      <nav
        aria-label="Main"
        className={cn(
          'film-rail flex flex-wrap items-center gap-2 border-b border-white/[0.08] bg-sidebar p-3 print:hidden',
          'min-[900px]:sticky min-[900px]:top-0 min-[900px]:h-screen min-[900px]:w-[248px]',
          'min-[900px]:border-b-0 min-[900px]:border-r min-[900px]:border-r-white/[0.08]',
          'min-[900px]:flex-none min-[900px]:flex-col min-[900px]:flex-nowrap',
          'min-[900px]:items-stretch min-[900px]:gap-0 min-[900px]:overflow-y-auto min-[900px]:px-4 min-[900px]:py-5',
        )}
      >
        <button
          onClick={() => void navigate('/')}
          className="flex items-center gap-2.5 rounded-control px-1 text-left min-[900px]:px-2 min-[900px]:pb-5 min-[900px]:pt-1"
        >
          <span
            aria-hidden="true"
            className="grid h-10 w-10 flex-none place-items-center rounded-[11px] bg-white/[0.08]"
          >
            <LogoMark size={30} onDark />
          </span>
          <span className="min-w-0">
            <span className="block font-display text-[24px] font-extrabold leading-6 text-sidebar-ink">
              <Wordmark tone="muted" />
            </span>
            <span className="block text-xs text-sidebar-muted">Clinical decision support</span>
          </span>
        </button>

        {isDoctor && (
          <NavLink
            to="/analyze/new"
            className="flex h-11 items-center press justify-center gap-2 rounded-control bg-cta px-4 text-[17px] font-bold text-cta-ink transition hover:brightness-105 min-[900px]:mb-5 min-[900px]:w-full"
          >
            <Icon name="plus" size={18} strokeWidth={2} />
            New analysis
          </NavLink>
        )}

        <div className="relative flex flex-wrap gap-0.5 min-[900px]:flex-col">
          {current >= 0 && (
            <span
              aria-hidden="true"
              className="nav-slide"
              style={{ transform: `translateY(${current * 44}px)` }}
            />
          )}
          {nav.map((item) => (
            <NavLink key={item.to} to={item.to} end={item.end ?? false} className={navClass}>
              <Icon name={item.icon} />
              <span className="min-[900px]:flex-1">{item.label}</span>
            </NavLink>
          ))}
        </div>

        <div
          aria-hidden="true"
          className="hidden min-[900px]:block min-[900px]:min-h-6 min-[900px]:flex-1"
        />
        <div
          aria-hidden="true"
          className="hidden h-px bg-white/[0.12] min-[900px]:mx-1 min-[900px]:mb-3 min-[900px]:mt-2 min-[900px]:block"
        />

        {isDoctor && (
          <div className="flex min-[900px]:flex-col">
            <NavLink to="/replay" className={navClass}>
              <Icon name="play" />
              <span className="min-[900px]:flex-1">ICU Replay</span>
            </NavLink>
          </div>
        )}

        <ThemeToggle className="min-[900px]:mt-1" />

        <UserCard
          name={user?.name}
          role={user?.role}
          onSignOut={() => void logout()}
          className="ml-auto min-[900px]:ml-0 min-[900px]:mt-3"
        />
      </nav>

      <main
        id="main"
        ref={mainRef}
        tabIndex={-1}
        className="flex w-full min-w-0 max-w-[1440px] flex-1 flex-col gap-[22px] px-4 py-6 min-[900px]:px-10 min-[900px]:py-7 focus:outline-none print:p-0"
      >
        <div className="min-w-0 flex-1">
          <Outlet />
        </div>
      </main>
    </div>
  );
}

/**
 * The signed-in user and sign out. Nothing opens from here: the full name
 * shows on hover (and to screen readers) because the card truncates it.
 *
 * Sign out is an always-visible icon button: app/auth.test.tsx clicks it.
 */
function UserCard({
  name,
  role,
  onSignOut,
  className,
}: {
  name: string | undefined;
  role: string | undefined;
  onSignOut: () => void;
  className?: string | undefined;
}) {
  return (
    <div
      className={cn(
        'flex items-center gap-1.5 rounded-control border border-white/[0.2] p-1.5',
        className,
      )}
    >
      <div className="group relative flex min-w-0 flex-1 items-center gap-2.5 rounded-lg px-1 py-0.5">
        <span
          aria-hidden="true"
          className="grid h-[34px] w-[34px] flex-none place-items-center rounded-full bg-sidebar-active text-[13px] font-semibold text-sidebar-ink"
        >
          {initials(name)}
        </span>
        <span className="hidden min-w-0 min-[900px]:block">
          <span className="block truncate text-[15px] font-semibold text-sidebar-ink">{name}</span>
          <span className="block truncate text-xs capitalize text-sidebar-muted">{role}</span>
        </span>
        {name && (
          <span
            role="tooltip"
            className="pointer-events-none absolute bottom-full left-0 z-20 mb-2 hidden max-w-[260px] whitespace-normal break-words rounded-lg bg-surface-1 px-3 py-2 text-[13px] font-semibold text-ink shadow-card group-hover:block"
          >
            {name}
          </span>
        )}
      </div>
      {/* No navigate here: RequireAuth redirects once the session is cleared. */}
      <button
        aria-label="Sign out"
        onClick={onSignOut}
        className="grid h-9 w-9 flex-none place-items-center rounded-lg text-sidebar-muted transition hover:bg-sidebar-active hover:text-sidebar-ink"
      >
        <Icon name="out" />
      </button>
    </div>
  );
}

/** One switch between light and dark, starting from whatever is showing now. */
/** Fades the whole page from one theme to the other where the browser can. */
function crossFade(change: () => void) {
  if (typeof document.startViewTransition === 'function') {
    document.startViewTransition(() => flushSync(change));
  } else {
    change();
  }
}

function ThemeToggle({ className }: { className?: string }) {
  const { choice, setChoice } = useTheme();
  const dark = resolvedTheme(choice) === 'dark';
  return (
    <button
      type="button"
      role="switch"
      aria-checked={dark}
      aria-label="Dark theme"
      onClick={() => crossFade(() => setChoice(dark ? 'light' : 'dark'))}
      className={cn(
        'flex h-[42px] items-center gap-3 rounded-control px-3 text-sm font-medium text-sidebar-muted transition hover:bg-sidebar-active hover:text-sidebar-ink',
        className,
      )}
    >
      <Icon name={dark ? 'moon' : 'sun'} />
      <span className="hidden min-[900px]:block min-[900px]:flex-1 min-[900px]:text-left">
        {dark ? 'Dark theme' : 'Light theme'}
      </span>
      <span
        aria-hidden="true"
        className={cn(
          'relative h-5 w-9 flex-none rounded-full transition',
          dark ? 'bg-accent' : 'bg-white/[0.18]',
        )}
      >
        <span
          className={cn(
            'absolute top-0.5 h-4 w-4 rounded-full bg-white shadow transition-all',
            dark ? 'left-[18px]' : 'left-0.5',
          )}
        />
      </span>
    </button>
  );
}
