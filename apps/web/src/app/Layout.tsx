import { useEffect, useRef, useState, type RefObject } from 'react';
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';

import { getData } from '../lib/api.js';
import { cn } from '../lib/cn.js';
import { useTheme, type ThemeChoice } from '../lib/theme.js';
import { Icon, type IconName } from '../components/icons.jsx';
import { LogoMark, Wordmark } from '../components/Logo.jsx';
import { useAuth } from './auth.jsx';

/**
 * App shell: a white sidebar beside the content column (apps/web/DESIGN.md).
 *
 * Below 900px the sidebar becomes a top bar whose links sit in one
 * horizontally scrolling row rather than a drawer — there is no hamburger and
 * nothing is hidden behind a toggle, so every destination stays one tap away
 * and nothing a test asserts on can be responsively hidden.
 */

const NAV: { to: string; label: string; icon: IconName; end?: boolean | undefined }[] = [
  { to: '/', label: 'Overview', icon: 'grid', end: true },
  { to: '/patients', label: 'Patients', icon: 'users' },
  { to: '/analyze', label: 'Analyses', icon: 'history' },
  { to: '/alerts', label: 'Alerts', icon: 'bell' },
  { to: '/models', label: 'Models', icon: 'chart' },
];

/** Browser-tab title per route, so a page change is announced and history entries are distinct. */
const PAGE_TITLES: [RegExp, string][] = [
  [/^\/$/, 'Ward overview'],
  [/^\/patients/, 'Patients'],
  [/^\/analyze\/new/, 'New analysis'],
  [/^\/analyze/, 'Analyses'],
  [/^\/alerts/, 'Alerts'],
  [/^\/models/, 'Models'],
  [/^\/replay/, 'ICU Replay'],
  [/^\/stays\//, 'Patient stay'],
  [/^\/predictions\//, 'Prediction report'],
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
    if (heading && !heading.hasAttribute('tabindex')) heading.setAttribute('tabindex', '-1');
    target.focus({ preventScroll: false });
  }, [pathname, mainRef]);
}

/** Up to two initials, for the avatar. Falls back to a dash, never empty. */
function initials(name: string | undefined): string {
  const parts = (name ?? '').trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return '—';
  return parts
    .slice(0, 2)
    .map((p) => p[0]?.toUpperCase() ?? '')
    .join('');
}

export function Layout() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const { data: openAlerts } = useQuery({
    queryKey: ['alerts', { status: 'open' }],
    queryFn: () => getData<unknown[]>('/alerts', { status: 'open' }),
    refetchInterval: 30_000,
  });
  const alertCount = openAlerts?.length ?? 0;
  const mainRef = useRef<HTMLElement>(null);
  useRouteAnnouncement(mainRef);

  const { pathname } = useLocation();
  const navClass = ({ isActive }: { isActive: boolean }) =>
    cn(
      'flex h-9 flex-none items-center gap-2.5 whitespace-nowrap rounded-control px-2.5 text-sm transition max-[599px]:h-11',
      'focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
      isActive
        ? 'bg-sidebar-active font-semibold text-accent-ink'
        : 'font-medium text-sidebar-muted hover:bg-surface-hover hover:text-sidebar-ink',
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
          'grid grid-cols-[1fr_auto] items-center gap-x-2 gap-y-2 border-b border-hairline bg-sidebar px-3 py-2.5',
          'min-[900px]:sticky min-[900px]:top-0 min-[900px]:flex min-[900px]:h-screen min-[900px]:w-[240px]',
          'min-[900px]:border-b-0 min-[900px]:border-r',
          'min-[900px]:flex-none min-[900px]:flex-col',
          'min-[900px]:items-stretch min-[900px]:gap-0 min-[900px]:overflow-y-auto min-[900px]:px-3 min-[900px]:py-4',
        )}
      >
        <button
          onClick={() => void navigate('/')}
          className="flex min-w-0 items-center gap-2.5 rounded-control px-1 py-1 text-left focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent min-[900px]:mb-4 min-[900px]:px-1.5"
        >
          <span
            aria-hidden="true"
            className="grid h-8 w-8 flex-none place-items-center rounded-control bg-accent"
          >
            <LogoMark size={24} onDark />
          </span>
          <span className="min-w-0">
            <span className="block text-[15px] font-bold leading-5 tracking-[-0.01em] text-sidebar-ink">
              <Wordmark />
            </span>
            <span className="block text-xs leading-4 text-sidebar-muted">
              Clinical decision support
            </span>
          </span>
        </button>

        <UserCard
          name={user?.name}
          role={user?.role}
          onSignOut={() => void logout()}
          className="min-[900px]:order-last min-[900px]:mt-3"
        />

        <NavLink
          to="/analyze/new"
          className="col-span-2 flex h-9 items-center justify-center gap-2 rounded-control bg-cta px-4 text-sm font-semibold text-cta-ink shadow-card transition hover:bg-accent-hover focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent max-[599px]:h-11 min-[900px]:mb-5 min-[900px]:w-full"
        >
          <Icon name="plus" size={16} strokeWidth={2} />
          New analysis
        </NavLink>

        <div className="col-span-2 -mx-3 flex gap-0.5 overflow-x-auto px-3 min-[900px]:mx-0 min-[900px]:flex-col min-[900px]:overflow-visible min-[900px]:px-0">
          <div className="eyebrow hidden px-2.5 pb-1.5 min-[900px]:block">Workspace</div>
          {NAV.map((item) => (
            <NavLink key={item.to} to={item.to} end={item.end ?? false} className={navClass}>
              <Icon name={item.icon} size={17} />
              <span className="min-[900px]:flex-1">{item.label}</span>
              {item.to === '/alerts' && alertCount > 0 && (
                <span className="tnum flex h-5 min-w-[20px] items-center justify-center rounded-full bg-status-critical px-1.5 text-xs font-semibold text-accent-on">
                  {alertCount}
                </span>
              )}
            </NavLink>
          ))}
          <div className="eyebrow hidden px-2.5 pb-1.5 pt-5 min-[900px]:block">Tools</div>
          <NavLink to="/replay" className={navClass}>
            <Icon name="play" size={17} />
            <span className="min-[900px]:flex-1">ICU Replay</span>
          </NavLink>
        </div>

        <div
          aria-hidden="true"
          className="hidden min-[900px]:block min-[900px]:min-h-6 min-[900px]:flex-1"
        />
      </nav>

      <main
        id="main"
        ref={mainRef}
        tabIndex={-1}
        className="flex w-full min-w-0 max-w-[1360px] flex-1 flex-col px-4 py-5 focus:outline-none min-[900px]:px-8 min-[900px]:py-7"
      >
        <div key={pathname} className="page-enter min-w-0 flex-1">
          <Outlet />
        </div>
      </main>
    </div>
  );
}

/**
 * User card plus the theme popover.
 *
 * Sign out is its own always-visible icon button, never inside the popover:
 * app/auth.test.tsx clicks it directly without opening any menu.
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
  const [open, setOpen] = useState(false);
  const wrap = useRef<HTMLDivElement>(null);

  // Plain document listeners: no ResizeObserver, IntersectionObserver,
  // <dialog> or the Popover API, none of which exist in jsdom — and
  // auth.test.tsx mounts this whole shell.
  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (!wrap.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  return (
    <div ref={wrap} className={cn('relative', className)}>
      {open && (
        <div className="popover absolute right-0 top-full z-20 mt-2 w-60 p-3 min-[900px]:bottom-full min-[900px]:left-0 min-[900px]:top-auto min-[900px]:mb-2 min-[900px]:w-auto">
          <ThemeChoices />
        </div>
      )}
      <div className="flex items-center gap-1 rounded-card border-hairline min-[900px]:border min-[900px]:p-1.5">
        <button
          onClick={() => setOpen((v) => !v)}
          aria-expanded={open}
          aria-label="Account and theme"
          className="flex min-w-0 flex-1 items-center gap-2.5 rounded-control px-1 py-0.5 text-left transition hover:bg-surface-hover focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent"
        >
          <span
            aria-hidden="true"
            className="grid h-8 w-8 flex-none place-items-center rounded-full bg-softer text-xs font-semibold text-accent-ink"
          >
            {initials(name)}
          </span>
          <span className="hidden min-w-0 min-[900px]:block">
            <span className="block truncate text-[13px] font-semibold text-sidebar-ink">
              {name}
            </span>
            <span className="block truncate text-xs capitalize text-sidebar-muted">{role}</span>
          </span>
          <Icon
            name="up"
            size={16}
            className="hidden flex-none text-sidebar-muted min-[900px]:block"
          />
        </button>
        {/* No navigate here: RequireAuth redirects once the session is cleared. */}
        <button
          aria-label="Sign out"
          onClick={onSignOut}
          className="grid h-9 w-9 flex-none place-items-center rounded-control text-sidebar-muted transition hover:bg-surface-hover hover:text-sidebar-ink focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent max-[599px]:h-11 max-[599px]:w-11"
        >
          <Icon name="out" />
        </button>
      </div>
    </div>
  );
}

function ThemeChoices() {
  const { choice, setChoice } = useTheme();
  const options: { value: ThemeChoice; label: string }[] = [
    { value: 'light', label: 'Light' },
    { value: 'dark', label: 'Dark' },
    { value: 'system', label: 'System' },
  ];
  return (
    <>
      <div className="eyebrow mb-2">Theme</div>
      <div
        role="radiogroup"
        aria-label="Colour theme"
        className="flex gap-0.5 rounded-control border border-hairline bg-surface-3 p-0.5"
      >
        {options.map((option) => (
          <button
            key={option.value}
            role="radio"
            aria-checked={choice === option.value}
            onClick={() => setChoice(option.value)}
            className={cn(
              'h-8 flex-1 rounded-[5px] px-2.5 text-xs transition',
              choice === option.value
                ? 'bg-surface-1 font-semibold text-ink shadow-card ring-1 ring-[var(--border)]'
                : 'font-medium text-ink-secondary hover:text-ink',
            )}
          >
            {option.label}
          </button>
        ))}
      </div>
    </>
  );
}
