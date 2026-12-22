import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, within } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type * as ApiModule from '../lib/api.js';
import { RequireAuth, RequireRole } from './App.js';
import { AuthProvider } from './auth.js';
import { Layout } from './Layout.js';

const { getData } = vi.hoisted(() => ({ getData: vi.fn() }));

vi.mock('../lib/api.js', async (importOriginal) => ({
  ...(await importOriginal<typeof ApiModule>()),
  getData,
}));
vi.mock('../lib/socket.js', () => ({ disconnectSocket: vi.fn() }));

function renderAs(role: 'admin' | 'doctor', path: string) {
  getData.mockImplementation((url: string) =>
    url === '/auth/me'
      ? Promise.resolve({ id: 'u1', email: 'u@pv.local', name: 'Someone', role })
      : Promise.resolve([]),
  );
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        <AuthProvider>
          <Routes>
            <Route element={<RequireAuth />}>
              <Route element={<Layout />}>
                <Route index element={<p>home page</p>} />
                <Route element={<RequireRole role="doctor" />}>
                  <Route path="/patients" element={<p>patients page</p>} />
                </Route>
                <Route element={<RequireRole role="admin" />}>
                  <Route path="/users" element={<p>users page</p>} />
                </Route>
              </Route>
            </Route>
          </Routes>
        </AuthProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe('two roles', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.matchMedia = vi.fn().mockReturnValue({
      matches: false,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    });
  });

  it('gives a doctor the clinical pages and no admin pages', async () => {
    renderAs('doctor', '/users');
    expect(await screen.findByText('home page')).toBeInTheDocument();
    const nav = screen.getByRole('navigation', { name: 'Main' });
    for (const label of ['Overview', 'Patients', 'Analyses', 'New analysis']) {
      expect(within(nav).getByText(label)).toBeInTheDocument();
    }
    // The alerts section is gone from the doctor portal.
    expect(within(nav).queryByText('Alerts')).toBeNull();
    expect(getData).not.toHaveBeenCalledWith('/alerts', expect.anything());
    expect(within(nav).queryByText('Users')).toBeNull();
    expect(within(nav).queryByText('Models')).toBeNull();
  });

  it('gives an admin the admin pages, no clinical pages, and no way to analyze', async () => {
    renderAs('admin', '/patients');
    expect(await screen.findByText('home page')).toBeInTheDocument();
    const nav = screen.getByRole('navigation', { name: 'Main' });
    for (const label of ['Users', 'All analyses', 'Activity log']) {
      expect(within(nav).getByText(label)).toBeInTheDocument();
    }
    for (const label of ['Overview', 'Patients', 'Alerts', 'New analysis', 'ICU Replay']) {
      expect(within(nav).queryByText(label)).toBeNull();
    }
    expect(getData).not.toHaveBeenCalledWith('/alerts', expect.anything());
  });
});
