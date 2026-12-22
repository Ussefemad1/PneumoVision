// Self-hosted Inter (variable, 100-900). Bundled rather than fetched from
// Google Fonts so type is correct with no network — the demo may be presented
// offline. Registers the family as 'Inter Variable'.
import '@fontsource-variable/inter';
import '@fontsource-variable/archivo/wdth.css';
import '@fontsource-variable/atkinson-hyperlegible-next';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';

import { App } from './app/App.js';
import { initTheme } from './lib/theme.js';
import './styles/index.css';

// Applied before the first paint so there is no flash of the wrong theme.
initTheme();
document.documentElement.dataset.look = (import.meta.env as Record<string, string>).VITE_LOOK ?? 'film';

const container = document.getElementById('root');
if (!container) throw new Error('#root not found');

createRoot(container).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
