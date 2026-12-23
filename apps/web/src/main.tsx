// Self-hosted type, bundled so it is right with no network. Sofia Sans in two
// widths: semi condensed for reading, condensed for titles and big numbers.
import '@fontsource-variable/sofia-sans-semi-condensed';
import '@fontsource-variable/sofia-sans-condensed';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';

import { App } from './app/App.js';
import { initTheme } from './lib/theme.js';
import './styles/index.css';

// Applied before the first paint so there is no flash of the wrong theme.
initTheme();

const container = document.getElementById('root');
if (!container) throw new Error('#root not found');

createRoot(container).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
