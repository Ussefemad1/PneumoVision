# DESIGN.md — PneumoVision web app

> A calm clinical instrument: white surfaces, one blue, numbers first, nothing that moves unless you touched it.

Produced with the `web-design` skill (Phase B). Every colour, size and state
below is implemented as a CSS variable in `src/styles/index.css` and reached
through the Tailwind theme in `tailwind.config.js`. Change a value here, then
there — never in a component.

## 1. Visual Theme & Atmosphere

**Style**: Clinical clean (Swiss Grid × Minimal Pure, after IBM Carbon and Linear's light theme)
**Keywords**: precise, quiet, legible, dense, trustworthy, neutral, tabular
**Tone**: a well-run ICU workstation — NOT a marketing site, NOT playful, NOT dark-neon
**Feel**: like a printed lab report that happens to be interactive.

**Scene**: Dashboard / App UI (`scene-defaults.md`): sidebar + top content column, dense tables, KPI tiles, data cards.
**Interaction Tier**: L1 — refined static (hover/focus states, one soft content fade on route change).
**Dependencies**: CSS only. No GSAP, no scroll libraries.

## 2. Color Palette & Roles

```css
:root {
  /* Backgrounds */
  --surface-2: #f6f7f9; /* page plane */
  --surface-1: #ffffff; /* cards, tables, sidebar, inputs */
  --surface-3: #f9fafb; /* table headers, wells, segmented tracks */
  --surface-hover: #f2f4f7; /* row / ghost-button hover */

  /* Borders */
  --border: #e3e6eb; /* every hairline */
  --border-strong: #cdd2da; /* input hover, dashed drop zones */

  /* Text */
  --text-primary: #0f172a; /* titles, values        16.9:1 on white */
  --text-secondary: #475467; /* body, descriptions     7.6:1 */
  --text-muted: #5b6472; /* labels, meta           5.9:1 */

  /* Accent (UI chrome only — never a data series) */
  --accent: #1f4fd1; /* primary buttons, active nav, focus   6.6:1 */
  --accent-hover: #1a43b3;
  --accent-ink: #1a44b8; /* links and accent text */
  --on-accent: #ffffff;
  --soft: #d6e2fb; /* selected track / accent outline */
  --softer: #eef3fd; /* active nav, accent chips, info notes */

  /* RGB helpers for rgba() */
  --accent-rgb: 31, 79, 209;
  --ink-rgb: 15, 23, 42;

  /* Semantic (status ramp, unchanged — CVD-validated, always icon + word) */
  --status-good: #0ca30c;
  --status-good-ink: #0b7a0b;
  --status-warning: #fab219;
  --status-warning-ink: #8a5d00;
  --status-serious: #ec835a;
  --status-serious-ink: #a2482a;
  --status-critical: #d03b3b;
  --status-critical-ink: #b42f2f;

  /* Data series (unchanged — CVD-validated slot order) */
  --series-mortality: #2a78d6;
  --series-pneumonia: #eb6834;
}

:root[data-theme='dark'] {
  /* and prefers-color-scheme: dark */
  --surface-2: #0b0f14;
  --surface-1: #11161d;
  --surface-3: #161c24;
  --surface-hover: #1b222c;
  --border: rgba(255, 255, 255, 0.09);
  --border-strong: rgba(255, 255, 255, 0.18);
  --text-primary: #e6eaf0;
  --text-secondary: #a3adba;
  --text-muted: #8b96a5;
  --accent: #6e9bff;
  --accent-hover: #8aafff;
  --accent-ink: #8db0ff;
  --on-accent: #0b0f14;
  --soft: rgba(110, 155, 255, 0.24);
  --softer: rgba(110, 155, 255, 0.1);
}
```

**Color Rules:**

- Every colour in a component comes from a variable (Tailwind `bg-surface-1`, `text-ink-secondary`, `border-hairline` …). Zero hex in `.tsx`.
- One accent. Blue means "you can act here" or "you are here"; it never encodes risk.
- Risk and severity use only the status ramp, and only with a shape glyph and a word (▲ High, ■ Critical).
- Never put a Tailwind `/alpha` on a token (`bg-surface-1/90` emits nothing); add a token instead.
- Series and status values are not edited without re-running the CVD palette check.

## 3. Typography Rules

**Font Stack:** Inter, self-hosted (`@fontsource-variable/inter`, imported in `src/main.tsx`) so the app renders identically offline. Equivalent CDN import if ever needed:

```css
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
font-family:
  'Inter Variable',
  Inter,
  system-ui,
  -apple-system,
  'Segoe UI',
  sans-serif;
```

| Role                   | Class            | Size | Weight  | Line height | Letter spacing        |
| ---------------------- | ---------------- | ---- | ------- | ----------- | --------------------- |
| Page title (H1)        | `.page-title`    | 24px | 600     | 32px        | -0.015em              |
| Page subtitle          | `.page-subtitle` | 14px | 400     | 20px        | —                     |
| Card title (H2)        | Card header      | 14px | 600     | 20px        | —                     |
| Body                   | default          | 14px | 400     | 20px        | —                     |
| Table cell             | `text-[13px]`    | 13px | 400/500 | 18px        | —                     |
| Label / eyebrow        | `.eyebrow`       | 12px | 500     | 16px        | 0.01em, sentence case |
| KPI number             | Kpi              | 28px | 600     | 1           | -0.02em, tabular      |
| Risk headline          | report           | 26px | 600     | 1.2         | -0.02em               |
| Mono (hashes, run ids) | `font-mono`      | 12px | 400     | 16px        | —                     |

**Typography Rules:**

- Numbers that are compared down a column use `.tnum` (tabular figures).
- Headings are 600, never 800; only the login wordmark is heavier.
- Probabilities are always a percentage with one decimal (`71.0%`).
- **NEVER use**: serif or display faces, all-caps paragraphs, text below 12px, letter-spaced uppercase table headers.

**Text Decoration** (text-decoration-rules.md, restrained style): no gradients, no text shadows on any heading. The login wordmark is two flat colours.

## 4. Component Stylings

### Buttons

```css
.btn {
  height: 36px;
  padding: 0 14px;
  border-radius: var(--radius-control);
  font: 500 14px/1 Inter;
  transition:
    background-color 0.15s,
    border-color 0.15s,
    color 0.15s;
}
.btn-primary {
  background: var(--accent);
  color: var(--on-accent);
}
.btn-primary:hover {
  background: var(--accent-hover);
}
.btn-primary:active {
  background: var(--accent-hover);
  transform: translateY(0.5px);
}
.btn-secondary {
  background: var(--surface-1);
  border: 1px solid var(--border);
  color: var(--text-primary);
}
.btn-secondary:hover {
  background: var(--surface-hover);
  border-color: var(--border-strong);
}
.btn-ghost {
  color: var(--text-secondary);
}
.btn-ghost:hover {
  background: var(--surface-hover);
  color: var(--text-primary);
}
.btn:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
.btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}
/* sm: 30px tall, 12px text. Mobile (<600px): every button ≥ 44px tall. */
```

### Cards

```css
.card {
  background: var(--surface-1);
  border: 1px solid var(--border);
  border-radius: var(--radius-card);
  box-shadow: var(--shadow-card);
}
/* header: 12px 16px, bottom hairline, 14px/600 title, 12px muted subtitle */
/* Cards do not lift on hover (density); interactive rows change background only. */
```

### Navigation (sidebar)

```css
nav.sidebar {
  width: 240px;
  background: var(--sidebar);
  border-right: 1px solid var(--border);
}
.nav-item {
  height: 36px;
  padding: 0 10px;
  border-radius: var(--radius-control);
  color: var(--sidebar-muted);
  font: 500 14px Inter;
}
.nav-item:hover {
  background: var(--surface-hover);
  color: var(--sidebar-ink);
}
.nav-item[aria-current='page'] {
  background: var(--sidebar-active);
  color: var(--accent-ink);
  font-weight: 600;
}
.nav-item:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
```

### Links

```css
a.link {
  color: var(--accent-ink);
  text-underline-offset: 3px;
}
a.link:hover {
  text-decoration: underline;
}
```

### Tags / Badges

```css
.chip-low|moderate|high|critical  /* status tint bg + 1px inset line + ink; always glyph + % + word */
.chip-accent {
  background: var(--softer);
  color: var(--accent-ink);
  box-shadow: inset 0 0 0 1px var(--soft);
}
.chip-neutral {
  background: var(--surface-3);
  color: var(--text-secondary);
  box-shadow: inset 0 0 0 1px var(--border);
}
.badge-on {
  background: var(--surface-3);
  border: 1px solid var(--border);
} /* modality present: ✓ icon */
.badge-off {
  border: 1px dashed var(--border-strong);
  color: var(--text-muted);
} /* missing: – icon */
```

### Inputs

```css
.field-input {
  height: 40px;
  padding: 0 12px;
  border-radius: var(--radius-control);
  border: 1px solid var(--border);
  background: var(--surface-1);
  color: var(--text-primary);
}
.field-input:hover {
  border-color: var(--border-strong);
}
.field-input:focus-visible {
  border-color: var(--accent);
  outline: 3px solid var(--soft);
  outline-offset: 0;
}
.field-input:disabled {
  background: var(--surface-3);
  color: var(--text-muted);
}
```

### Tables

```css
.table-head th {
  font: 500 12px/16px Inter;
  color: var(--text-muted);
  background: var(--surface-3);
  padding: 10px 14px;
  border-bottom: 1px solid var(--border);
  text-transform: none;
}
tbody tr:hover {
  background: var(--surface-hover);
}
```

## 5. Layout Principles

**Container:** content column max 1360px, padding 32px (desktop) / 16px (mobile); sidebar 240px fixed.
**Spacing Scale:** 4 · 8 · 12 · 16 · 20 · 24 · 32. Page sections 20px apart; card padding 16px; table cells 10–14px.
**Grid:**

```css
.kpis {
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(4, minmax(0, 1fr));
}
@media (max-width: 900px) {
  .kpis {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
.report {
  display: grid;
  gap: 16px;
  grid-template-columns: repeat(3, minmax(0, 1fr));
}
```

## 6. Depth & Elevation

| Level     | Treatment                                          | Use                        |
| --------- | -------------------------------------------------- | -------------------------- |
| Flat      | border only                                        | wells, table header, chips |
| Card      | `0 1px 2px rgba(var(--ink-rgb), .05)` + 1px border | every card, KPI tile       |
| Popover   | `0 8px 24px rgba(var(--ink-rgb), .12)` + border    | theme menu, skip link      |
| Dark mode | no shadows; borders carry the structure            | all                        |

## 7. Animation & Interaction

**Motion Philosophy**: motion only confirms an action; data is never hidden behind an animation.
**Tier**: L1. **Dependencies**: none.

### Entrance

```css
@keyframes pv-enter {
  from {
    opacity: 0;
    transform: translateY(4px);
  }
  to {
    opacity: 1;
    transform: none;
  }
}
.page-enter {
  animation: pv-enter 0.18s ease-out both;
} /* keyed on the route */
```

### Scroll Behavior

None (dashboard rule: no scroll reveal — information must be visible immediately). The sidebar is sticky.

### Hover & Focus

```css
* {
  transition-property: background-color, border-color, color;
  transition-duration: 0.15s;
} /* via Tailwind `transition` */
:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
```

### Special Effects

Skeleton shimmer while loading (1.6s, linear). Nothing else.

### Reduced Motion

```css
@media (prefers-reduced-motion: reduce) {
  *,
  *::before,
  *::after {
    animation-duration: 0.01ms !important;
    transition-duration: 0.01ms !important;
  }
  .skeleton::after {
    animation: none;
  }
}
```

## 8. Do's and Don'ts

### Do

- Put the number first: big value, then the band word, then the context.
- Pair every status colour with a glyph and a word.
- Keep one primary button per view.
- Use tabular figures for every column of numbers.
- Show what is missing and why (empty states say what would fill them).
- Keep labels in sentence case.

### Don't

- ❌ No hex colours or `/alpha` modifiers in components.
- ❌ No gradients, glows, glassmorphism or text shadows.
- ❌ No card lift / scale on hover in data views.
- ❌ No scroll-reveal, parallax or animated counters.
- ❌ No uppercase letter-spaced labels or table headers.
- ❌ No emoji or Unicode pictograms as icons; use the inline SVG set (`components/icons.tsx`). Risk-shape glyphs (● ◆ ▲ ■) are data markers, not icons, and stay.
- ❌ Never use the accent blue for risk, and never a status colour for UI chrome.
- ❌ No text smaller than 12px; no grey text below 4.5:1.
- ❌ No more than one font family.

## 9. Responsive Behavior

| Name    | Width     | Key changes                                                                                                |
| ------- | --------- | ---------------------------------------------------------------------------------------------------------- |
| Desktop | ≥ 900px   | 240px sticky sidebar, 4 KPI columns, 3-column report                                                       |
| Tablet  | 600–899px | sidebar becomes a top bar; KPI 2 columns; report 1–2 columns                                               |
| Mobile  | < 600px   | top bar with a horizontally scrolling nav row; KPI 2 columns; tables scroll horizontally inside their card |

**Touch Targets:** 44 × 44px minimum below 600px (buttons, nav items, inputs).
**Collapsing Strategy:** the sidebar's items stay in the DOM and visible; below 900px they become one scrollable row so nothing hides behind a menu button.

```css
@media (max-width: 599px) {
  .btn,
  .nav-item,
  .field-input {
    min-height: 44px;
  }
  .table-scroll {
    overflow-x: auto;
  }
}
```
