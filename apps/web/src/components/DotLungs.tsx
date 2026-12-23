import { useEffect, useRef } from 'react';

/** Indexed by the colour byte in lung-dots.bin (scripts/gen-lung-dots.mjs). */
const PALETTE = ['#5b93f0', '#7fb0ff', '#a9ccff', '#f2f7ff'];
const BYTES_PER_DOT = 8;
/** The scale the dot sizes were drawn for, in pixels per unit. */
const DRAWN_AT = 7.9;

let dotsRequest: Promise<DataView> | null = null;

/** One request for the whole session; a failure is retried on the next visit. */
function loadDots(): Promise<DataView> {
  dotsRequest ??= fetch('/brand/lung-dots.bin')
    .then((res) => {
      if (!res.ok) throw new Error(`lung-dots.bin: ${res.status}`);
      return res.arrayBuffer();
    })
    .then((buffer) => new DataView(buffer))
    .catch((err: unknown) => {
      dotsRequest = null;
      throw err;
    });
  return dotsRequest;
}

/** A repeatable 0..1 value per dot, so every dot keeps its own path and delay. */
const noise = (i: number, salt: number) => {
  const v = Math.sin(i * 12.9898 + salt * 78.233) * 43758.5453;
  return v - Math.floor(v);
};

/**
 * Lungs drawn from a few thousand dots, which drift in and settle into place.
 * Decoration only: it shows no patient and carries no information.
 *
 * `fit="contain"` shows both lungs whole; `fit="cover"` fills a wide, short
 * strip with the upper lungs.
 */
export function DotLungs({
  fit,
  duration,
  className,
}: {
  fit: 'contain' | 'cover';
  duration: number;
  className: string;
}) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    const context = canvas?.getContext('2d');
    if (!canvas || !context) return;

    let dots: DataView | null = null;
    let frame = 0;
    let started = 0;
    let progress = window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 1 : 0;

    const draw = () => {
      if (!dots) return;
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      if (!width || !height) return;
      const ratio = Math.min(2, window.devicePixelRatio || 1);
      if (canvas.width !== Math.round(width * ratio)) canvas.width = Math.round(width * ratio);
      if (canvas.height !== Math.round(height * ratio)) canvas.height = Math.round(height * ratio);

      const scale = fit === 'contain' ? Math.min(width / 106, height / 108) : width / 118;
      const originX = width / 2;
      const originY = height / 2 - (fit === 'contain' ? 47 : 39) * scale;
      const size = Math.max(0.6, Math.min(1.15, scale / DRAWN_AT));

      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      context.clearRect(0, 0, width, height);
      const count = dots.byteLength / BYTES_PER_DOT;
      for (let i = 0; i < count; i++) {
        const at = i * BYTES_PER_DOT;
        const delay = noise(i, 1) * 0.45;
        const t = Math.min(1, Math.max(0, (progress - delay) / 0.55));
        if (t === 0) continue;
        const away = (1 - t) ** 3;
        const angle = noise(i, 2) * Math.PI * 2;
        const distance = (14 + noise(i, 3) * 46) * away;
        const x = dots.getInt16(at, true) / 200 + Math.cos(angle) * distance;
        const y = dots.getInt16(at + 2, true) / 200 + Math.sin(angle) * distance;
        const px = originX + x * scale;
        const py = originY + y * scale;
        if (px < -4 || py < -4 || px > width + 4 || py > height + 4) continue;
        context.globalAlpha = (dots.getUint8(at + 5) / 255) * t;
        context.fillStyle = PALETTE[dots.getUint8(at + 6)] ?? '#5b93f0';
        context.beginPath();
        context.arc(px, py, (dots.getUint8(at + 4) / 40) * size, 0, Math.PI * 2);
        context.fill();
      }
    };

    const step = (now: number) => {
      started ||= now;
      progress = Math.min(1, (now - started) / duration);
      draw();
      if (progress < 1) frame = requestAnimationFrame(step);
    };

    let live = true;
    loadDots()
      .then((data) => {
        if (!live) return;
        dots = data;
        if (progress === 1) draw();
        else frame = requestAnimationFrame(step);
      })
      // Without the dots the panel stays plain black, which is fine.
      .catch(() => undefined);

    const observer = new ResizeObserver(() => {
      if (progress === 1) draw();
    });
    observer.observe(canvas);

    return () => {
      live = false;
      cancelAnimationFrame(frame);
      observer.disconnect();
    };
  }, [fit, duration]);

  return <canvas ref={ref} className={className} aria-hidden="true" />;
}
