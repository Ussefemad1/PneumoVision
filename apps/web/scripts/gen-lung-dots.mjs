/**
 * Draws the lungs-made-of-dots artwork as data: public/brand/lung-dots.bin.
 *
 *   node apps/web/scripts/gen-lung-dots.mjs
 *
 * Eight bytes a dot, little-endian: x and y (int16, 1/200 unit; the lungs are
 * about 100 units wide, centred on x = 0), radius (uint8, 1/40), opacity
 * (uint8), colour (uint8, index into the palette in DotLungs.tsx), 0.
 * The seed is fixed, so the output is the same every time.
 */
import { writeFileSync } from 'node:fs';

let seed = 7;
const rand = () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

/** Start point, then cubic Bezier segments: the outline of each lung. */
const OUTLINES = [
  [
    [-14, 9],
    [-24, 7, -33, 20, -39, 37],
    [-46, 56, -49, 74, -47, 88],
    [-46, 93, -42, 92, -38, 89],
    [-29, 82, -19, 80, -11, 83],
    [-7, 84, -7, 79, -8, 72],
    [-9, 62, -7, 54, -7, 44],
    [-7, 32, -6, 12, -14, 9],
  ],
  [
    [14, 9],
    [24, 7, 33, 20, 39, 37],
    [46, 56, 49, 74, 47, 89],
    [46, 94, 42, 93, 38, 90],
    [32, 85, 26, 83, 21, 83],
    [17, 83, 17, 78, 19, 73],
    [22, 65, 18, 59, 12, 55],
    [7, 51, 7, 42, 7, 34],
    [7, 24, 6, 12, 14, 9],
  ],
];

const polygons = OUTLINES.map(([start, ...curves]) => {
  let [x, y] = start;
  const points = [];
  for (const [ax, ay, bx, by, ex, ey] of curves) {
    for (let i = 0; i < 24; i++) {
      const t = i / 24;
      const u = 1 - t;
      points.push([
        u ** 3 * x + 3 * u * u * t * ax + 3 * u * t * t * bx + t ** 3 * ex,
        u ** 3 * y + 3 * u * u * t * ay + 3 * u * t * t * by + t ** 3 * ey,
      ]);
    }
    [x, y] = [ex, ey];
  }
  return points;
});

const inside = (x, y) =>
  polygons.some((polygon) => {
    let hit = false;
    for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
      const [xi, yi] = polygon[i];
      const [xj, yj] = polygon[j];
      if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit;
    }
    return hit;
  });

/** How far a point is from the edge of its lung, in whole units, up to 7. */
const depth = (x, y) => {
  for (let r = 1; r < 7; r++) {
    for (let a = 0; a < 12; a++) {
      if (!inside(x + r * Math.cos(a * 0.5236), y + r * Math.sin(a * 0.5236))) return r;
    }
  }
  return 7;
};

// The airways grow by space colonisation: branches reach for scattered targets.
let targets = [];
while (targets.length < 2600) {
  const x = rand() * 100 - 50;
  const y = rand() * 96;
  if (inside(x, y) && depth(x, y) > 1) targets.push([x, y]);
}
const nodes = [];
const grow = (x, y, parent) => nodes.push({ x, y, parent, size: 1 }) - 1;
let trunk = -1;
for (let y = -70; y <= 30; y++) trunk = grow(0, y, trunk);
let left = trunk;
let right = trunk;
for (let i = 1; i <= 10; i++) left = grow(-i * 1.25, 30 + i, left);
for (let i = 1; i <= 10; i++) right = grow(i * 1.3, 30 + i * 1.15, right);

for (let round = 0; round < 140 && targets.length > 0; round++) {
  const pull = new Map();
  for (const [tx, ty] of targets) {
    let best = -1;
    let bestDistance = Infinity;
    for (let i = trunk + 1; i < nodes.length; i++) {
      const d = (nodes[i].x - tx) ** 2 + (nodes[i].y - ty) ** 2;
      if (d < bestDistance && tx < 0 === nodes[i].x < 0) [best, bestDistance] = [i, d];
    }
    const length = Math.sqrt(bestDistance) || 1;
    const v = pull.get(best) ?? [0, 0];
    pull.set(best, [v[0] + (tx - nodes[best].x) / length, v[1] + (ty - nodes[best].y) / length]);
  }
  const before = nodes.length;
  for (const [i, [vx, vy]] of pull) {
    const m = Math.hypot(vx, vy);
    if (m < 0.05) continue;
    grow(
      nodes[i].x + (vx / m) * 1.1 + (rand() - 0.5) * 0.35,
      nodes[i].y + (vy / m) * 1.1 + (rand() - 0.5) * 0.35,
      i,
    );
  }
  const fresh = nodes.slice(before);
  targets = targets.filter(([x, y]) => !fresh.some((n) => (n.x - x) ** 2 + (n.y - y) ** 2 < 3.2));
}
for (let i = nodes.length - 1; i > 0; i--) nodes[nodes[i].parent].size += nodes[i].size;

const dots = [];
const dot = (x, y, radius, opacity, colour) => dots.push({ x, y, radius, opacity, colour });

for (let i = 0; i < 260; i++) {
  const angle = rand() * Math.PI * 2;
  const r = 52 + rand() * rand() * 55;
  dot(
    Math.cos(angle) * r,
    50 + Math.sin(angle) * r * 0.95,
    0.5 + rand() * 0.9,
    0.12 + rand() * 0.3,
    0,
  );
}

const tissue = [];
for (let tries = 0; tissue.length < 3300 && tries < 90000; tries++) {
  const x = rand() * 100 - 50;
  const y = rand() * 98;
  if (!inside(x, y)) continue;
  const e = depth(x, y);
  if (rand() > (e <= 2 ? 1 : e <= 5 ? 0.55 : 0.34)) continue;
  if (tissue.some(([a, b]) => (a - x) ** 2 + (b - y) ** 2 < 0.95)) continue;
  tissue.push([x, y]);
  dot(
    x,
    y,
    (0.8 + rand() * 1.3) * (e <= 2 ? 1.25 : 1),
    (e <= 2 ? 1 : e <= 5 ? 0.85 : 0.7) * (0.55 + rand() * 0.45),
    e <= 2 ? 2 : rand() < 0.12 ? 3 : 0,
  );
}

for (const node of nodes) {
  if (node.size < 5) continue;
  const b = Math.min(1, Math.log2(node.size + 1) / 8);
  for (let k = 0; k < 1 + b * 5; k++) {
    dot(
      node.x + (rand() - 0.5) * b * 4.2,
      node.y + (rand() - 0.5) * b * 1.5,
      0.9 + b * 1.3,
      0.5 + b * 0.5,
      b > 0.6 ? 3 : b > 0.4 ? 2 : 1,
    );
  }
}

const out = Buffer.alloc(dots.length * 8);
dots.forEach((d, i) => {
  out.writeInt16LE(Math.round(d.x * 200), i * 8);
  out.writeInt16LE(Math.round(d.y * 200), i * 8 + 2);
  out.writeUInt8(Math.round(d.radius * 40), i * 8 + 4);
  out.writeUInt8(Math.round(d.opacity * 255), i * 8 + 5);
  out.writeUInt8(d.colour, i * 8 + 6);
});
writeFileSync(new URL('../public/brand/lung-dots.bin', import.meta.url), out);
console.log(`${dots.length} dots, ${out.length} bytes`);
