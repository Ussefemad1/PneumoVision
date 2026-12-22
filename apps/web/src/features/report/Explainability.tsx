import type { Image, Modality, Note, Prediction, PredictionResult } from '@pneumovision/shared';
import { useQuery } from '@tanstack/react-query';
import { useState } from 'react';

import { getData } from '../../lib/api.js';
import {
  ConfidenceHeatmapOverlay,
  ConfidenceScaleLegend,
  EhrConfidenceBand,
} from '../../components/charts.jsx';
import { NoteReader } from '../../components/NoteReader.jsx';
import { Card } from '../../components/ui.jsx';

/**
 * Phase 7 on the result page: where the model was confident, per input.
 *
 * Honesty rule: a map is shown as real only when a trained reader with its own
 * confidence head produced it outside fusion mode. Everything else the
 * inference service fills in is simulated (fusion mode says so in its notes,
 * and mock mode simulates everything), and is labelled Simulated, right on
 * the map, so the label travels with it into a screenshot or a print.
 */
export function mapIsReal(result: PredictionResult, modality: Modality): boolean {
  const source = result.sources?.[modality] ?? null;
  return (
    result.fusionModel === null &&
    result.sources?.fusion !== 'mock' &&
    source?.kind === 'trained' &&
    source.confidence !== null
  );
}

export function SimulatedTag() {
  return (
    <span
      title="Illustration only: this version does not compute this map from the model yet"
      className="inline-flex items-center gap-1 rounded-full border border-dashed border-hairline px-2 py-0.5 text-xs font-medium text-ink-muted"
    >
      <span aria-hidden="true">◇</span> Simulated
    </span>
  );
}

export function Explainability({ prediction }: { prediction: Prediction }) {
  const result = prediction.result!;
  const confidence = result.confidence;
  const hasGrid = Boolean(confidence.cxrPatchGrid) && result.missingness.vector.cxr;
  const hasSpans = (confidence.noteSpans?.length ?? 0) > 0;
  const hasBand = (confidence.ehrTimesteps?.length ?? 0) > 0 && result.missingness.vector.ehr;

  const images = useQuery({
    queryKey: ['images', prediction.stayId],
    queryFn: () => getData<Image[]>(`/stays/${prediction.stayId}/images`),
    enabled: hasGrid,
  });
  const notes = useQuery({
    queryKey: ['notes', prediction.stayId],
    queryFn: () => getData<Note[]>(`/stays/${prediction.stayId}/notes`),
    enabled: hasSpans,
  });

  if (!hasGrid && !hasSpans && !hasBand) return null;

  // The radiograph the model received: by hash, else the latest before the cut-off.
  const sha = result.received?.cxr?.sha256;
  const cutoff = new Date(prediction.cutoffTime).getTime();
  const image =
    images.data?.find((i) => sha && i.sha256 === sha) ??
    images.data
      ?.filter((i) => new Date(i.takenAt).getTime() < cutoff)
      .sort((a, b) => new Date(b.takenAt).getTime() - new Date(a.takenAt).getTime())[0];

  const spanNotes = (notes.data ?? [])
    .map((note) => ({
      note,
      spans: (confidence.noteSpans ?? []).filter((s) => s.noteId === note.id),
    }))
    .filter((n) => n.spans.length > 0);

  const anySimulated =
    (hasGrid && !mapIsReal(result, 'cxr')) ||
    (hasSpans && !mapIsReal(result, 'rr')) ||
    (hasBand && !mapIsReal(result, 'ehr'));

  return (
    <Card
      title="Where the model was confident"
      subtitle="Darker means the model was more confident about that part of the input."
      actions={<ConfidenceScaleLegend />}
    >
      <div className="flex flex-col gap-5">
        {anySimulated && (
          <p role="note" className="note-warning px-3 py-2 text-xs text-ink-secondary">
            <span aria-hidden="true">◆ </span>
            Maps marked Simulated are illustrations of how this view will work. They are not
            computed from this patient by the model yet, so do not read them clinically.
          </p>
        )}

        {hasGrid && (
          <section className="flex flex-col gap-2">
            <h3 className="flex items-center gap-2 text-sm font-semibold text-ink">
              Chest X-ray {!mapIsReal(result, 'cxr') && <SimulatedTag />}
            </h3>
            {image ? (
              <XrayWithOverlay image={image} grid={confidence.cxrPatchGrid!} />
            ) : (
              <p className="text-xs text-ink-muted">
                {images.isLoading ? 'Loading the radiograph…' : 'The radiograph is not available.'}
              </p>
            )}
          </section>
        )}

        {hasSpans && (
          <section className="flex flex-col gap-2">
            <h3 className="flex items-center gap-2 text-sm font-semibold text-ink">
              Radiology report {!mapIsReal(result, 'rr') && <SimulatedTag />}
            </h3>
            {spanNotes.length === 0 ? (
              <p className="text-xs text-ink-muted">
                {notes.isLoading ? 'Loading the report…' : 'The report text is not available.'}
              </p>
            ) : (
              spanNotes.map(({ note, spans }) => (
                <div key={note.id} className="rounded-lg bg-surface-2 px-4 py-3">
                  <NoteReader text={note.text} spans={spans} theta={confidence.theta} />
                </div>
              ))
            )}
          </section>
        )}

        {hasBand && (
          <section className="flex flex-col gap-2">
            <h3 className="flex items-center gap-2 text-sm font-semibold text-ink">
              Vitals, hour by hour {!mapIsReal(result, 'ehr') && <SimulatedTag />}
            </h3>
            <EhrConfidenceBand values={confidence.ehrTimesteps!} theta={confidence.theta} />
          </section>
        )}
      </div>
    </Card>
  );
}

function XrayWithOverlay({ image, grid }: { image: Image; grid: number[][] }) {
  const [opacity, setOpacity] = useState(0.5);
  return (
    <div className="flex flex-col gap-3">
      <div className="relative mx-auto aspect-square w-full max-w-md overflow-hidden rounded-lg bg-black">
        <img
          src={image.url}
          alt={`Chest radiograph, ${image.view} view`}
          className="h-full w-full object-contain"
        />
        {opacity > 0 && <ConfidenceHeatmapOverlay grid={grid} opacity={opacity} />}
      </div>
      <label className="mx-auto flex w-full max-w-md items-center gap-3 text-xs text-ink-secondary print:hidden">
        Heatmap opacity
        <input
          type="range"
          min={0}
          max={1}
          step={0.05}
          value={opacity}
          onChange={(e) => setOpacity(Number(e.target.value))}
          className="flex-1"
        />
        <span className="tnum w-10 text-right">{Math.round(opacity * 100)}%</span>
      </label>
    </div>
  );
}
