/** GUI share-card helpers for the four-stage benchmark (upstream v0.2.45 share-card GUI). */
import { monitorPng } from './snapshot';
import { tr } from './i18n';
import { shareImageToSocial, type SocialTarget } from './social-share';

export const BENCHMARK_STAGES = [
  { id: 'conv', label: 'Conversation' },
  { id: 'struct', label: 'Structured JSON' },
  { id: 'prose', label: 'Prose' },
  { id: 'prefill', label: 'Prefill' },
] as const;

export interface BenchCardRow {
  tps: number;
  est?: boolean;
  n?: number;
  promptN?: number;
  cachedN?: number;
  freshN?: number;
  freshTps?: number;
  df2AvgAccept?: number;
  decodeMs?: number;
  draftN?: number;
  draftAccepted?: number;
  tpsSource?: string;
  parkIncluded?: boolean;
}
export interface BenchCard {
  at: number;
  model: string;
  quant: string;
  gpu: string;
  memory: string;
  cpu: string;
  ram: string;
  build: string;
  rows: Record<string, BenchCardRow>;
}
export interface BenchCardResponse {
  report: Record<string, any> | null;
  card: BenchCard | null;
  filename: string;
}

export interface CardVisibility { showGpu: boolean; showCpu: boolean; showRam: boolean }

export async function fetchBenchmarkCard(visibility: CardVisibility, signal?: AbortSignal): Promise<BenchCardResponse> {
  const params = new URLSearchParams({
    showGpu: visibility.showGpu ? '1' : '0',
    showCpu: visibility.showCpu ? '1' : '0',
    showRam: visibility.showRam ? '1' : '0',
  });
  const res = await fetch(`/api/benchmark/card?${params}`, { headers: { 'x-strata-client': 'ui' }, signal, cache: 'no-store' });
  if (!res.ok) return { report: null, card: null, filename: 'Strata-Benchmark.png' };
  return await res.json() as BenchCardResponse;
}

export function buildBenchShareText(card: BenchCard): string {
  const rows = BENCHMARK_STAGES.map(s => {
    const row = card.rows[s.id];
    return row ? `${s.label}: ${row.tps}${row.est ? '~' : ''} tok/s${row.parkIncluded ? ' (park included)' : ''}` : null;
  }).filter(Boolean);
  const parts = [
    `My local ${card.model} benchmark with Strata:`,
    ...rows,
    '#Strata #LocalAI',
  ];
  return parts.join('\n');
}

export function buildBenchRedditTitle(card: BenchCard): string {
  const conv = card.rows.conv?.tps ?? card.rows.prefill?.tps;
  return conv ? `My local ${card.model} benchmark with Strata (${conv} tok/s)` : `My local ${card.model} benchmark with Strata`;
}

export function dataUrlToBlob(dataUrl: string): Blob {
  const encoded = dataUrl.slice(dataUrl.indexOf(',') + 1);
  const bytes = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
  return new Blob([bytes], { type: 'image/png' });
}

/** Renders an offscreen card element as a PNG and saves it in Downloads through the host. */
export async function renderBenchCardPng(element: HTMLElement): Promise<{ url: string; blob: Blob }> {
  const url = await monitorPng(element);
  return { url, blob: dataUrlToBlob(url) };
}

export async function saveBenchCardFile(dataUrl: string, filename: string): Promise<boolean> {
  try {
    const link = document.createElement('a');
    link.href = dataUrl;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    return true;
  } catch {
    return false;
  }
}

export async function shareBenchCard({
  target, url, blob, filename, card,
}: { target: SocialTarget; url: string; blob: Blob; filename: string; card: BenchCard }): Promise<string> {
  const result = await shareImageToSocial({
    target, blob,
    text: buildBenchShareText(card),
    title: buildBenchRedditTitle(card),
    saveFallback: () => saveBenchCardFile(url, filename),
  });
  return result.notice || tr('Could not share the card.');
}
