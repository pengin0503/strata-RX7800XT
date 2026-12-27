import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from '../lib/client';
import { Btn, ErrorNotice } from './ui';

interface GlimmerLoraAsset {
  name: string;
  path: string;
}

interface GlimmerBaseModelAsset {
  name: string;
  path: string;
  quant: string;
  sizeGib: number;
}

interface SecondaryGpuInfo {
  available: boolean;
  name: string;
  totalMib: number;
  freeMib: number;
}

interface GlimmerLiveLora {
  index: number;
  path: string;
  scale: number;
}

interface GlimmerLiveGpu2 {
  enabled: boolean;
  name?: string;
  vram_used_mib?: number;
  vram_total_mib?: number;
  ffn_split_blocks?: number;
  i_amd?: number;
  i_nv?: number;
  verify_d2h?: string;
}

interface GlimmerLiveStatus {
  status: string;
  backend?: string;
  prefill_rows?: number;
  llama4_split?: boolean;
  model: string;
  dflash2: boolean;
  dflash2_mode?: string;
  repacked16: boolean;
  kv_global_q8: boolean;
  max_ctx: number;
  glob_kv_cap: number;
  vram_free_mib: number;
  vram_total_mib: number;
  gpu2?: GlimmerLiveGpu2;
  prefix_hit_rate?: number;
  prefix_reused_tokens?: number;
  tok_s?: number;
  dflash2_accept_rate?: number;
  accept_rate?: number;
  loras: GlimmerLiveLora[];
}

interface RecommendedModelInfo {
  path: string;
  quant: string;
  reason: string;
  dualGpuActive: boolean;
}

interface GlimmerStatusPayload {
  running: boolean;
  statusPending?: boolean;
  managedPid: number | null;
  binPath: string;
  binExists: boolean;
  binKind?: 'hip' | 'kfd';
  kfdBinExists?: boolean;
  port: number;
  baseUrl: string;
  assets: {
    modelDir: string;
    baseModel: string;
    baseModels?: GlimmerBaseModelAsset[];
    dflashModel: string;
    dflashModels?: GlimmerBaseModelAsset[];
    loras: GlimmerLoraAsset[];
  };
  recommendedModel?: RecommendedModelInfo | null;
  secondaryGpu?: SecondaryGpuInfo | null;
  live: GlimmerLiveStatus | null;
  lastError: string;
}

type Gpu2Mode = 'auto' | 'cuda' | 'off';

const CTX_OPTIONS = [
  { label: '256K', value: 262144 },
  { label: '128K', value: 131072 },
  { label: '64K', value: 65536 },
  { label: '32K', value: 32768 },
  { label: '8K', value: 8192 },
  { label: '4K', value: 4096 },
];

function resolveRecommendedModelPath(
  baseModels: GlimmerBaseModelAsset[] | undefined,
  dualGpuActive: boolean,
  fallbackBaseModel: string,
): string {
  const models = baseModels ?? [];
  if (dualGpuActive) {
    const q4km = models.find(m => /Q4_K_M/i.test(m.quant) || /Q4_K_M/i.test(m.name));
    if (q4km) return q4km.path;
  } else {
    const iq3s =
      models.find(m => /KLDQ-v4/i.test(m.path) && /IQ3_S/i.test(m.quant || m.name)) ||
      models.find(m => /IQ3_S/i.test(m.quant) || /IQ3_S/i.test(m.name));
    if (iq3s) return iq3s.path;
  }
  return fallbackBaseModel || models[0]?.path || '';
}

export function GlimmerLocalCard() {
  const [st, setSt] = useState<GlimmerStatusPayload | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState('');
  const [contexts, setContexts] = useState<{ single?: number; dual?: number }>({});
  const [modelPath, setModelPath] = useState('');
  const [manualModelOverride, setManualModelOverride] = useState(false);
  const [dflashModelPath, setDflashModelPath] = useState('');
  const [gpu2, setGpu2] = useState<Gpu2Mode>('auto');
  const [dflash2, setDflash2] = useState(true);
  const [reasoningGuard, setReasoningGuard] = useState(true);
  const [selectedLoras, setSelectedLoras] = useState<Record<string, number>>({});

  const mountedRef = useRef(true);
  const pollControllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      pollControllerRef.current?.abort();
      pollControllerRef.current = null;
    };
  }, []);

  const refresh = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await api.get<GlimmerStatusPayload>('/api/glimmer/status', signal);
      if (!mountedRef.current || signal?.aborted) return;
      setSt(data);
      if (data.assets?.dflashModel) {
        setDflashModelPath(prev => prev || data.assets.dflashModel);
      }
      if (data.lastError) setErr(data.lastError);
    } catch {
      // ignore when endpoint is unavailable in isolated unit tests
    }
  }, []);

  useEffect(() => {
    const ac = new AbortController();
    void refresh(ac.signal);
    return () => ac.abort();
  }, [refresh]);

  useEffect(() => {
    if (!st?.running) return;
    const id = window.setInterval(() => {
      pollControllerRef.current?.abort();
      const ac = new AbortController();
      pollControllerRef.current = ac;
      void refresh(ac.signal);
    }, 3000);
    return () => {
      window.clearInterval(id);
      pollControllerRef.current?.abort();
      pollControllerRef.current = null;
    };
  }, [st?.running, refresh]);

  const dualGpuActive = Boolean(st?.secondaryGpu?.available) && gpu2 !== 'off';
  const topology = dualGpuActive ? 'dual' : 'single';
  const ctx = contexts[topology] ?? (st?.binKind === 'kfd' && !dualGpuActive ? 32768 : 262144);
  const recommendedPath = st
    ? resolveRecommendedModelPath(
        st.assets?.baseModels,
        dualGpuActive,
        st.recommendedModel?.path || st.assets?.baseModel || '',
      )
    : '';
  const effectiveModelPath = manualModelOverride && modelPath ? modelPath : recommendedPath;

  if (!st || (!st.binExists && !st.assets.baseModel && !st.running)) {
    return null;
  }

  const toggleLora = (path: string) => {
    setSelectedLoras(prev => {
      const next = { ...prev };
      if (path in next) delete next[path];
      else next[path] = 1.0;
      return next;
    });
  };

  async function handleStart() {
    setBusy(true);
    setErr('');
    try {
      const loras = Object.entries(selectedLoras).map(([path, scale]) => ({ path, scale }));
      const data = await api.post<GlimmerStatusPayload>('/api/glimmer/start', {
        ctx,
        modelPath: effectiveModelPath || st?.assets.baseModel || undefined,
        dflashModelPath: dflash2 ? (dflashModelPath || st?.assets.dflashModel || undefined) : undefined,
        gpu2,
        dflash2,
        reasoningGuard,
        loras,
      });
      setSt(data);
      if (data.lastError) setErr(data.lastError);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function handleStop() {
    setBusy(true);
    setErr('');
    try {
      const data = await api.post<GlimmerStatusPayload>('/api/glimmer/stop', {});
      setSt(data);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function handleLiveLoraScale(index: number, scale: number) {
    try {
      await api.post('/api/glimmer/lora', { index, scale });
      await refresh();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <section
      className="card"
      aria-label="Muse Glimmer 1.5-30B Local GPU"
      style={{
        padding: '16px 20px',
        border: '1px solid var(--st-border, rgba(255,255,255,0.12))',
        borderRadius: '12px',
        background: 'var(--st-surface, rgba(255,255,255,0.03))',
        display: 'flex',
        flexDirection: 'column',
        gap: '12px',
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '12px', flexWrap: 'wrap' }}>
        <div>
          <strong style={{ fontSize: '15px' }}>
            {(st.running ? st.live?.gpu2?.enabled : dualGpuActive)
              ? 'Muse Glimmer 1.5-30B (28 GB Dual-GPU: RX 7800 XT + RTX 3060)'
              : 'Muse Glimmer 1.5-30B (Local RX 7800 XT)'}
          </strong>
          <p className="xs muted" style={{ margin: '2px 0 0' }}>
            {st.running && st.live ? (() => {
              const hasVram = Number.isFinite(st.live.vram_total_mib) && Number.isFinite(st.live.vram_free_mib);
              const usedMib = hasVram ? Math.max(0, st.live.vram_total_mib - st.live.vram_free_mib) : null;
              const parts = [
                st.live.model || st.baseUrl,
                ...(st.statusPending ? ['状態を更新中（前回の値）'] : []),
                ...(st.live.prefill_rows ? [`Prefill ≤ ${st.live.prefill_rows}`] : []),
                ...(st.live.llama4_split ? ['llama4 BPE'] : []),
                ...(st.live.backend ? [st.live.backend] : []),
                `DFlash-2 ${st.live.dflash2 ? (st.live.dflash2_mode || 'ON') : 'OFF'}`,
                `Ctx ${Math.round(st.live.max_ctx / 1024)}K`,
                ...(hasVram && usedMib !== null
                  ? [`AMD ${Math.round(usedMib)}/${Math.round(st.live.vram_total_mib)} MiB`]
                  : []),
              ];
              if (st.live.gpu2?.enabled) {
                const nvUsed = Number.isFinite(st.live.gpu2.vram_used_mib) ? Math.round(st.live.gpu2.vram_used_mib!) : 0;
                const nvTot = Number.isFinite(st.live.gpu2.vram_total_mib) ? Math.round(st.live.gpu2.vram_total_mib!) : 0;
                const blks = st.live.gpu2.ffn_split_blocks ?? 0;
                parts.push(`${st.live.gpu2.name || "GPU2"} ${nvUsed}/${nvTot} MiB (${blks}/78 blks)`);
              }
              if (typeof st.live.tok_s === 'number' && Number.isFinite(st.live.tok_s) && st.live.tok_s > 0) {
                parts.push(`${st.live.tok_s.toFixed(1)} tok/s`);
              }
              const acc = st.live.dflash2_accept_rate ?? st.live.accept_rate;
              if (typeof acc === 'number' && Number.isFinite(acc) && acc > 0) {
                parts.push(acc > 1.0 ? `Accept ${acc.toFixed(2)} tok/r` : `Accept ${(acc * 100).toFixed(0)}%`);
              }
              if (typeof st.live.prefix_hit_rate === 'number' && Number.isFinite(st.live.prefix_hit_rate)) {
                parts.push(`Prefix hit ${(st.live.prefix_hit_rate * 100).toFixed(0)}%`);
              }
              return parts.join(' · ');
            })()
              : [st.binKind === 'kfd' ? 'KFD' : 'HIP',
                 dualGpuActive ? st.secondaryGpu?.name : 'RX 7800 XT',
                 dflash2 ? 'DFlash-2' : 'DFlash-2 OFF',
                 st.binKind === 'kfd' && (ctx <= 32768 ? 'Prefill ≤ 512' : 'Prefill ≤ 128'),
                ].filter(Boolean).join(' · ')}
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px' }}>
          {st.running ? (
            <Btn size="sm" variant="danger" disabled={busy} onClick={() => void handleStop()}>
              {busy ? 'Stopping…' : 'Stop Glimmer'}
            </Btn>
          ) : (
            <Btn size="sm" variant="primary" disabled={busy || !st.binExists || !effectiveModelPath} onClick={() => void handleStart()}>
              {busy ? 'Starting…' : `Start Glimmer (${Math.round(ctx / 1024)}K)`}
            </Btn>
          )}
        </div>
      </div>

      {!st.running ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '16px', flexWrap: 'wrap' }}>
            {st.assets.baseModels && st.assets.baseModels.length > 0 ? (
              <label className="small" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <span>Quant:</span>
                <select
                  value={effectiveModelPath}
                  onChange={e => {
                    const next = e.target.value;
                    setModelPath(next);
                    setManualModelOverride(next !== recommendedPath);
                  }}
                  style={{
                    background: 'var(--st-bg, #111)',
                    color: 'inherit',
                    border: '1px solid var(--st-border, rgba(255,255,255,0.16))',
                    borderRadius: '6px',
                    padding: '4px 8px',
                  }}
                >
                  {st.assets.baseModels.map(m => (
                    <option key={m.path} value={m.path}>
                      {m.quant} ({m.sizeGib > 0 ? `${m.sizeGib.toFixed(2)} GiB` : m.name})
                      {m.path === recommendedPath ? (dualGpuActive ? ' · Auto 2-GPU 推奨' : ' · Auto 1-GPU 推奨') : ''}
                    </option>
                  ))}
                </select>
                {manualModelOverride ? (
                  <button
                    type="button"
                    className="xs muted"
                    onClick={() => {
                      setManualModelOverride(false);
                      setModelPath('');
                    }}
                    style={{
                      background: 'transparent',
                      border: '1px solid var(--st-border, rgba(255,255,255,0.16))',
                      borderRadius: '4px',
                      padding: '2px 6px',
                      cursor: 'pointer',
                      color: 'inherit',
                    }}
                  >
                    Auto
                  </button>
                ) : null}
              </label>
            ) : null}
            {st.secondaryGpu?.available ? (
              <label className="small" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <span>2nd GPU:</span>
                <select
                  value={gpu2}
                  onChange={e => setGpu2(e.target.value as Gpu2Mode)}
                  style={{
                    background: 'var(--st-bg, #111)',
                    color: 'inherit',
                    border: '1px solid var(--st-border, rgba(255,255,255,0.16))',
                    borderRadius: '6px',
                    padding: '4px 8px',
                  }}
                >
                  <option value="auto">Auto · 28 GB Dual-GPU ({st.secondaryGpu.name})</option>
                  <option value="cuda">Force CUDA 2-GPU FFN Split</option>
                  <option value="off">Off · Single RX 7800 XT (16 GB)</option>
                </select>
              </label>
            ) : null}
            <label className="small" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              <span>Context:</span>
              <select
                value={ctx}
                onChange={e => setContexts({ ...contexts, [topology]: Number(e.target.value) })}
                style={{
                  background: 'var(--st-bg, #111)',
                  color: 'inherit',
                  border: '1px solid var(--st-border, rgba(255,255,255,0.16))',
                  borderRadius: '6px',
                  padding: '4px 8px',
                }}
              >
                {CTX_OPTIONS.map(o => (
                  <option key={o.value} value={o.value}>
                    {o.label}{o.value === 262144 ? ' · 長文' : o.value === 32768 ? ' · 高速' : ''}
                  </option>
                ))}
              </select>
            </label>
            <label className="small" style={{ display: 'flex', alignItems: 'center', gap: '6px', cursor: 'pointer' }}>
              <input type="checkbox" checked={dflash2} onChange={e => setDflash2(e.target.checked)} />
              <span>DFlash-2</span>
            </label>
            {st.binKind === 'kfd' && !dualGpuActive && ctx > 32768 ? (
              <span className="small">RX 単体では VRAM が不足することがあります。起動できない場合は 32K を選んでください。</span>
            ) : null}
            {dflash2 && st.assets.dflashModels && st.assets.dflashModels.length > 1 ? (
              <label className="small" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <span>Drafter:</span>
                <select
                  value={dflashModelPath || st.assets.dflashModel}
                  onChange={e => setDflashModelPath(e.target.value)}
                  style={{
                    background: 'var(--st-bg, #111)',
                    color: 'inherit',
                    border: '1px solid var(--st-border, rgba(255,255,255,0.16))',
                    borderRadius: '6px',
                    padding: '4px 8px',
                  }}
                >
                  {st.assets.dflashModels.map(d => (
                    <option key={d.path} value={d.path}>
                      {d.name} ({d.sizeGib.toFixed(2)} GiB)
                    </option>
                  ))}
                </select>
              </label>
            ) : null}
            <label className="small" style={{ display: 'flex', alignItems: 'center', gap: '6px', cursor: 'pointer' }}>
              <input type="checkbox" checked={reasoningGuard} onChange={e => setReasoningGuard(e.target.checked)} />
              <span>MuseReasoningGuard (reserve=384 · StopToAnswer + Repeat-8-gram)</span>
            </label>
          </div>
          {st.binKind === 'kfd' ? <span className="xs muted">KFD では LoRA は使用できません。</span> : st.assets.loras.length > 0 ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
              <span className="xs muted">LoRA Adapters (check 1 or more to stack):</span>
              {st.assets.loras.map(l => {
                const checked = l.path in selectedLoras;
                return (
                  <label key={l.path} className="small" style={{ display: 'flex', alignItems: 'center', gap: '8px', cursor: 'pointer' }}>
                    <input type="checkbox" checked={checked} onChange={() => toggleLora(l.path)} />
                    <span>{l.name}</span>
                  </label>
                );
              })}
            </div>
          ) : null}
        </div>
      ) : st.live && st.live.loras?.length > 0 ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
          <span className="xs muted">Active LoRAs (live scale adjustment, no reload):</span>
          {st.live.loras.map(l => (
            <div key={l.index} style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
              <span className="small" style={{ minWidth: '220px' }}>{l.path.split('/').pop()}</span>
              <input
                type="range"
                min={0}
                max={2}
                step={0.1}
                value={l.scale}
                onChange={e => void handleLiveLoraScale(l.index, Number(e.target.value))}
              />
              <span className="xs muted">{l.scale.toFixed(1)}×</span>
            </div>
          ))}
        </div>
      ) : null}

      {err ? <ErrorNotice message={err} onDismiss={() => setErr('')} /> : null}
    </section>
  );
}
