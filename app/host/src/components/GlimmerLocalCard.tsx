import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import { glimmerMemory } from '../lib/glimmer-readings';
import { Btn, ErrorNotice, Icon, Select } from './ui';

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

function GlimmerReadings({ live }: { live: GlimmerLiveStatus }) {
  const speed = live.tok_s;
  const acceptance = live.dflash2_accept_rate ?? live.accept_rate;
  const gpu = live.gpu2;
  return <>
    <dl className="glimmer-readings">
      <div>
        <dt><Icon name="gauge" size={18}/>{tr('Speed')}</dt>
        <dd>{typeof speed === 'number' && Number.isFinite(speed) && speed > 0 ? speed.toFixed(1) : '—'} <small>tok/s</small></dd>
      </div>
      {glimmerMemory(live).map((device, index) => (
        <div key={index}>
          <dt><Icon name="gpu" size={18}/>{device.name}</dt>
          <dd>{device.used == null ? '—' : Math.round(device.used)} <small>/ {device.total == null ? '—' : Math.round(device.total)} MiB</small></dd>
          {device.used != null && device.total != null &&
            <meter aria-label={device.name + ' VRAM'} value={device.used} max={device.total}/>}
        </div>
      ))}
    </dl>
    <div className="glimmer-meta">
      {live.backend && <span>{live.backend}</span>}
      <span>Ctx {Math.round(live.max_ctx / 1024)}K</span>
      <span>DFlash-2 {live.dflash2 ? live.dflash2_mode || 'ON' : 'OFF'}</span>
      {!!live.prefill_rows && <span>Prefill ≤ {live.prefill_rows}</span>}
      {live.llama4_split && <span>llama4 BPE</span>}
      {gpu?.enabled && Number.isFinite(gpu.ffn_split_blocks) && <span>FFN {gpu.ffn_split_blocks}/78</span>}
      {typeof acceptance === 'number' && Number.isFinite(acceptance) && acceptance > 0 &&
        <span>Accept {acceptance > 1 ? acceptance.toFixed(2) + ' tok/r' : (acceptance * 100).toFixed(0) + '%'}</span>}
      {typeof live.prefix_hit_rate === 'number' && Number.isFinite(live.prefix_hit_rate) &&
        <span>Prefix hit {(live.prefix_hit_rate * 100).toFixed(0)}%</span>}
    </div>
  </>;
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
    <section className="st-card glimmer-card" aria-label="Muse Glimmer 1.5-30B Local GPU">
      <div className="glimmer-head">
        <div>
          <h2 className="h4">Muse Glimmer 1.5-30B</h2>
          <p className="small muted">
            {st.running && st.live
              ? [st.live.model || st.baseUrl, st.statusPending && tr('Refreshing · showing the previous reading')].filter(Boolean).join(' · ')
              : [st.binKind === 'kfd' ? 'KFD' : 'HIP',
                 dualGpuActive ? 'RX 7800 XT + ' + st.secondaryGpu?.name : 'RX 7800 XT',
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
              {busy ? 'Starting…' : tr('Start Glimmer ({0}K)', [Math.round(ctx / 1024)])}
            </Btn>
          )}
        </div>
      </div>

      {st.running && st.live ? <GlimmerReadings live={st.live}/> : null}
      {!st.running ? (
        <div className="glimmer-controls">
          <div className="glimmer-fields">
            {st.assets.baseModels?.length ? (
              <div>
                <span>{tr('Quantization')}</span>
                {manualModelOverride && <button type="button" className="text-btn" onClick={() => {
                  setManualModelOverride(false);
                  setModelPath('');
                }}>Auto</button>}
                <Select ariaLabel="Quantization" value={effectiveModelPath} translateLabels={false}
                  options={st.assets.baseModels.map(m => ({
                    value: m.path,
                    label: m.quant + ' (' + (m.sizeGib > 0 ? m.sizeGib.toFixed(2) + ' GiB' : m.name) + ')' +
                      (m.path === recommendedPath ? ' · ' + tr('Recommended') : ''),
                  }))}
                  onChange={next => { setModelPath(next); setManualModelOverride(next !== recommendedPath); }}/>
              </div>
            ) : null}
            {st.secondaryGpu?.available && <div>
              <span>{tr('Second GPU')}</span>
              <Select<Gpu2Mode> ariaLabel="Second GPU" value={gpu2} onChange={setGpu2} translateLabels={false}
                options={[
                  { value: 'auto', label: tr('Auto · {0}', [st.secondaryGpu.name]) },
                  { value: 'cuda', label: 'CUDA · 2-GPU FFN Split' },
                  { value: 'off', label: 'Off · RX 7800 XT' },
                ]}/>
            </div>}
            <div>
              <span>{tr('Context')}</span>
              <Select ariaLabel="Context" value={String(ctx)}
                onChange={value => setContexts({ ...contexts, [topology]: Number(value) })}
                options={CTX_OPTIONS.map(o => ({
                  value: String(o.value),
                  label: o.label + (o.value === 262144 ? ' · ' + tr('Long context') : o.value === 32768 ? ' · ' + tr('Fast') : ''),
                }))}/>
            </div>
            {dflash2 && st.assets.dflashModels && st.assets.dflashModels.length > 1 &&
              <div>
                <span>{tr('Draft model')}</span>
                <Select ariaLabel="Draft model" translateLabels={false} value={dflashModelPath || st.assets.dflashModel}
                  onChange={setDflashModelPath} options={st.assets.dflashModels.map(d => ({
                    value: d.path, label: d.name + ' (' + d.sizeGib.toFixed(2) + ' GiB)',
                  }))}/>
              </div>}
          </div>
          <div className="glimmer-options">
            <label className="small" style={{ display: 'flex', alignItems: 'center', gap: '6px', cursor: 'pointer' }}>
              <input type="checkbox" checked={dflash2} onChange={e => setDflash2(e.target.checked)} />
              <span>DFlash-2</span>
            </label>
            {st.binKind === 'kfd' && !dualGpuActive && ctx > 32768 ? (
              <span className="small">{tr('If memory runs out with one GPU, try 32K.')}</span>
            ) : null}
            <label className="small" style={{ display: 'flex', alignItems: 'center', gap: '6px', cursor: 'pointer' }}>
              <input type="checkbox" checked={reasoningGuard} onChange={e => setReasoningGuard(e.target.checked)} />
              <span title="reserve=384 · StopToAnswer + Repeat-8-gram">MuseReasoningGuard</span>
            </label>
          </div>
          {st.binKind === 'kfd' ? <span className="xs muted">{tr('LoRA is unavailable with KFD.')}</span> : st.assets.loras.length > 0 ? (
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
