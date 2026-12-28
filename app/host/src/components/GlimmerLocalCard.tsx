import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import { glimmerMemory } from '../lib/glimmer-readings';
import { Btn, Icon, Select } from './ui';
import { go, newSession, selectRemoteModel, useStore } from '../lib/store';
import '../styles/local-picker.css';

export interface LocalChoice {
  name: string;
  path: string;
  engine: 'glimmer' | 'llama' | 'native';
  sizeBytes: number;
  quant: string;
  shards: number;
  architecture?: string;
}

export function LoadFailure({ detail, logPath }: { detail: string; logPath?: string }) {
  return <details className="local-failure">
    <summary>読み込めませんでした。ログを表示</summary>
    <pre>{detail}</pre>
    {logPath && <small>{logPath}</small>}
  </details>;
}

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
  starting?: boolean;
  logPath?: string;
  activeConfig?: { modelPath: string; backend: string };
  chatSelection?: { connectionId: string; modelId: string };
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

export function GlimmerLocalCard({ selected, onBusy }: {
  selected?: LocalChoice;
  onBusy?: (busy: boolean) => void;
}) {
  const llama = selected?.engine === 'llama';
  const streaming = useStore(s => s.streaming);
  const providers = useStore(s => s.providers);
  const [st, setSt] = useState<GlimmerStatusPayload | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState('');
  const [contexts, setContexts] = useState<{ single?: number; dual?: number }>({});
  const [modelPath, setModelPath] = useState('');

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

    } catch (e) {
      if (mountedRef.current && !signal?.aborted) setErr(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    const ac = new AbortController();
    void refresh(ac.signal);
    return () => ac.abort();
  }, [refresh]);

  useEffect(() => {
    if (busy || (!st?.running && !st?.starting)) return;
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
  }, [busy, st?.running, st?.starting, refresh]);

  const dualGpuActive = Boolean(st?.secondaryGpu?.available) && gpu2 !== 'off';
  const topology = dualGpuActive ? 'dual' : 'single';
  const [llamaCtx, setLlamaCtx] = useState('4096');
  const ctx = llama ? Number(llamaCtx) : contexts[topology] ?? (st?.binKind === 'kfd' && !dualGpuActive ? 32768 : 262144);
  const recommendedPath = st
    ? resolveRecommendedModelPath(
        st.assets?.baseModels,
        dualGpuActive,
        st.recommendedModel?.path || st.assets?.baseModel || '',
      )
    : '';
  const effectiveModelPath = selected?.path || modelPath || recommendedPath;

  if (!st) return err ? <LoadFailure detail={err}/> : <p role="status" className="small muted">起動状態を確認中…</p>;
  const currentPath = st.activeConfig?.modelPath;
  const same = st.running && (currentPath === effectiveModelPath && (st.activeConfig?.backend === 'llama') === llama || !selected);
  const selection = st.chatSelection;
  const canChat = selection && providers?.connections.some(c =>
    c.id === selection.connectionId && c.models.some(m => m.id === selection.modelId));
  const locked = busy || st.starting;

  const toggleLora = (path: string) => {
    setSelectedLoras(prev => {
      const next = { ...prev };
      if (path in next) delete next[path];
      else next[path] = 1.0;
      return next;
    });
  };

  async function handleStart() {
    pollControllerRef.current?.abort();
    onBusy?.(true);
    setBusy(true);
    setErr('');
    try {
      const loras = Object.entries(selectedLoras).map(([path, scale]) => ({ path, scale }));
      const data = await api.post<GlimmerStatusPayload>('/api/glimmer/start', llama ? {
        backend: 'llama', modelPath: effectiveModelPath, ctx,
      } : {
        ctx,
        modelPath: effectiveModelPath || st?.assets.baseModel || undefined,
        dflashModelPath: dflash2 ? (dflashModelPath || st?.assets.dflashModel || undefined) : undefined,
        gpu2,
        dflash2: dflash2 && Boolean(dflashModelPath),
        reasoningGuard,
        loras,
      });
      setSt(data);
      if (data.lastError) setErr(data.lastError);
    } catch (e) {
      await refresh();
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      onBusy?.(false);
      setBusy(false);
    }
  }

  async function handleStop() {
    pollControllerRef.current?.abort();
    onBusy?.(true);
    setBusy(true);
    setErr('');
    try {
      const data = await api.post<GlimmerStatusPayload>('/api/glimmer/stop', {});
      setSt(data);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      onBusy?.(false);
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

  return <section className="st-card local-panel" aria-label="読み込み設定">
    {st.running && st.live && <div className="local-live">
      <div className="local-line"><strong>読み込み済み</strong>
        <Btn size="sm" disabled={locked || !!streaming} onClick={() => void handleStop()}>停止</Btn>
      </div>
      <strong title={currentPath}>{currentPath?.split('/').pop() || st.live.model}</strong>
      {st.live.backend === 'llama-server' ? (
        <p className="xs muted">{`llama-server · ${st.live.max_ctx.toLocaleString()} トークン`}</p>
      ) : (
        <>
          {st.statusPending && <p className="xs muted">{tr('Refreshing · showing the previous reading')}</p>}
          <GlimmerReadings live={st.live}/>
        </>
      )}
      {selection && <Btn variant="primary" icon="plus" disabled={!canChat || !!streaming || locked} onClick={() => {
        const session = newSession();
        selectRemoteModel(selection);
        go('chat', session.id);
      }}>新しいチャット</Btn>}
      {!same && <p className="small muted">切り替えると現在のモデルが停止し、同じ接続を使うチャットにも反映されます。</p>}
    </div>}
    {!same && <>
      <fieldset disabled={locked} className="local-fields">
        {!selected && <label className="input-field"><span>Glimmer</span>
          <Select ariaLabel="Glimmer" value={effectiveModelPath} onChange={setModelPath}
            options={(st.assets.baseModels ?? []).map(m => ({ value: m.path, label: m.name }))}/>
        </label>}
        {llama ? <label className="input-field"><span>コンテキスト長（トークン）</span>
          <input className="st-input" type="number" min="1" value={llamaCtx} onChange={e => setLlamaCtx(e.target.value)}/>
          <small className="muted">この PC の llama-server を使用します。GPU への配置は自動です。</small>
        </label> : <>
          {st.binKind === 'kfd' && <label className="input-field"><span>GPU 構成</span>
            <Select ariaLabel="GPU 構成" value={gpu2} onChange={v => setGpu2(v as Gpu2Mode)}
              options={[{ value: 'auto', label: dualGpuActive ? '自動 · RX 7800 XT ＋ ' + st.secondaryGpu?.name : '自動' },
                { value: 'off', label: 'RX 7800 XT 単体' }, { value: 'cuda', label: '2 枚使用 · CUDA' }]}/>
          </label>}
          <label className="input-field"><span>コンテキスト長</span>
            <Select ariaLabel="コンテキスト長" value={String(ctx)} onChange={v => setContexts({ ...contexts, [topology]: Number(v) })}
              options={CTX_OPTIONS.map(o => ({ value: String(o.value), label: o.label + (o.value === 262144 ? ' · 長文' : o.value === 32768 ? ' · 高速' : '') }))}/>
          </label>
          {st.assets.dflashModel && <label className="small"><input type="checkbox" checked={dflash2}
            onChange={e => setDflash2(e.target.checked)}/> DFlash-2 で生成を高速化</label>}
          <details>
            <summary>詳細設定</summary>
            {dflash2 && !!st.assets.dflashModels?.length && <label className="input-field"><span>ドラフトモデル</span>
              <Select ariaLabel="ドラフトモデル" value={dflashModelPath} onChange={setDflashModelPath}
                options={st.assets.dflashModels.map(m => ({ value: m.path, label: m.name }))}/>
            </label>}
            <label className="small"><input type="checkbox" checked={reasoningGuard}
              onChange={e => setReasoningGuard(e.target.checked)}/> 長考による回答の途切れを抑える</label>
          {st.binKind !== 'kfd' && st.assets.loras.length > 0 ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
              <span className="xs muted">LoRA アダプター</span>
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
          </details>
        </>}
      </fieldset>
      <Btn variant="primary" disabled={locked || !effectiveModelPath || (st.running && !!streaming) || !Number.isSafeInteger(ctx) || ctx < 1}
        onClick={() => void handleStart()}>{locked ? '読み込み中…' : st.running ? '切り替えて読み込む' : '読み込む'}</Btn>
    </>}
    {st.live && st.live.loras?.length > 0 ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
          <span className="xs muted">LoRA の強度</span>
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

    {err && <LoadFailure detail={err} logPath={st.logPath}/>}
  </section>;
}
