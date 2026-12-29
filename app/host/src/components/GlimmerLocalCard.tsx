import { contextSizes, lastModelKey, launchKey, launchSettings, type Gpu2Mode } from '../lib/local-launch';
import { safeLocalStorageGet, safeLocalStorageSet } from '../lib/store-types';
import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import { glimmerMemory } from '../lib/glimmer-readings';
import { Btn, Icon, Select } from './ui';
import { applyProviders, getState, go, newSession, selectRemoteModel, useStore } from '../lib/store';
import '../styles/local-picker.css';

export interface LocalChoice {
  name: string;
  path: string;
  engine: 'glimmer' | 'swift' | 'llama' | 'native';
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
  kv_global_fp16?: boolean;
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
  activeConfig?: { modelPath: string; backend: string; preset?: string };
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

const CTX_OPTIONS = contextSizes.map(value => ({ value, label: (value / 1024) + 'K' }));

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
      {live.backend === 'kfd-native' && <span>{live.kv_global_fp16 ? 'KV FP16' : live.kv_global_q8 ? 'KV 圧縮' : ''}</span>}
      {!!live.prefix_reused_tokens && <span>再利用 {live.prefix_reused_tokens.toLocaleString()} トークン</span>}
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

function openChat(selection: NonNullable<GlimmerStatusPayload['chatSelection']>) {
  if (getState().streaming) return;
  const session = newSession();
  selectRemoteModel(selection);
  go('chat', session.id);
}

export function GlimmerLocalCard({ selected, onBusy }: {
  selected?: LocalChoice;
  onBusy?: (busy: boolean) => void;
}) {
  const swift = selected?.engine === 'swift';
  const [saved] = useState(() => launchSettings(selected && safeLocalStorageGet(launchKey(selected.path, selected.engine)) || null));
  const [preset, setPreset] = useState<string>(saved.preset);
  const [compressedKv, setCompressedKv] = useState(saved.compressedKv);
  const [editing, setEditing] = useState(false);
  const llama = selected?.engine === 'llama';
  const streaming = useStore(s => s.streaming);
  const providers = useStore(s => s.providers);
  const [st, setSt] = useState<GlimmerStatusPayload | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState('');
  const [contexts, setContexts] = useState(saved.contexts);
  const [modelPath, setModelPath] = useState('');

  const [dflashModelPath, setDflashModelPath] = useState('');
  const [gpu2, setGpu2] = useState<Gpu2Mode>(saved.gpu2);
  const [dflash2, setDflash2] = useState(saved.dflash2);
  const [reasoningGuard, setReasoningGuard] = useState(saved.reasoningGuard);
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
        const restored = data.assets.dflashModels?.find(m => m.path === saved.draft);
        setDflashModelPath(prev => prev || restored?.path || data.assets.dflashModel);
      }

    } catch (e) {
      if (mountedRef.current && !signal?.aborted) setErr(e instanceof Error ? e.message : String(e));
    }
  }, [saved]);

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

  const kfd = st?.binKind === 'kfd';
  const dualGpuActive = kfd && Boolean(st?.secondaryGpu?.available) && gpu2 !== 'off';
  const topology = dualGpuActive ? 'dual' : 'single';
  const [llamaCtx, setLlamaCtx] = useState(saved.llamaCtx);
  const ctx = swift ? 32768 : llama ? Number(llamaCtx) : contexts[topology] ?? (st?.binKind === 'kfd' && !dualGpuActive ? 32768 : 262144);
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
  const backend = st.activeConfig?.backend;
  const currentEngine = backend === 'swift' || backend === 'llama' ? backend : 'glimmer';
  const same = st.running && (!selected || (currentPath === effectiveModelPath && currentEngine === selected.engine));
  const selection = st.chatSelection;
  const canChat = selection && providers?.connections.some(c =>
    c.id === selection.connectionId && c.models.some(m => m.id === selection.modelId));
  const locked = busy || st.starting;
  const canLoad = !locked && !!effectiveModelPath && !streaming && Number.isSafeInteger(ctx) && ctx > 0;
  const useCompression = kfd && compressedKv && ctx >= 65536;

  const toggleLora = (path: string) => {
    setSelectedLoras(prev => {
      const next = { ...prev };
      if (path in next) delete next[path];
      else next[path] = 1.0;
      return next;
    });
  };

  async function handleStart(chat = false) {
    pollControllerRef.current?.abort();
    onBusy?.(true);
    setBusy(true);
    setErr('');
    try {
      const loras = Object.entries(selectedLoras).map(([path, scale]) => ({ path, scale }));
      const data = await api.post<GlimmerStatusPayload>('/api/glimmer/start', swift ? {
        backend: 'swift', modelPath: effectiveModelPath, preset,
      } : llama ? {
        backend: 'llama', modelPath: effectiveModelPath, ctx,
      } : {
        backend: kfd ? 'kfd' : undefined,
        compressedKv: useCompression,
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
      if (data.running && data.activeConfig?.modelPath === effectiveModelPath) {
        setEditing(false);
        if (selected) {
          safeLocalStorageSet(lastModelKey, effectiveModelPath);
          safeLocalStorageSet(launchKey(effectiveModelPath, selected.engine), JSON.stringify({
            ...contexts, gpu2, dflash2, draft: dflashModelPath, compressedKv: useCompression,
            reasoningGuard, preset, llamaCtx,
          }));
        }
        if (chat && data.chatSelection && mountedRef.current) {
          // The provider event may arrive after the launch response.
          const next = data.chatSelection;
          const registered = () => getState().providers?.connections.some(c =>
            c.id === next.connectionId && c.models.some(m => m.id === next.modelId));
          if (!registered()) applyProviders(await api.get<Parameters<typeof applyProviders>[0]>('/api/model-providers'));
          if (mountedRef.current && registered()) openChat(next);
        }
      }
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
      {st.live.backend === 'Swift' ? (
        <p className="xs muted">Swift · 32K · {st.activeConfig?.preset === 'ja' ? 'DFlash-2 Agent Q4' : st.activeConfig?.preset === 'code' ? 'DFlash-2 Q8' : 'DFlash-2 オフ'}</p>
      ) : st.live.backend === 'llama-server' ? (
        <p className="xs muted">{`llama-server · ${st.live.max_ctx.toLocaleString()} トークン`}</p>
      ) : (
        <>
          {st.statusPending && <p className="xs muted">{tr('Refreshing · showing the previous reading')}</p>}
          <GlimmerReadings live={st.live}/>
        </>
      )}
      {selection && <Btn variant="primary" icon="plus" disabled={!canChat || !!streaming || locked} onClick={() => openChat(selection)}>新しいチャット</Btn>}
      {same && selected && <Btn size="sm" disabled={locked || !!streaming} onClick={() => setEditing(!editing)}>
        {editing ? '設定を閉じる' : '設定を変更'}
      </Btn>}
      {!same && <p className="small muted">切り替えると現在のモデルが停止し、同じ接続を使うチャットにも反映されます。</p>}
    </div>}
    {(!same || editing) && <>
      <fieldset disabled={locked} className="local-fields">
        {!selected && <label className="input-field"><span>Glimmer</span>
          <Select ariaLabel="Glimmer" value={effectiveModelPath} onChange={setModelPath}
            options={(st.assets.baseModels ?? []).map(m => ({ value: m.path, label: m.name }))}/>
        </label>}
        {swift ? <label className="input-field"><span>生成の高速化</span>
          <Select ariaLabel="生成の高速化" value={preset} onChange={setPreset} options={[
            { value: 'ja', label: '日本語 · DFlash-2 Agent Q4' },
            { value: 'code', label: 'コード · DFlash-2 Q8' },
            { value: 'off', label: 'DFlash-2 オフ' },
          ]}/>
          <small className="muted">RX 7800 XT · 32K コンテキスト · KV INT8 · PLE Q8_0 を直接読み込み</small>
        </label> : llama ? <label className="input-field"><span>コンテキスト長（トークン）</span>
          <input className="st-input" type="number" min="1" value={llamaCtx} onChange={e => setLlamaCtx(e.target.value)}/>
          <small className="muted">この PC の llama-server を使用します。GPU への配置は自動です。</small>
        </label> : <>
          {kfd && <div className="local-line">
            <strong className="small">Glimmer KFD · RX 7800 XT</strong>
            <Btn size="sm" onClick={() => {
              setContexts({ ...contexts, [topology]: 32768 });
              setCompressedKv(false);
              setDflash2(true);
              setDflashModelPath(st.assets.dflashModel);
            }}>会話用 32K</Btn>
            <Btn size="sm" onClick={() => {
              setContexts({ ...contexts, [topology]: 262144 });
              setCompressedKv(false);
            }}>長文用 256K</Btn>
          </div>}
          {kfd && <label className="input-field"><span>GPU 構成</span>
            <Select ariaLabel="GPU 構成" value={gpu2} onChange={v => setGpu2(v as Gpu2Mode)}
              options={[{ value: 'auto', label: st.secondaryGpu?.available ? '自動 · RX 7800 XT ＋ ' + st.secondaryGpu?.name : '自動' },
                { value: 'off', label: 'RX 7800 XT 単体' }, { value: 'cuda', label: '2 枚使用 · CUDA' }]}/>
          </label>}
          <label className="input-field"><span>コンテキスト長</span>
            <Select ariaLabel="コンテキスト長" value={String(ctx)} onChange={v => setContexts({ ...contexts, [topology]: Number(v) })}
              options={CTX_OPTIONS.map(o => ({ value: String(o.value), label: o.label + (o.value === 262144 ? ' · 長文' : o.value === 32768 ? ' · 高速' : '') }))}/>
          </label>
          {kfd && ctx >= 65536 && <label className="small">
            <input type="checkbox" checked={compressedKv} onChange={e => setCompressedKv(e.target.checked)}/> KV キャッシュを圧縮（実験的）
            <small className="muted" style={{ display: 'block' }}>VRAM を節約できます。長文では回答の精度が下がる場合があります。</small>
          </label>}
          {kfd && !dualGpuActive && selected?.quant === 'Q4_K_M' &&
            <p className="small muted">Q4_K_M は RX 7800 XT 単体の VRAM に収まりません。単体では IQ3_S を選択してください。</p>}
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
      <div className="local-line">
        <Btn disabled={!canLoad} onClick={() => void handleStart()}>
          {locked ? '読み込み中…' : same ? '設定を適用して再読み込み' : st.running ? '切り替えて読み込む' : '読み込む'}
        </Btn>
        {!same && <Btn variant="primary" disabled={!canLoad} onClick={() => void handleStart(true)}>読み込んでチャット</Btn>}
      </div>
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

    {err && !swift && !llama && /VRAM|out of memory/i.test(err) && <p className="small" role="alert">
      VRAM が不足しています。IQ3_S の会話用 32K を選ぶか、DFlash-2 をオフにしてください。
    </p>}
    {err && <LoadFailure detail={err} logPath={st.logPath}/>}
  </section>;
}
