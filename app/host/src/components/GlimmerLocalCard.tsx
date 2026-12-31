import { contextSizes, swiftContextSizes, lastModelKey, launchKey, standaloneLaunchKey, launchSettings, launchFailureMessage, operationLabels, type LocalOperation, type Gpu2Mode } from '../lib/local-launch';
import { safeLocalStorageGet, safeLocalStorageSet } from '../lib/store-types';
import { useCallback, useEffect, useRef, useState } from 'react';
import { api, ApiError } from '../lib/client';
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

export function LoadFailure({ detail, logPath, summary = '読み込めませんでした。ログを表示' }: { detail: string; logPath?: string; summary?: string }) {
  return <details className="local-failure">
    <summary>{summary}</summary>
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
  busId?: string;
  totalMib: number;
  freeMib: number | null;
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
  requested_ctx?: number;
  reported_ctx?: number;
  context_evidence?: 'requested-only'|'server-reported';
  glob_kv_cap: number;
  vram_free_mib: number;
  vram_total_mib: number;
  gpu2?: GlimmerLiveGpu2;
  gpu_offload?: { offloaded: number; total: number; devices: string[]; evidence: string };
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
  operation?: LocalOperation | null;
  cancelled?: boolean;
  logPath?: string;
  activeConfig?: { modelPath: string; backend: string; preset?: string;
    placement?: { deviceInventory?: {id:string;name:string;freeMib:number;totalMib:number}[] } };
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

type PendingAction = Omit<LocalOperation, 'id' | 'phase'> & { phase: LocalOperation['phase'] | 'connecting' };

// The picker and the standalone Serving card each own a single status stream.
export function useLocalStatus() {
  const [st, setSt] = useState<GlimmerStatusPayload | null>(null);
  const [statusError, setStatusError] = useState('');
  const [pending, setPending] = useState<PendingAction | null>(null);
  const poll = useRef<AbortController | null>(null);
  const request = useRef(0);
  const locked = !!(pending || st?.operation || st?.starting);

  const refresh = useCallback(async () => {
    poll.current?.abort();
    const ac = new AbortController();
    poll.current = ac;
    try {
      const data = await api.get<GlimmerStatusPayload>('/api/glimmer/status', ac.signal);
      if (ac.signal.aborted) return;
      setSt(data);
      setStatusError('');
      return data;
    } catch (e) {
      if (!ac.signal.aborted) setStatusError(e instanceof Error ? e.message : String(e));
    } finally {
      if (poll.current === ac) poll.current = null;
    }
  }, []);

  useEffect(() => () => {
    ++request.current;
    poll.current?.abort();
  }, []);

  useEffect(() => {
    if (!locked && !st?.running && !statusError) return;
    if (pending?.phase === 'checking' && !statusError && !st?.operation) void refresh();
    // A status probe can take longer than one tick. Never starve a slow response.
    const id = window.setInterval(() => {
      if (!poll.current) void refresh();
    }, locked ? 1000 : 3000);
    return () => window.clearInterval(id);
  }, [locked, pending, st?.running, st?.operation?.id, refresh, statusError]);

  function begin(action: PendingAction) {
    poll.current?.abort();
    setStatusError('');
    setPending(action);
    // Cancelling supersedes the initiating POST, even if it resolves last.
    const seq = ++request.current;
    return () => request.current === seq;
  }

  function finish(data?: GlimmerStatusPayload) {
    poll.current?.abort();
    setPending(null);
    if (data) {
      setSt(data);
      setStatusError('');
    } else void refresh();
  }

  return { st, statusError, refresh, pending, locked, begin, finish };
}

export function GlimmerLocalCard({ selected, managed, nativeBusy }: {
  nativeBusy?: boolean;
  selected?: LocalChoice;
  managed?: ReturnType<typeof useLocalStatus>;
}) {
  const swift = selected?.engine === 'swift';
  const [saved] = useState(() => launchSettings(safeLocalStorageGet(
    selected ? launchKey(selected.path, selected.engine) : standaloneLaunchKey)));
  const [preset, setPreset] = useState<string>(saved.preset);
  const [compressedKv, setCompressedKv] = useState(saved.compressedKv);
  const [editing, setEditing] = useState(false);
  const llama = selected?.engine === 'llama';
  const streaming = useStore(s => s.streaming);
  const providers = useStore(s => s.providers);
  const standalone = useLocalStatus();
  const { st, statusError, refresh, pending, locked, begin, finish } = managed ?? standalone;
  const [cancelled, setCancelled] = useState(false);
  const [now, setNow] = useState(Date.now);
  const [err, setErr] = useState('');
  const [actionError, setActionError] = useState('');
  const [connectionError, setConnectionError] = useState('');
  const [contexts, setContexts] = useState(saved.contexts);
  const [modelPath, setModelPath] = useState(selected ? '' : saved.modelPath);

  const [dflashModelPath, setDflashModelPath] = useState('');
  const [gpu2, setGpu2] = useState<Gpu2Mode>(saved.gpu2);
  const [dflash2, setDflash2] = useState(saved.dflash2);
  const [reasoningGuard, setReasoningGuard] = useState(saved.reasoningGuard);
  const [selectedLoras, setSelectedLoras] = useState<Record<string, number>>({});

  const operation = pending && pending.phase !== 'checking' ? pending : st?.operation ?? pending;
  const inPicker = !!managed;
  useEffect(() => {
    if (!inPicker) void refresh();
  }, [inPicker, refresh]);

  useEffect(() => {
    if (!operation) return;
    setNow(Date.now());
    const id = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [operation?.startedAt]);

  useEffect(() => {
    if (st?.assets?.dflashModel) {
      const restored = st.assets.dflashModels?.find(m => m.path === saved.draft);
      setDflashModelPath(prev => prev || restored?.path || st.assets.dflashModel);
    }
  }, [st?.assets, saved]);
  useEffect(() => {
    const models = st?.assets?.baseModels;
    if (!models?.length) return;
    // Restore only a model the host still discovers; drop stale paths after a file move.
    setModelPath(prev => {
      if (prev && models.some(m => m.path === prev)) return prev;
      return saved.modelPath && models.some(m => m.path === saved.modelPath) ? saved.modelPath : '';
    });
  }, [st?.assets?.baseModels, saved.modelPath]);

  const observed = useRef<LocalOperation | null>(null);
  useEffect(() => {
    const previous = observed.current;
    observed.current = st?.operation ?? null;
    if (pending) return;
    if (st?.operation) {
      setCancelled(false);
    } else if (previous && st) {
      if (previous.phase === 'cancelling') setCancelled(true);
      else if (st.running && st.lastError && !st.chatSelection) setConnectionError(st.lastError);
      else if (st.lastError) setErr(st.lastError);
    }
  }, [st, pending]);

  const kfd = st?.binKind === 'kfd';
  const dualGpuActive = kfd && Boolean(st?.secondaryGpu?.available) && gpu2 !== 'off';
  const topology = dualGpuActive ? 'dual' : 'single';
  const [llamaCtx, setLlamaCtx] = useState(saved.llamaCtx);
  const [swiftCtx, setSwiftCtx] = useState(saved.swiftCtx);
  const ctx = swift ? swiftCtx : llama ? Number(llamaCtx) : contexts[topology] ?? (st?.binKind === 'kfd' && !dualGpuActive ? 32768 : 262144);
  const recommendedPath = st
    ? resolveRecommendedModelPath(
        st.assets?.baseModels,
        dualGpuActive,
        st.recommendedModel?.path || st.assets?.baseModel || '',
      )
    : '';
  const effectiveModelPath = selected?.path || modelPath || recommendedPath;

  if (!st) return statusError ? <section className="st-card local-panel">
    <p className="small" role="alert">起動状態を確認できません。接続を確認してください。</p>
    <LoadFailure detail={statusError} summary="詳細を表示"/>
    <Btn onClick={() => void refresh()}>再試行</Btn>
  </section> : <p role="status" className="small muted">起動状態を確認中…</p>;
  const currentPath = st.activeConfig?.modelPath;
  const backend = st.activeConfig?.backend;
  const currentEngine = backend === 'swift' || backend === 'llama' ? backend : 'glimmer';
  const same = st.running && (!selected || (currentPath === effectiveModelPath && currentEngine === selected.engine));
  const selection = st.chatSelection;
  const registered = selection && providers?.connections.some(c =>
    c.id === selection.connectionId && c.models.some(m => m.id === selection.modelId));
  const canChat = registered && !statusError;
  const connectionIssue = !registered && (connectionError || (!selection && st.lastError)
    || '接続一覧にモデルが見つかりません。');
  const cancellable = operation === st.operation && operation?.phase !== 'cancelling' && operation?.phase !== 'stopping' ? st.operation : null;
  const phase = operation?.phase === 'connecting' ? 'チャットの接続を確認中' : operation ? operationLabels[operation.phase] : undefined;
  const elapsed = operation && Math.max(0, Math.floor((now - operation.startedAt) / 1000));
  const canLoad = !locked && !nativeBusy && !statusError && !!effectiveModelPath && !streaming && Number.isSafeInteger(ctx) && ctx > 0;
  const useCompression = kfd && compressedKv && ctx >= 65536;

  const toggleLora = (path: string) => {
    setSelectedLoras(prev => {
      const next = { ...prev };
      if (path in next) delete next[path];
      else next[path] = 1.0;
      return next;
    });
  };

  async function connectChat(data: GlimmerStatusPayload, retry = false) {
    const current = begin({ modelPath: data.activeConfig?.modelPath || '', phase: 'connecting', startedAt: Date.now() });
    let status = data;
    let stale = false;
    setConnectionError('');
    try {
      if (retry) {
        status = await api.post<GlimmerStatusPayload>('/api/glimmer/register', { managedPid: data.managedPid });
        if (!current()) return;
      }
      const next = status.chatSelection;
      if (!next) throw new Error(status.lastError || 'モデルのチャット接続が登録されていません。');
      const isRegistered = () => getState().providers?.connections.some(c =>
        c.id === next.connectionId && c.models.some(m => m.id === next.modelId));
      if (!isRegistered()) {
        const updated = await api.get<Parameters<typeof applyProviders>[0]>('/api/model-providers');
        if (!current()) return;
        // A stop or switch in a different window supersedes the old selection.
        const live = await api.get<GlimmerStatusPayload>('/api/glimmer/status');
        if (!current()) return;
        status = live;
        if (!live.running || live.operation || live.managedPid !== data.managedPid ||
            live.chatSelection?.connectionId !== next.connectionId || live.chatSelection?.modelId !== next.modelId) return;
        applyProviders(updated);
      }
      if (!isRegistered()) throw new Error('接続一覧にモデルが見つかりません。');
      openChat(next);
    } catch (e) {
      stale = e instanceof ApiError && e.status === 409;
      if (current() && !stale) setConnectionError(e instanceof Error ? e.message : String(e));
    } finally {
      if (current()) finish(stale ? undefined : status);
    }
  }

  async function handleStart(chat = false) {
    const current = begin({ modelPath: effectiveModelPath, phase: 'checking', startedAt: Date.now() });
    setCancelled(false);
    setErr('');
    setActionError('');
    setConnectionError('');
    try {
      const loras = Object.entries(selectedLoras).map(([path, scale]) => ({ path, scale }));
      const data = await api.post<GlimmerStatusPayload>('/api/glimmer/start', swift ? {
        backend: 'swift', modelPath: effectiveModelPath, preset, ctx, kv: 'int8',
      } : llama ? {
        backend: 'llama', modelPath: effectiveModelPath, ctx, gpu2, reuseIfRunning: !same,
      } : {
        backend: kfd ? 'kfd' : 'hip',
        compressedKv: useCompression,
        ctx,
        modelPath: effectiveModelPath || st?.assets.baseModel || undefined,
        dflashModelPath: dflash2 ? (dflashModelPath || st?.assets.dflashModel || undefined) : undefined,
        gpu2: kfd ? gpu2 : 'off',
        dflash2: dflash2 && Boolean(dflashModelPath || st?.assets.dflashModel),
        reasoningGuard,
        loras: kfd ? [] : loras,
      });
      if (!current()) return;
      if (data.cancelled) {
        finish(data);
        setCancelled(true);
        return;
      }
      if (data.lastError && !data.running) setErr(data.lastError);
      if (data.running && data.activeConfig?.modelPath === effectiveModelPath) {
        setEditing(false);
        if (selected) {
          safeLocalStorageSet(lastModelKey, effectiveModelPath);
          safeLocalStorageSet(launchKey(effectiveModelPath, selected.engine), JSON.stringify({
            ...contexts, gpu2, dflash2, draft: dflashModelPath, compressedKv: useCompression,
            reasoningGuard, preset, llamaCtx, swiftCtx,
          }));
        } else {
          safeLocalStorageSet(lastModelKey, effectiveModelPath);
          safeLocalStorageSet(standaloneLaunchKey, JSON.stringify({
            modelPath: effectiveModelPath, ...contexts, gpu2, dflash2, draft: dflashModelPath,
            compressedKv: useCompression, reasoningGuard, preset, llamaCtx, swiftCtx,
          }));
        }
        if (chat) return connectChat(data);
      }
      finish(data);
    } catch (e) {
      if (!current()) return;
      finish();
      setErr(e instanceof Error ? e.message : String(e));
    }
  }

  async function handleStop(cancel?: LocalOperation) {
    const current = begin({
      modelPath: cancel?.modelPath || currentPath || st?.live?.model || '',
      phase: cancel ? 'cancelling' : 'stopping',
      startedAt: cancel?.startedAt ?? Date.now(),
    });
    setCancelled(false);
    setErr('');
    setActionError('');
    setConnectionError('');
    try {
      const data = cancel
        ? await api.post<GlimmerStatusPayload>('/api/glimmer/cancel', { id: cancel.id })
        : await api.post<GlimmerStatusPayload>('/api/glimmer/stop', {});
      if (!current()) return;
      finish(data);
      setCancelled(!!data.cancelled);
    } catch (e) {
      if (!current()) return;
      finish();
      if (cancel && e instanceof ApiError && e.status === 409) return;
      setActionError(cancel ? 'キャンセルできませんでした。読み込み状態を確認し、もう一度お試しください。'
        : '停止できませんでした。接続を確認し、もう一度お試しください。');
      setErr(e instanceof Error ? e.message : String(e));
    }
  }

  async function handleLiveLoraScale(index: number, scale: number) {
    try {
      await api.post('/api/glimmer/lora', { index, scale });
      await refresh();
    } catch (e) {
      setActionError('LoRA の強度を変更できませんでした。接続を確認してください。');
      setErr(e instanceof Error ? e.message : String(e));
    }
  }

  if (managed && !selected && !locked && !st.running && !err && !cancelled && !statusError) return null;
  return <section className="st-card local-panel" aria-label="読み込み設定">
    {operation && <div className="st-card native-progress" data-state="running">
      <div className="native-progress__row">
        <span className="native-progress__ring" aria-hidden="true"/>
        <div className="native-progress__text">
          <p className="native-progress__step" role="status" aria-live="polite" title={operation.modelPath}>{operation.modelPath.split('/').pop()}<span className="sr-only">{phase ? ` · ${phase}` : ''}</span></p>
          <p className="native-progress__numbers" aria-live="off">{phase} · {elapsed} 秒経過</p>
        </div>
        {cancellable && <Btn size="sm" onClick={() => void handleStop(cancellable)}>キャンセル</Btn>}
      </div>
      <div className="native-progress__bar" role="progressbar" aria-label={phase} data-indeterminate><i/></div>
    </div>}
    {cancelled && !locked && <p className="small" role="status">読み込みをキャンセルしました。</p>}
    {statusError && <div className="local-line">
      <p className="small muted" role="status">起動状態を確認できません。再接続中…</p>
      <Btn size="sm" onClick={() => void refresh()}>再試行</Btn>
    </div>}
    {!locked && st.running && st.live && <div className="local-live">
      <div className="local-line"><strong>読み込み済み</strong>
        <Btn size="sm" disabled={!!statusError || !!streaming} onClick={() => void handleStop()}>停止</Btn>
      </div>
      <strong title={currentPath}>{currentPath?.split('/').pop() || st.live.model}</strong>
      {st.live.backend === 'Swift' ? (
        <p className="xs muted">Swift · {st.live.max_ctx / 1024}K · {st.activeConfig?.preset === 'ja' ? 'DFlash-2 Agent Q4' : st.activeConfig?.preset === 'code' ? 'DFlash-2 Q8' : 'DFlash-2 オフ'}</p>
      ) : st.live.backend === 'llama-server' ? (
        <>
          <p className="xs muted">{`llama-server · ${st.live.max_ctx.toLocaleString()} トークン${st.live.gpu_offload ? ` · ${st.live.gpu_offload.devices.join(' + ')} (${st.live.gpu_offload.offloaded}/${st.live.gpu_offload.total} 層)` : ''}`}</p>
          {!!st.activeConfig?.placement?.deviceInventory?.length&&<p className="xs muted">起動前の空きVRAM：{st.activeConfig.placement.deviceInventory.map(d=>d.id+' '+(d.freeMib/1024).toFixed(1)+' / '+(d.totalMib/1024).toFixed(1)+' GiB').join(' · ')}</p>}
          {st.live.context_evidence==='requested-only'&&<p className="xs muted">コンテキスト容量は設定値です。サーバーの実割当は未確認です。</p>}
          {st.live.context_evidence==='server-reported'&&st.live.reported_ctx!==undefined&&st.live.requested_ctx!==undefined&&st.live.reported_ctx!==st.live.requested_ctx&&
            <p className="xs muted" role={st.live.reported_ctx<st.live.requested_ctx?'status':undefined}>設定 {st.live.requested_ctx.toLocaleString()} · サーバー割当 {st.live.reported_ctx.toLocaleString()} トークン{st.live.reported_ctx<st.live.requested_ctx?'（設定より短い）':''}</p>}
        </>
      ) : (
        <>
          {st.statusPending && <p className="xs muted">{tr('Refreshing · showing the previous reading')}</p>}
          <GlimmerReadings live={st.live}/>
        </>
      )}
      {selection && <Btn variant="primary" icon="plus" disabled={!canChat || !!streaming || locked} onClick={() => openChat(selection)}>新しいチャット</Btn>}
      {connectionIssue && <>
        <p className="small" role="alert">モデルは起動しましたが、チャットに接続できません。接続設定を確認してください。</p>
        <LoadFailure detail={connectionIssue} summary="詳細を表示"/>
        <Btn size="sm" disabled={!!streaming || !!statusError} onClick={() => void connectChat(st, true)}>接続を再試行</Btn>
      </>}
      {same && selected && <Btn size="sm" disabled={locked || !!streaming} onClick={() => setEditing(!editing)}>
        {editing ? '設定を閉じる' : '設定を変更'}
      </Btn>}
      {!same && <p className="small muted">切り替えると現在のモデルが停止し、同じ接続を使うチャットにも反映されます。</p>}
    </div>}
    {!locked && (!managed || selected) && (!same || editing) && <>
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
          <small className="muted">RX 7800 XT · {Math.round(swiftCtx / 1024)}K コンテキスト · KV INT8 · PLE Q8_0 を直接読み込み</small>
        </label> : null}
        {swift ? <label className="input-field"><span>コンテキスト長（Swift）</span>
          <Select ariaLabel="Swift コンテキスト長" value={String(swiftCtx)} onChange={v => setSwiftCtx(Number(v))}
            options={swiftContextSizes.map(n => ({ value: String(n), label: `${n / 1024}K トークン` }))}/>
        </label> : llama ? <><label className="input-field"><span>コンテキスト長（トークン）</span>
          <input className="st-input" type="number" min="1" value={llamaCtx} onChange={e => setLlamaCtx(e.target.value)}/>
          <small className="muted">この PC の llama-server で全層の GPU 配置を確認します。</small>
        </label><label className="input-field"><span>GPU 構成</span>
          <Select ariaLabel="llama-server GPU 構成" value={gpu2} onChange={v => setGpu2(v as Gpu2Mode)}
            options={[{ value: 'auto', label: '自動 · 容量に応じて選ぶ' }, { value: 'off', label: 'AMD 主GPU単体' }, { value: 'cuda', label: 'AMD ＋ CUDA' }]}/>
          <small className="muted">外部エンジンの対応が必要です。2枚の場合は層分割を使用します。明示デバイス指定がない場合は RX 7800 XT / RTX 3060 を対象とします。</small>
        </label></> : <>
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
              options={[{ value: 'auto', label: st.secondaryGpu?.available ? '自動 · RX 7800 XT ＋ ' + st.secondaryGpu?.name + (st.secondaryGpu.busId?' ('+st.secondaryGpu.busId+')':'') : '自動' },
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
          {err && !actionError ? '再試行' : same ? '設定を適用して再読み込み' : st.running ? '切り替えて読み込む' : '読み込む'}
        </Btn>
        {!same && <Btn variant="primary" disabled={!canLoad} onClick={() => void handleStart(true)}>読み込んでチャット</Btn>}
      </div>
    </>}
    {!locked && st.live && st.live.loras?.length > 0 ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
          <span className="xs muted">LoRA の強度</span>
          {st.live.loras.map(l => (
            <div key={l.index} style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
              <span className="small" style={{ minWidth: '220px' }}>{l.path.split('/').pop()}</span>
              <input
                type="range"
                aria-label={`LoRA ${l.path.split('/').pop()} の強度`}
                aria-valuetext={`${l.scale.toFixed(1)}×`}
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

    {err && <>
      <p className="small" role="alert">{actionError || launchFailureMessage(err, selected?.engine)}</p>
      <LoadFailure detail={err} logPath={st.logPath} summary="詳細を表示"/>
    </>}
  </section>;
}
