import { memo, useCallback, useEffect, useId, useMemo, useRef, useState, type CSSProperties } from 'react';
import { api } from '../../lib/client';
import {
  RX7800XT_OPTIMIZED_PRESETS,
  applyOptimizedPreset,
  getPresetLaunchArgs,
  type DesktopOsProfileId,
  type Rx7800XtOptimizedConfigRecord,
  type Rx7800XtOptimizedPreset,
  type Rx7800XtOptimizedPresetId,
} from '../../lib/mixServeDesktopBridge.mjs';
import { Rx7800XtLinuxPreflightCard } from './Rx7800XtLinuxPreflightCard';

export interface Rx7800XtOptimizedPresetsApiResponse {
  activePresetId?: Rx7800XtOptimizedPresetId | string | null;
  osProfile?: DesktopOsProfileId | string | null;
  presets?: readonly Rx7800XtOptimizedPreset[] | Record<string, Rx7800XtOptimizedPreset>;
  config?: Record<string, unknown> | null;
}

export interface Rx7800XtOptimizedPresetApplyResponse {
  ok?: boolean;
  activePresetId?: Rx7800XtOptimizedPresetId | string | null;
  osProfile?: DesktopOsProfileId | string | null;
  message?: string;
  config?: Rx7800XtOptimizedConfigRecord | Record<string, unknown> | null;
  effectiveConfig?: Rx7800XtOptimizedConfigRecord | Record<string, unknown> | null;
  launchArgs?: readonly string[];
  linuxTtmPinnedCapNote?: string | null;
  reloaded?: boolean;
  reloadNote?: string | null;
}

export interface Rx7800XtDiscoveredModelEntry {
  id?: string;
  label?: string;
  name?: string;
  modelPath?: string | null;
  mixPath?: string | null;
  plePath?: string | null;
  drafterPath?: string | null;
  drafter?: string | null;
  sizeGib?: number | null;
  paths?: {
    modelPath?: string | null;
    mixPath?: string | null;
    plePath?: string | null;
    drafterPath?: string | null;
  } | null;
}

export interface Rx7800XtLinuxModelsApiResponse {
  ok?: boolean;
  preset?: string | null;
  models?: readonly Rx7800XtDiscoveredModelEntry[];
  items?: readonly Rx7800XtDiscoveredModelEntry[];
  paths?: {
    modelPath?: string | null;
    mixPath?: string | null;
    plePath?: string | null;
    drafterPath?: string | null;
  } | null;
}

export interface Rx7800XtResolvedModelPaths {
  modelPath?: string;
  mixPath?: string;
  plePath?: string;
  drafterPath?: string;
}

interface Rx7800XtPickPathResponse {
  ok?: boolean;
  cancelled?: boolean;
  canceled?: boolean;
  path?: string | null;
  folderPath?: string | null;
  filePath?: string | null;
  dir?: string | null;
  message?: string;
  messageJa?: string;
  error?: string;
}

interface Rx7800XtModelDirsResponse {
  ok?: boolean;
  dirs?: readonly string[];
  message?: string;
  messageJa?: string;
  error?: string;
}

interface Rx7800XtJobStartResponse {
  ok?: boolean;
  jobId?: string | null;
  id?: string | null;
  status?: string | null;
  message?: string;
  messageJa?: string;
  error?: string;
}

type PathFieldKey = 'modelPath' | 'mixPath' | 'plePath' | 'drafterPath';

interface PathFieldSpec {
  key: PathFieldKey;
  kind: 'model' | 'mix' | 'ple' | 'drafter';
  label: string;
  flag: string;
  placeholder: string;
  dialogTitle: string;
  extensions: readonly string[];
}

export interface Rx7800XtMixDesktopBarProps {
  currentConfig?: Record<string, unknown> | null;
  activePresetId?: Rx7800XtOptimizedPresetId | string | null;
  onApplyPreset?: (
    nextConfig: Rx7800XtOptimizedConfigRecord,
    preset: Rx7800XtOptimizedPreset,
  ) => void | Promise<void>;
  onApplied?: (
    presetId: Rx7800XtOptimizedPresetId,
    nextConfig: Rx7800XtOptimizedConfigRecord,
  ) => void;
  defaultOpenGuide?: boolean;
  initialOsProfile?: DesktopOsProfileId;
  selfWireApi?: boolean;
  className?: string;
}

const DEFAULT_PRESET_LIST: readonly Rx7800XtOptimizedPreset[] = Object.values(RX7800XT_OPTIMIZED_PRESETS);

const PATH_FIELD_SPECS: readonly PathFieldSpec[] = [
  {
    key: 'modelPath',
    kind: 'model',
    label: 'モデル',
    flag: '--model',
    placeholder: '「ファイル選択...」で選択（手入力不要）',
    dialogTitle: 'モデルファイルを選択（.gguf / .mix）',
    extensions: ['.gguf', '.mix', '.mix1', '.safetensors'],
  },
  {
    key: 'mixPath',
    kind: 'mix',
    label: 'Mix',
    flag: '--mix',
    placeholder: '「ファイル選択...」で選択（手入力不要）',
    dialogTitle: 'Mix ファイルを選択（.mix）',
    extensions: ['.mix', '.mix1'],
  },
  {
    key: 'plePath',
    kind: 'ple',
    label: 'PLE',
    flag: '--ple',
    placeholder: '「ファイル選択...」で選択（任意）',
    dialogTitle: 'PLE ファイルを選択',
    extensions: ['.ple', '.gguf', '.bin'],
  },
  {
    key: 'drafterPath',
    kind: 'drafter',
    label: 'Drafter',
    flag: '--drafter',
    placeholder: '「ファイル選択...」で選択（任意）',
    dialogTitle: 'Drafter モデルファイルを選択',
    extensions: ['.gguf', '.mix', '.mix1', '.bin'],
  },
] as const;

const QUICK_STEPS_JA = [
  {
    step: 1,
    title: 'モデル自動検出＆選択',
    detail:
      '「モデル自動検出」または「フォルダ追加...」から Qwen4-35B-A3B（.mix / .gguf）、Muse Glimmer 1.5 30B、または NemoChonk-Nano-95B-A7B Compact を検出して選びます（個別パスも「ファイル選択...」で選択可能）。',
  },
  {
    step: 2,
    title: 'プリセット選択（Linux 最適化）',
    detail:
      '「RX 7800 XT 最適化プリセット」から用途に合う構成を選びます。Ubuntu Linux（512 MiB VRAM 予約）、k5v4 / q8_0、--ple-io、--vision-mode cpu（0.00 GiB VRAM）、STRATA_KV_FP8=0 が自動設定されます。',
  },
  {
    step: 3,
    title: '適用してリロード',
    detail:
      '「適用してリロード」または「GUIで今すぐ実行」を1クリックすれば設定保存と実行まで一気に完了します。上部の ROCm 10.2 / TTM 85% ステータスもあわせて確認できます。',
  },
] as const;

const CONTAINER_STYLE: CSSProperties = {
  display: 'flex',
  flexDirection: 'column',
  gap: 8,
  padding: '10px 12px',
  borderRadius: 'var(--st-r-md, 10px)',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.25))',
  background: 'var(--st-surface, rgba(15, 23, 42, 0.04))',
  fontSize: 12,
  lineHeight: 1.45,
};

const HEADER_ROW_STYLE: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'space-between',
  gap: 8,
  flexWrap: 'wrap',
};

const TITLE_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  gap: 6,
  flexWrap: 'wrap',
  fontWeight: 600,
  fontSize: 12,
  color: 'var(--st-ink, inherit)',
};

const CONTROLS_ROW_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  gap: 6,
  flexWrap: 'wrap',
};

const MODEL_BAR_STYLE: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  gap: 8,
  flexWrap: 'wrap',
  padding: '6px 8px',
  borderRadius: 'var(--st-r-sm, 8px)',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.25))',
  background: 'var(--st-surface-elevated, rgba(255, 255, 255, 0.03))',
};

const MODEL_SELECT_STYLE: CSSProperties = {
  flex: 1,
  minWidth: 200,
  maxWidth: 420,
  padding: '4px 8px',
  borderRadius: 'var(--st-r-sm, 6px)',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.35))',
  background: 'var(--st-surface, transparent)',
  color: 'var(--st-ink, inherit)',
  fontSize: 11,
};

const PATHS_PANEL_STYLE: CSSProperties = {
  display: 'grid',
  gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
  gap: 6,
  padding: '6px 8px',
  borderRadius: 'var(--st-r-sm, 8px)',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.22))',
  background: 'var(--st-surface-muted, rgba(15, 23, 42, 0.03))',
};

const PATH_ROW_STYLE: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  gap: 6,
  minWidth: 0,
};

const PATH_LABEL_STYLE: CSSProperties = {
  fontSize: 10,
  fontWeight: 600,
  color: 'var(--st-ink-muted, #475569)',
  minWidth: 50,
  whiteSpace: 'nowrap',
};

const PATH_INPUT_STYLE: CSSProperties = {
  flex: 1,
  minWidth: 100,
  padding: '3px 6px',
  borderRadius: 'var(--st-r-sm, 6px)',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.32))',
  background: 'var(--st-surface, transparent)',
  color: 'var(--st-ink, inherit)',
  fontSize: 10.5,
  fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace',
};

const BADGE_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  padding: '1px 6px',
  borderRadius: 'var(--st-r-pill, 9999px)',
  fontSize: 10,
  fontWeight: 600,
  background: 'var(--st-accent-soft, rgba(16, 185, 129, 0.14))',
  color: 'var(--st-accent, #059669)',
};

const MODEL_BADGE_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  padding: '1px 6px',
  borderRadius: 'var(--st-r-pill, 9999px)',
  fontSize: 9.5,
  fontWeight: 600,
  background: 'rgba(148, 163, 184, 0.16)',
  color: 'var(--st-ink-muted, #475569)',
};

const BUTTON_STYLE: CSSProperties = {
  appearance: 'none',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.35))',
  background: 'transparent',
  color: 'var(--st-ink, inherit)',
  borderRadius: 'var(--st-r-sm, 6px)',
  padding: '3px 8px',
  fontSize: 11,
  fontWeight: 500,
  cursor: 'pointer',
  whiteSpace: 'nowrap',
};

const MINI_BUTTON_STYLE: CSSProperties = {
  ...BUTTON_STYLE,
  padding: '2px 7px',
  fontSize: 10,
};

const PRIMARY_BUTTON_STYLE: CSSProperties = {
  ...BUTTON_STYLE,
  borderColor: 'var(--st-accent, #10b981)',
  background: 'var(--st-accent, #10b981)',
  color: '#ffffff',
  fontWeight: 600,
};

const PRESET_GRID_STYLE: CSSProperties = {
  display: 'grid',
  gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))',
  gap: 6,
};

const CARD_BASE_STYLE: CSSProperties = {
  display: 'flex',
  flexDirection: 'column',
  alignItems: 'flex-start',
  gap: 3,
  width: '100%',
  textAlign: 'left',
  padding: '8px 10px',
  borderRadius: 'var(--st-r-sm, 8px)',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.3))',
  background: 'var(--st-surface-elevated, transparent)',
  color: 'var(--st-ink, inherit)',
  cursor: 'pointer',
  transition: 'border-color 120ms ease, background-color 120ms ease',
};

const CARD_ACTIVE_STYLE: CSSProperties = {
  ...CARD_BASE_STYLE,
  borderColor: 'var(--st-accent, #10b981)',
  background: 'var(--st-accent-soft, rgba(16, 185, 129, 0.10))',
};

const SPEC_ROW_STYLE: CSSProperties = {
  display: 'flex',
  flexWrap: 'wrap',
  gap: 4,
  fontSize: 10,
  color: 'var(--st-ink-muted, #64748b)',
};

const PREVIEW_ROW_STYLE: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'space-between',
  gap: 8,
  flexWrap: 'wrap',
};

const CLI_DRAWER_STYLE: CSSProperties = {
  display: 'flex',
  flexDirection: 'column',
  gap: 6,
  padding: '6px 8px',
  borderRadius: 'var(--st-r-sm, 6px)',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.28))',
  background: 'var(--st-surface-muted, rgba(15, 23, 42, 0.05))',
};

const CLI_PREVIEW_STYLE: CSSProperties = {
  margin: 0,
  padding: '6px 8px',
  borderRadius: 'var(--st-r-sm, 6px)',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.3))',
  background: 'var(--st-surface-muted, rgba(15, 23, 42, 0.06))',
  fontSize: 10.5,
  fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace',
  overflowX: 'auto',
  whiteSpace: 'pre-wrap',
  wordBreak: 'break-word',
};

const TOAST_SUCCESS_STYLE: CSSProperties = {
  padding: '5px 8px',
  borderRadius: 'var(--st-r-sm, 6px)',
  background: 'rgba(16, 185, 129, 0.12)',
  border: '1px solid rgba(16, 185, 129, 0.35)',
  color: 'var(--st-accent, #047857)',
  fontSize: 11,
};

const TOAST_ERROR_STYLE: CSSProperties = {
  padding: '5px 8px',
  borderRadius: 'var(--st-r-sm, 6px)',
  background: 'rgba(239, 68, 68, 0.12)',
  border: '1px solid rgba(239, 68, 68, 0.35)',
  color: '#b91c1c',
  fontSize: 11,
};

const GUIDE_PANEL_STYLE: CSSProperties = {
  display: 'flex',
  flexDirection: 'column',
  gap: 6,
  padding: '8px 10px',
  borderRadius: 'var(--st-r-sm, 8px)',
  border: '1px dashed var(--st-border, rgba(148, 163, 184, 0.4))',
  background: 'var(--st-surface-muted, rgba(148, 163, 184, 0.08))',
};

const STEP_LIST_STYLE: CSSProperties = {
  margin: 0,
  paddingLeft: 0,
  listStyle: 'none',
  display: 'flex',
  flexDirection: 'column',
  gap: 5,
  fontSize: 11,
};

const STEP_ITEM_BTN_STYLE: CSSProperties = {
  appearance: 'none',
  display: 'flex',
  alignItems: 'flex-start',
  gap: 8,
  width: '100%',
  textAlign: 'left',
  padding: '4px 6px',
  borderRadius: 'var(--st-r-sm, 6px)',
  border: '1px solid transparent',
  background: 'transparent',
  color: 'var(--st-ink, inherit)',
  cursor: 'pointer',
  fontSize: 11,
  lineHeight: 1.4,
};

const CHECKBOX_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  justifyContent: 'center',
  flexShrink: 0,
  width: 16,
  height: 16,
  marginTop: 1,
  borderRadius: 4,
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.5))',
  fontSize: 10,
  fontWeight: 700,
};

const CHECKBOX_DONE_STYLE: CSSProperties = {
  ...CHECKBOX_STYLE,
  borderColor: 'var(--st-accent, #10b981)',
  background: 'var(--st-accent, #10b981)',
  color: '#ffffff',
};

function formatCtxLabel(maxContext: number): string {
  if (maxContext >= 524288) return '512K';
  if (maxContext >= 262144) return '262K';
  return `${Math.round(maxContext / 1024)}K`;
}

function normalizeOsProfile(raw?: unknown): DesktopOsProfileId {
  if (raw === 'windows_11_wddm') return 'windows_11_wddm';
  if (raw === 'ubuntu_2404_headless') return 'ubuntu_2404_headless';
  return 'ubuntu_2404_display';
}

function normalizePresetsFromApi(
  raw?: Rx7800XtOptimizedPresetsApiResponse['presets'],
): readonly Rx7800XtOptimizedPreset[] {
  if (Array.isArray(raw) && raw.length > 0) return raw;
  if (raw && typeof raw === 'object') {
    const values = Object.values(raw).filter(
      (item): item is Rx7800XtOptimizedPreset => Boolean(item && typeof item === 'object' && 'id' in item),
    );
    if (values.length > 0) return values;
  }
  return DEFAULT_PRESET_LIST;
}

function extractEntryPaths(entry: Rx7800XtDiscoveredModelEntry | null | undefined): Rx7800XtResolvedModelPaths {
  if (!entry || typeof entry !== 'object') return {};
  const nested = entry.paths && typeof entry.paths === 'object' ? entry.paths : {};
  const modelPath = (entry.modelPath ?? nested.modelPath ?? '').trim();
  const mixPath = (entry.mixPath ?? nested.mixPath ?? '').trim();
  const plePath = (entry.plePath ?? nested.plePath ?? '').trim();
  const drafterPath = (entry.drafterPath ?? nested.drafterPath ?? '').trim();

  const out: Rx7800XtResolvedModelPaths = {};
  if (modelPath) out.modelPath = modelPath;
  if (mixPath) out.mixPath = mixPath;
  if (plePath) out.plePath = plePath;
  if (drafterPath) out.drafterPath = drafterPath;
  return out;
}

function getEntryKey(entry: Rx7800XtDiscoveredModelEntry, idx: number): string {
  if (typeof entry.id === 'string' && entry.id.trim()) return entry.id.trim();
  const paths = extractEntryPaths(entry);
  return paths.mixPath || paths.modelPath || `model-${idx}`;
}

function getEntryLabel(entry: Rx7800XtDiscoveredModelEntry, idx: number): string {
  const base =
    (typeof entry.label === 'string' && entry.label.trim()) ||
    (typeof entry.name === 'string' && entry.name.trim()) ||
    extractEntryPaths(entry).mixPath?.split('/').pop() ||
    extractEntryPaths(entry).modelPath?.split('/').pop() ||
    `Model #${idx + 1}`;
  const sizePart =
    typeof entry.sizeGib === 'number' && Number.isFinite(entry.sizeGib) && entry.sizeGib > 0
      ? ` (${entry.sizeGib.toFixed(2)} GiB)`
      : '';
  const extras: string[] = [];
  const paths = extractEntryPaths(entry);
  if (paths.plePath) extras.push('+PLE');
  if (paths.drafterPath) extras.push('+Draft');
  return `${base}${sizePart}${extras.length > 0 ? ` [${extras.join(' ')}]` : ''}`;
}

function hasAnyPath(paths: Rx7800XtResolvedModelPaths | null | undefined): boolean {
  if (!paths) return false;
  return Boolean(paths.modelPath || paths.mixPath || paths.plePath || paths.drafterPath);
}

function extractPickedPath(resp: Rx7800XtPickPathResponse | null | undefined): string {
  if (!resp || typeof resp !== 'object') return '';
  const raw = resp.path ?? resp.folderPath ?? resp.filePath ?? resp.dir ?? '';
  return typeof raw === 'string' ? raw.trim() : '';
}

function isCancelledPick(resp: Rx7800XtPickPathResponse | null | undefined): boolean {
  return Boolean(resp?.cancelled || resp?.canceled);
}

function getBasename(filePath: string): string {
  const parts = filePath.split(/[\\/]/);
  return parts[parts.length - 1] || filePath;
}

export const Rx7800XtMixDesktopBar = memo(function Rx7800XtMixDesktopBar({
  currentConfig,
  activePresetId,
  onApplyPreset,
  onApplied,
  defaultOpenGuide = false,
  initialOsProfile,
  selfWireApi,
  className,
}: Rx7800XtMixDesktopBarProps) {
  const isApiMode = selfWireApi ?? !onApplyPreset;
  const guidePanelId = useId();
  const cliPreviewId = useId();
  const modelSelectId = useId();
  const pathsPanelId = useId();
  const mountedRef = useRef(true);

  const [guideOpen, setGuideOpen] = useState(defaultOpenGuide);
  const [cliPreviewOpen, setCliPreviewOpen] = useState(false);
  const [pathsOpen, setPathsOpen] = useState(false);
  const [copiedCli, setCopiedCli] = useState(false);
  const [presetList, setPresetList] = useState<readonly Rx7800XtOptimizedPreset[]>(DEFAULT_PRESET_LIST);
  const [apiActivePresetId, setApiActivePresetId] = useState<string | null>(null);
  const [apiConfig, setApiConfig] = useState<Record<string, unknown> | null>(null);
  const [lastAppliedId, setLastAppliedId] = useState<string | null>(null);

  // Linux-first default: ubuntu_2404_display (512 MiB VRAM reserve).
  // Still honors explicit initialOsProfile or currentConfig.osProfile for backward compatibility.
  const [osProfile, setOsProfile] = useState<DesktopOsProfileId>(() =>
    normalizeOsProfile(initialOsProfile ?? currentConfig?.osProfile ?? 'ubuntu_2404_display'),
  );

  const [loadingList, setLoadingList] = useState(false);
  const [applyingId, setApplyingId] = useState<string | null>(null);
  const [reloadingNow, setReloadingNow] = useState(false);
  const [discoveringModels, setDiscoveringModels] = useState(false);
  const [addingFolder, setAddingFolder] = useState(false);
  const [pickingField, setPickingField] = useState<PathFieldKey | null>(null);
  const [startingGuiJob, setStartingGuiJob] = useState(false);
  const [discoveredModels, setDiscoveredModels] = useState<readonly Rx7800XtDiscoveredModelEntry[]>([]);
  const [selectedModelKey, setSelectedModelKey] = useState<string>('');
  const [selectedPaths, setSelectedPaths] = useState<Rx7800XtResolvedModelPaths>({});
  const [toast, setToast] = useState<{ kind: 'success' | 'error'; message: string } | null>(null);
  const [completedSteps, setCompletedSteps] = useState<Record<number, boolean>>({
    1: false,
    2: false,
    3: false,
  });

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (initialOsProfile) {
      setOsProfile(normalizeOsProfile(initialOsProfile));
    } else if (currentConfig?.osProfile) {
      setOsProfile(normalizeOsProfile(currentConfig.osProfile));
    }
  }, [initialOsProfile, currentConfig?.osProfile]);

  useEffect(() => {
    if (!isApiMode) return;
    const ac = new AbortController();
    setLoadingList(true);
    void api
      .get<Rx7800XtOptimizedPresetsApiResponse>('/api/rx7800xt/optimized-presets', ac.signal)
      .then((data) => {
        if (!mountedRef.current || ac.signal.aborted || !data || typeof data !== 'object') return;
        setPresetList(normalizePresetsFromApi(data.presets));
        if (typeof data.activePresetId === 'string' && data.activePresetId.trim()) {
          setApiActivePresetId(data.activePresetId.trim());
        }
        if (data.config && typeof data.config === 'object') {
          setApiConfig(data.config);
        }
        if (data.osProfile && !initialOsProfile) {
          setOsProfile(normalizeOsProfile(data.osProfile));
        }
      })
      .catch(() => {
        // Gracefully keep built-in RX7800XT_OPTIMIZED_PRESETS if API route is offline.
      })
      .finally(() => {
        if (mountedRef.current && !ac.signal.aborted) setLoadingList(false);
      });
    return () => ac.abort();
  }, [isApiMode, initialOsProfile]);

  const effectiveConfig = currentConfig ?? apiConfig ?? null;

  const selectedId = useMemo(() => {
    if (activePresetId) return String(activePresetId);
    const fromCfg =
      effectiveConfig && typeof effectiveConfig === 'object'
        ? (effectiveConfig.optimizedPresetId as string | undefined)
        : undefined;
    return fromCfg || lastAppliedId || apiActivePresetId;
  }, [activePresetId, effectiveConfig, lastAppliedId, apiActivePresetId]);

  const activePreset = useMemo(() => {
    if (selectedId && selectedId in RX7800XT_OPTIMIZED_PRESETS) {
      return RX7800XT_OPTIMIZED_PRESETS[selectedId as Rx7800XtOptimizedPresetId];
    }
    return presetList.find((p) => p.id === selectedId) ?? null;
  }, [presetList, selectedId]);

  const previewPreset = activePreset ?? presetList[0] ?? RX7800XT_OPTIMIZED_PRESETS.qwen4_35b_k5v4_262k;
  const isWin11 = osProfile === 'windows_11_wddm';

  const generatedCliCommand = useMemo(() => {
    const flags = getPresetLaunchArgs(previewPreset.id, {
      osProfile,
      ...(selectedPaths.mixPath ? { mixPath: selectedPaths.mixPath } : {}),
      ...(selectedPaths.modelPath ? { modelPath: selectedPaths.modelPath } : {}),
      ...(selectedPaths.plePath ? { plePath: selectedPaths.plePath } : {}),
    });

    const finalFlags = [...flags];
    if (selectedPaths.drafterPath) {
      finalFlags.push('--drafter-path', selectedPaths.drafterPath);
    }

    const envPrefix = isWin11
      ? '$env:STRATA_KV_FP8="0"; $env:STRATA_NO_ARENA_THP="1"; strata '
      : 'STRATA_KV_FP8=0 STRATA_NO_ARENA_THP=1 strata ';
    return `${envPrefix}${finalFlags.join(' ')}`;
  }, [previewPreset.id, osProfile, isWin11, selectedPaths]);

  const handleToggleGuide = useCallback(() => {
    setGuideOpen((prev) => !prev);
  }, []);

  const handleToggleStep = useCallback((step: number) => {
    setCompletedSteps((prev) => ({ ...prev, [step]: !prev[step] }));
  }, []);

  const handleDiscoverModels = useCallback(async () => {
    const presetParam = encodeURIComponent(previewPreset.id);
    setDiscoveringModels(true);
    setToast(null);
    try {
      const resp = await api.get<Rx7800XtLinuxModelsApiResponse>(
        `/api/rx7800xt/linux-models?preset=${presetParam}`,
      );
      if (!mountedRef.current) return;

      const list = Array.isArray(resp?.models)
        ? resp.models
        : Array.isArray(resp?.items)
          ? resp.items
          : [];

      setDiscoveredModels(list);

      if (list.length > 0) {
        const first = list[0];
        const firstKey = getEntryKey(first, 0);
        const firstPaths = extractEntryPaths(first);
        setSelectedModelKey(firstKey);
        setSelectedPaths(firstPaths);
        setCompletedSteps((prev) => ({ ...prev, 1: true }));
        setToast({
          kind: 'success',
          message: `モデルを ${list.length} 件検出しました（選択中: ${getEntryLabel(first, 0)}）。`,
        });
      } else if (resp?.paths && typeof resp.paths === 'object') {
        const fallbackPaths = extractEntryPaths({ paths: resp.paths });
        setSelectedModelKey('');
        setSelectedPaths(fallbackPaths);
        if (hasAnyPath(fallbackPaths)) {
          setCompletedSteps((prev) => ({ ...prev, 1: true }));
          setToast({
            kind: 'success',
            message: '推奨モデルパスを自動入力しました。',
          });
        } else {
          setToast({
            kind: 'error',
            message: '対応モデルが見つかりませんでした。「フォルダ追加...」で配置先を指定してください。',
          });
        }
      } else {
        setSelectedModelKey('');
        setSelectedPaths({});
        setToast({
          kind: 'error',
          message: `プリセット「${previewPreset.labelJa}」向けのモデルが見つかりませんでした。`,
        });
      }
    } catch (e) {
      if (!mountedRef.current) return;
      const msg = e instanceof Error ? e.message : String(e);
      setToast({
        kind: 'error',
        message: `モデル自動検出に失敗しました（API未接続またはエラー）: ${msg}`,
      });
    } finally {
      if (mountedRef.current) setDiscoveringModels(false);
    }
  }, [previewPreset.id, previewPreset.labelJa]);

  const handleAddModelFolder = useCallback(async () => {
    if (addingFolder) return;
    setAddingFolder(true);
    setToast(null);
    try {
      const picked = await api.post<Rx7800XtPickPathResponse>(
        '/api/rx7800xt/gui-actions/pick-folder',
        { title: 'モデルフォルダを選択' },
      );
      if (!mountedRef.current) return;

      const folderPath = extractPickedPath(picked);
      if (isCancelledPick(picked) || !folderPath) {
        setToast({
          kind: 'success',
          message: 'フォルダ選択をキャンセルしました。',
        });
        return;
      }

      const registerResp = await api.post<Rx7800XtModelDirsResponse>(
        '/api/rx7800xt/zero-cli/model-dirs',
        { dir: folderPath, path: folderPath },
      );
      if (!mountedRef.current) return;

      if (registerResp?.ok === false) {
        setToast({
          kind: 'error',
          message:
            registerResp.messageJa ||
            registerResp.message ||
            registerResp.error ||
            'モデルフォルダの登録に失敗しました。',
        });
        return;
      }

      await handleDiscoverModels();
    } catch (e) {
      if (!mountedRef.current) return;
      const msg = e instanceof Error ? e.message : String(e);
      setToast({
        kind: 'error',
        message: `フォルダ追加に失敗しました: ${msg}`,
      });
    } finally {
      if (mountedRef.current) setAddingFolder(false);
    }
  }, [addingFolder, handleDiscoverModels]);

  const handlePickFileForField = useCallback(async (spec: PathFieldSpec) => {
    if (pickingField !== null) return;
    setPickingField(spec.key);
    setToast(null);
    try {
      const picked = await api.post<Rx7800XtPickPathResponse>(
        '/api/rx7800xt/gui-actions/pick-file',
        {
          kind: spec.kind,
          title: spec.dialogTitle,
          extensions: spec.extensions,
        },
      );
      if (!mountedRef.current) return;

      const filePath = extractPickedPath(picked);
      if (isCancelledPick(picked) || !filePath) {
        setToast({
          kind: 'success',
          message: `${spec.label} のファイル選択をキャンセルしました。`,
        });
        return;
      }

      setSelectedPaths((prev) => ({
        ...prev,
        [spec.key]: filePath,
      }));
      setCompletedSteps((prev) => ({ ...prev, 1: true }));
      setToast({
        kind: 'success',
        message: `${spec.label} パスを設定しました: ${getBasename(filePath)}`,
      });
    } catch (e) {
      if (!mountedRef.current) return;
      const msg = e instanceof Error ? e.message : String(e);
      setToast({
        kind: 'error',
        message: `ファイル選択に失敗しました: ${msg}`,
      });
    } finally {
      if (mountedRef.current) setPickingField(null);
    }
  }, [pickingField]);

  const handleManualPathChange = useCallback((key: PathFieldKey, value: string) => {
    setSelectedPaths((prev) => {
      const next: Rx7800XtResolvedModelPaths = { ...prev };
      const trimmed = value.trim();
      if (trimmed) {
        next[key] = trimmed;
      } else {
        delete next[key];
      }
      return next;
    });
  }, []);

  const handleModelSelectionChange = useCallback(
    (key: string) => {
      setSelectedModelKey(key);
      if (!key) {
        setSelectedPaths({});
        return;
      }
      const idx = discoveredModels.findIndex((entry, i) => getEntryKey(entry, i) === key);
      if (idx >= 0) {
        const resolved = extractEntryPaths(discoveredModels[idx]);
        setSelectedPaths(resolved);
        if (hasAnyPath(resolved)) {
          setCompletedSteps((prev) => ({ ...prev, 1: true }));
        }
      }
    },
    [discoveredModels],
  );

  const handleRunGuiJobNow = useCallback(async () => {
    if (startingGuiJob) return;
    setStartingGuiJob(true);
    setToast(null);
    try {
      const pathsPayload = hasAnyPath(selectedPaths) ? { ...selectedPaths } : undefined;
      const resp = await api.post<Rx7800XtJobStartResponse>('/api/rx7800xt/jobs/start', {
        jobType: 'launch_preset',
        presetId: previewPreset.id,
        osProfile,
        ...(pathsPayload ? { paths: pathsPayload } : {}),
        command: generatedCliCommand,
        labelJa: previewPreset.labelJa,
      });
      if (!mountedRef.current) return;

      if (resp?.ok === false) {
        setToast({
          kind: 'error',
          message:
            resp.messageJa ||
            resp.message ||
            resp.error ||
            'GUIジョブの開始に失敗しました。',
        });
        return;
      }

      const jobId =
        (typeof resp?.jobId === 'string' && resp.jobId.trim()) ||
        (typeof resp?.id === 'string' && resp.id.trim()) ||
        '';
      const idSuffix = jobId ? `（Job ID: ${jobId}）` : '';
      setCompletedSteps((prev) => ({ ...prev, 3: true }));
      setToast({
        kind: 'success',
        message:
          resp?.messageJa ||
          resp?.message ||
          `「${previewPreset.labelJa}」をGUIバックグラウンドジョブで開始しました${idSuffix}。`,
      });
    } catch (e) {
      if (!mountedRef.current) return;
      const msg = e instanceof Error ? e.message : String(e);
      setToast({
        kind: 'error',
        message: `GUIジョブの開始に失敗しました: ${msg}`,
      });
    } finally {
      if (mountedRef.current) setStartingGuiJob(false);
    }
  }, [generatedCliCommand, osProfile, previewPreset.id, previewPreset.labelJa, selectedPaths, startingGuiJob]);

  const handleCopyCli = useCallback(async () => {
    setCliPreviewOpen(true);
    try {
      if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(generatedCliCommand);
      }
      if (mountedRef.current) {
        setCopiedCli(true);
        setToast({
          kind: 'success',
          message: `CLIコマンドをコピーしました（${previewPreset.labelJa} / ${isWin11 ? 'Windows 11' : 'Ubuntu Linux'}）`,
        });
        window.setTimeout(() => {
          if (mountedRef.current) setCopiedCli(false);
        }, 2000);
      }
    } catch {
      if (mountedRef.current) {
        setToast({
          kind: 'error',
          message: 'クリップボードへのコピーに失敗しました。下のコマンドを手動でコピーしてください。',
        });
      }
    }
  }, [generatedCliCommand, isWin11, previewPreset.labelJa]);

  const applyPresetInternal = useCallback(
    async (preset: Rx7800XtOptimizedPreset, reload: boolean) => {
      const nextConfig = applyOptimizedPreset(
        { ...(effectiveConfig ?? {}), osProfile },
        preset.id,
      );
      setToast(null);
      setApplyingId(preset.id);
      if (reload) setReloadingNow(true);

      const pathsPayload = hasAnyPath(selectedPaths) ? { ...selectedPaths } : undefined;

      try {
        if (onApplyPreset) {
          await onApplyPreset(nextConfig, preset);
        }

        let reloaded = false;
        let reloadNote: string | null = null;

        if (isApiMode) {
          const resp = await api.post<Rx7800XtOptimizedPresetApplyResponse>(
            '/api/rx7800xt/optimized-presets/apply',
            {
              presetId: preset.id,
              osProfile,
              ...(pathsPayload ? { paths: pathsPayload } : {}),
              config: nextConfig,
              currentConfig: nextConfig,
              reload,
            },
          );
          const nextApiCfg = resp?.effectiveConfig ?? resp?.config;
          if (mountedRef.current && nextApiCfg && typeof nextApiCfg === 'object') {
            setApiConfig(nextApiCfg);
          }
          if (mountedRef.current) {
            setApiActivePresetId(
              typeof resp?.activePresetId === 'string' && resp.activePresetId.trim()
                ? resp.activePresetId.trim()
                : preset.id,
            );
          }
          reloaded = Boolean(resp?.reloaded);
          reloadNote = typeof resp?.reloadNote === 'string' && resp.reloadNote.trim() ? resp.reloadNote.trim() : null;
        }

        if (mountedRef.current) {
          setLastAppliedId(preset.id);
          setCompletedSteps((prev) => {
            const next: Record<number, boolean> = { ...prev, 2: true };
            if (reload) next[3] = true;
            return next;
          });
          onApplied?.(preset.id, nextConfig);

          const modelSuffix = pathsPayload ? '・モデルパス自動反映' : '';
          const reloadSuffix = reload
            ? reloaded
              ? '。エンジンをリロードしました。'
              : reloadNote
                ? `。リロード通知: ${reloadNote}`
                : '。リロード要求を送信しました。'
            : '。再ロードすると反映されます。';

          setToast({
            kind: 'success',
            message: `「${preset.labelJa}」を適用しました（KV: ${preset.kvFormat}, Vision: ${preset.visionMode ?? 'cpu'}, VRAM予約: ${nextConfig.vramReserveMib} MiB${modelSuffix}）${reloadSuffix}`,
          });
        }
      } catch (e) {
        if (mountedRef.current) {
          const msg = e instanceof Error ? e.message : String(e);
          setToast({
            kind: 'error',
            message: reload
              ? `適用・リロードに失敗しました: ${msg}`
              : `プリセット適用に失敗しました: ${msg}`,
          });
        }
      } finally {
        if (mountedRef.current) {
          setApplyingId(null);
          setReloadingNow(false);
        }
      }
    },
    [effectiveConfig, isApiMode, onApplied, onApplyPreset, osProfile, selectedPaths],
  );

  const handleSelectPreset = useCallback(
    (preset: Rx7800XtOptimizedPreset) => applyPresetInternal(preset, false),
    [applyPresetInternal],
  );

  const handleApplyAndReload = useCallback(
    () => applyPresetInternal(previewPreset, true),
    [applyPresetInternal, previewPreset],
  );

  const completedCount = Object.values(completedSteps).filter(Boolean).length;

  return (
    <section
      className={className}
      style={CONTAINER_STYLE}
      aria-label="RX 7800 XT 最適化プリセット"
      data-testid="rx7800xt-mix-desktop-bar"
    >
      <div style={HEADER_ROW_STYLE}>
        <div style={TITLE_STYLE}>
          <span>RX 7800 XT 最適化プリセット</span>
          <span style={BADGE_STYLE}>
            {isWin11 ? 'Windows 11 / 1280 MiB 予約' : 'Ubuntu Linux / 512 MiB 予約'}
          </span>
          {loadingList ? <span style={{ fontSize: 10, color: 'var(--st-ink-muted, #64748b)' }}>読込中…</span> : null}
        </div>
        <div style={CONTROLS_ROW_STYLE}>
          <button
            type="button"
            style={PRIMARY_BUTTON_STYLE}
            disabled={applyingId !== null}
            onClick={() => void handleApplyAndReload()}
            data-testid="rx7800xt-apply-and-reload-btn"
          >
            {reloadingNow ? '適用・リロード中…' : '適用してリロード'}
          </button>
          <button
            type="button"
            style={BUTTON_STYLE}
            aria-expanded={guideOpen}
            aria-controls={guidePanelId}
            onClick={handleToggleGuide}
            data-testid="rx7800xt-quick-guide-toggle"
          >
            {guideOpen ? 'クイック手順を閉じる ▲' : `クイック手順（${completedCount}/3） ▼`}
          </button>
        </div>
      </div>

      {!isWin11 ? <Rx7800XtLinuxPreflightCard /> : null}

      <div style={MODEL_BAR_STYLE} data-testid="rx7800xt-linux-model-bar">
        <button
          type="button"
          style={BUTTON_STYLE}
          disabled={discoveringModels || addingFolder}
          onClick={() => void handleDiscoverModels()}
          data-testid="rx7800xt-discover-models-btn"
        >
          {discoveringModels ? '検出中…' : 'モデル自動検出'}
        </button>

        <button
          type="button"
          style={BUTTON_STYLE}
          disabled={addingFolder || discoveringModels}
          onClick={() => void handleAddModelFolder()}
          data-testid="rx7800xt-add-model-folder-btn"
        >
          {addingFolder ? '追加中…' : 'フォルダ追加...'}
        </button>

        <select
          id={modelSelectId}
          aria-label="検出されたモデルを選択"
          style={MODEL_SELECT_STYLE}
          value={selectedModelKey}
          onChange={(e) => handleModelSelectionChange(e.target.value)}
          disabled={discoveredModels.length === 0}
          data-testid="rx7800xt-model-selector"
        >
          {discoveredModels.length === 0 ? (
            <option value="">「モデル自動検出」で --model / --ple / --drafter を取得</option>
          ) : (
            discoveredModels.map((entry, idx) => {
              const key = getEntryKey(entry, idx);
              return (
                <option key={key} value={key}>
                  {getEntryLabel(entry, idx)}
                </option>
              );
            })
          )}
        </select>

        <button
          type="button"
          style={MINI_BUTTON_STYLE}
          aria-expanded={pathsOpen}
          aria-controls={pathsPanelId}
          onClick={() => setPathsOpen((v) => !v)}
          data-testid="rx7800xt-model-paths-toggle"
        >
          {pathsOpen ? 'パス指定を閉じる ▲' : '個別ファイル指定 ▼'}
        </button>

        {hasAnyPath(selectedPaths) ? (
          <div style={SPEC_ROW_STYLE} data-testid="rx7800xt-selected-paths-badges">
            {selectedPaths.mixPath || selectedPaths.modelPath ? (
              <span style={MODEL_BADGE_STYLE}>--model ✓</span>
            ) : null}
            {selectedPaths.plePath ? <span style={MODEL_BADGE_STYLE}>--ple ✓</span> : null}
            {selectedPaths.drafterPath ? <span style={MODEL_BADGE_STYLE}>--drafter ✓</span> : null}
          </div>
        ) : null}
      </div>

      {pathsOpen ? (
        <div
          id={pathsPanelId}
          style={PATHS_PANEL_STYLE}
          data-testid="rx7800xt-model-paths-panel"
        >
          {PATH_FIELD_SPECS.map((spec) => {
            const value = selectedPaths[spec.key] ?? '';
            const isPicking = pickingField === spec.key;
            return (
              <div key={spec.key} style={PATH_ROW_STYLE}>
                <label htmlFor={`${pathsPanelId}-${spec.key}`} style={PATH_LABEL_STYLE}>
                  {spec.label}
                </label>
                <input
                  id={`${pathsPanelId}-${spec.key}`}
                  type="text"
                  style={PATH_INPUT_STYLE}
                  value={value}
                  placeholder={spec.placeholder}
                  onChange={(e) => handleManualPathChange(spec.key, e.target.value)}
                  data-testid={`rx7800xt-path-input-${spec.kind}`}
                />
                <button
                  type="button"
                  style={MINI_BUTTON_STYLE}
                  disabled={pickingField !== null}
                  onClick={() => void handlePickFileForField(spec)}
                  data-testid={`rx7800xt-pick-file-${spec.kind}-btn`}
                >
                  {isPicking ? '選択中…' : 'ファイル選択...'}
                </button>
                {value ? (
                  <button
                    type="button"
                    style={MINI_BUTTON_STYLE}
                    aria-label={`${spec.label} パスをクリア`}
                    onClick={() => handleManualPathChange(spec.key, '')}
                    data-testid={`rx7800xt-clear-path-${spec.kind}-btn`}
                  >
                    ×
                  </button>
                ) : null}
              </div>
            );
          })}
        </div>
      ) : null}

      <div style={PRESET_GRID_STYLE} role="group" aria-label="最適化プリセット選択">
        {presetList.map((preset) => {
          const isActive = preset.id === selectedId;
          const isApplying = applyingId === preset.id;
          const ctxLabel = formatCtxLabel(preset.maxContext);
          return (
            <button
              key={preset.id}
              type="button"
              style={isActive ? CARD_ACTIVE_STYLE : CARD_BASE_STYLE}
              aria-pressed={isActive}
              aria-busy={isApplying}
              disabled={applyingId !== null}
              title={preset.descriptionJa}
              onClick={() => void handleSelectPreset(preset)}
              data-testid={`rx7800xt-preset-${preset.id}`}
            >
              <span style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap', fontWeight: 600, fontSize: 11.5 }}>
                <span>{preset.labelJa}</span>
                {isActive ? <span style={BADGE_STYLE}>適用中</span> : null}
                {isApplying ? <span style={BADGE_STYLE}>{reloadingNow ? '再ロード中…' : '適用中…'}</span> : null}
                {!isActive && preset.badgeJa ? <span style={MODEL_BADGE_STYLE}>{preset.badgeJa}</span> : null}
              </span>
              <span style={SPEC_ROW_STYLE}>
                <span>KV: {preset.kvFormat}</span>
                <span>・</span>
                <span>Ctx: {ctxLabel}</span>
                <span>・</span>
                <span>PLE: {preset.pleIo}</span>
                <span>・</span>
                <span>Draft: {preset.drafter}</span>
                {preset.visionMode ? (
                  <>
                    <span>・</span>
                    <span>Vision: {preset.visionMode}</span>
                  </>
                ) : null}
              </span>
              <span style={{ fontSize: 10.5, color: 'var(--st-ink-muted, #64748b)' }}>
                {preset.recommendedForJa}
              </span>
            </button>
          );
        })}
      </div>

      <div style={PREVIEW_ROW_STYLE}>
        {activePreset ? (
          <div style={{ fontSize: 10.5, color: 'var(--st-ink-muted, #64748b)', flex: 1, minWidth: 200 }} data-testid="rx7800xt-active-preset-summary">
            適用中: <strong>{activePreset.labelJa}</strong> — {activePreset.descriptionJa}
          </div>
        ) : (
          <div style={{ fontSize: 10.5, color: 'var(--st-ink-muted, #64748b)', flex: 1, minWidth: 200 }}>
            VRAM予約: <strong>{isWin11 ? '1280 MiB (Windows 11)' : '512 MiB (Ubuntu Linux)'}</strong> / Vision: <strong>cpu (0.00 GiB VRAM)</strong>
          </div>
        )}
        <div style={CONTROLS_ROW_STYLE}>
          <button
            type="button"
            style={PRIMARY_BUTTON_STYLE}
            disabled={startingGuiJob}
            onClick={() => void handleRunGuiJobNow()}
            data-testid="rx7800xt-run-gui-job-btn"
          >
            {startingGuiJob ? '実行中…' : 'GUIで今すぐ実行'}
          </button>
          <button
            type="button"
            style={MINI_BUTTON_STYLE}
            aria-expanded={cliPreviewOpen}
            aria-controls={cliPreviewId}
            onClick={() => setCliPreviewOpen((v) => !v)}
            data-testid="rx7800xt-cli-preview-toggle"
          >
            {cliPreviewOpen ? 'CLI詳細を隠す ▲' : 'CLI詳細（任意） ▼'}
          </button>
        </div>
      </div>

      {cliPreviewOpen ? (
        <div id={cliPreviewId} style={CLI_DRAWER_STYLE} data-testid="rx7800xt-cli-drawer">
          <div style={PREVIEW_ROW_STYLE}>
            <span style={{ fontSize: 10, color: 'var(--st-ink-muted, #64748b)' }}>
              通常は「GUIで今すぐ実行」をお使いください。CLIコマンドは任意です。
            </span>
            <button
              type="button"
              style={MINI_BUTTON_STYLE}
              onClick={() => void handleCopyCli()}
              data-testid="rx7800xt-copy-cli-btn"
            >
              {copiedCli ? 'コピー済み ✓' : 'CLIコマンドをコピー'}
            </button>
          </div>
          <pre style={CLI_PREVIEW_STYLE} data-testid="rx7800xt-cli-preview">
            <code>{generatedCliCommand}</code>
          </pre>
        </div>
      ) : null}

      {toast ? (
        <div
          role={toast.kind === 'error' ? 'alert' : 'status'}
          aria-live={toast.kind === 'error' ? 'assertive' : 'polite'}
          style={toast.kind === 'error' ? TOAST_ERROR_STYLE : TOAST_SUCCESS_STYLE}
          data-testid={`rx7800xt-toast-${toast.kind}`}
        >
          {toast.message}
        </div>
      ) : null}

      {guideOpen ? (
        <div id={guidePanelId} style={GUIDE_PANEL_STYLE} data-testid="rx7800xt-quick-guide-drawer">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontWeight: 600, fontSize: 11.5 }}>
            <span>クイック手順（3ステップ）</span>
            <span style={BADGE_STYLE}>{completedCount} / 3 完了</span>
          </div>
          <ol style={STEP_LIST_STYLE}>
            {QUICK_STEPS_JA.map((item) => {
              const done = Boolean(completedSteps[item.step]);
              return (
                <li key={item.step}>
                  <button
                    type="button"
                    style={STEP_ITEM_BTN_STYLE}
                    aria-pressed={done}
                    onClick={() => handleToggleStep(item.step)}
                    data-testid={`rx7800xt-step-${item.step}`}
                  >
                    <span style={done ? CHECKBOX_DONE_STYLE : CHECKBOX_STYLE} aria-hidden="true">
                      {done ? '✓' : item.step}
                    </span>
                    <span style={{ textDecoration: done ? 'line-through' : 'none', opacity: done ? 0.78 : 1 }}>
                      <strong>{item.step}. {item.title}:</strong> {item.detail}
                    </span>
                  </button>
                </li>
              );
            })}
          </ol>
          <div style={{ fontSize: 10.5, color: 'var(--st-ink-muted, #64748b)' }}>
            ヒント: Linux では <code>STRATA_KV_FP8=0</code>・<code>--vision-mode cpu</code>・VRAM予約 <code>512 MiB</code> が全プリセットで自動維持されます。262K 常用では <code>int8</code> ではなく <code>k5v4</code>（または <code>k8v4</code>）を使うとホット Expert キャッシュを確保できます。
          </div>
        </div>
      ) : null}
    </section>
  );
});

export default Rx7800XtMixDesktopBar;
