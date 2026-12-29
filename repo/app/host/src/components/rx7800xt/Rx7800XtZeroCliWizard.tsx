import {
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
} from 'react';
import { Btn, Panel, PanelHead, Pill } from '../ui';
import { guiFailureText } from '../../lib/plain-errors';

export type WizardStep = 1 | 2 | 3;

export interface ZeroCliSettingsResponse {
  onboardingCompleted?: boolean;
  autostartEnabled?: boolean;
  modelDirs?: readonly string[];
  selectedPresetId?: string | null;
  selectedModelPath?: string | null;
  updatedAt?: string | null;
}

export interface LinuxPreflightResponse {
  ok?: boolean;
  status?: string;
  platform?: string;
  rocmVersion?: string | null;
  gpuName?: string | null;
  gfxTarget?: string | null;
  vramTotalGib?: number | null;
  vramTotalMib?: number | null;
  ttmPinnedCapGib?: number | null;
  ttmPinnedPct?: number | null;
  ttmNeedsFix?: boolean | null;
  ttm?: {
    pinnedCapGib?: number | null;
    pinnedPct?: number | null;
    totalRamGib?: number | null;
    needsFix?: boolean | null;
  } | null;
  kvFp8Disabled?: boolean | null;
  env?: {
    STRATA_KV_FP8?: string;
    [key: string]: string | undefined;
  } | null;
  cpuVisionVramGib?: number | null;
  recommendationsJa?: readonly string[];
  checkedAt?: string | null;
}

export interface LinuxModelEntry {
  id?: string | null;
  name?: string | null;
  path?: string | null;
  filePath?: string | null;
  sizeGib?: number | null;
  sizeBytes?: number | null;
  format?: string | null;
  recommendedPresetId?: string | null;
  recommendedPresetLabel?: string | null;
  fitStatus?: string | null;
}

export interface LinuxModelsResponse {
  ok?: boolean;
  models?: readonly LinuxModelEntry[];
  items?: readonly LinuxModelEntry[];
  modelDirs?: readonly string[];
  scannedDirs?: readonly string[];
  checkedAt?: string | null;
}

export interface GuiActionResponse {
  ok?: boolean;
  cancelled?: boolean;
  message?: string | null;
  error?: string | null;
  path?: string | null;
  dir?: string | null;
  folder?: string | null;
  selectedPath?: string | null;
  enabled?: boolean | null;
  ttmPinnedPct?: number | null;
  ttmPinnedCapGib?: number | null;
}

export interface ApplyPresetResponse {
  ok?: boolean;
  activePresetId?: string | null;
  reloaded?: boolean;
  reloadNote?: string | null;
  message?: string | null;
  error?: string | null;
}

export interface Rx7800XtZeroCliWizardProps {
  /** Force the wizard to stay open even if onboardingCompleted is already true. */
  forceOpen?: boolean;
  /** Default step when opened (1-3). */
  initialStep?: WizardStep;
  /** Called after optimization preset is applied or onboarding completes. */
  onApplied?: () => void;
  /** Called when the wizard is minimized or dismissed. */
  onMinimize?: () => void;
  /** Optional override endpoints for integration/testing. */
  settingsEndpoint?: string;
  preflightEndpoint?: string;
  modelsEndpoint?: string;
  modelDirsEndpoint?: string;
  fixTtmEndpoint?: string;
  pickFolderEndpoint?: string;
  applyPresetEndpoint?: string;
  autostartEndpoint?: string;
  className?: string;
}

const DEFAULT_ENDPOINTS = {
  settings: '/api/rx7800xt/zero-cli/settings',
  preflight: '/api/rx7800xt/linux-preflight',
  models: '/api/rx7800xt/linux-models',
  modelDirs: '/api/rx7800xt/zero-cli/model-dirs',
  fixTtm: '/api/rx7800xt/gui-actions/fix-ttm',
  pickFolder: '/api/rx7800xt/gui-actions/pick-folder',
  applyPreset: '/api/rx7800xt/optimized-presets/apply',
  autostart: '/api/rx7800xt/gui-actions/autostart',
} as const;

const WRAPPER_STYLE: CSSProperties = {
  display: 'flex',
  flexDirection: 'column',
  gap: 10,
};

const MINIMIZED_BAR_STYLE: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'space-between',
  gap: 8,
  flexWrap: 'wrap',
  padding: '8px 10px',
  borderRadius: 'var(--st-r-sm, 8px)',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.28))',
  background: 'var(--st-surface-muted, rgba(15, 23, 42, 0.05))',
  fontSize: 11,
};

const STEPPER_ROW_STYLE: CSSProperties = {
  display: 'grid',
  gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
  gap: 6,
};

const STEP_CHIP_BASE_STYLE: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  gap: 6,
  padding: '6px 8px',
  borderRadius: 'var(--st-r-sm, 8px)',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.28))',
  background: 'transparent',
  color: 'var(--st-ink-muted, #64748b)',
  fontSize: 10.5,
  fontWeight: 500,
  cursor: 'pointer',
  textAlign: 'left',
  appearance: 'none',
};

const STEP_CHIP_ACTIVE_STYLE: CSSProperties = {
  ...STEP_CHIP_BASE_STYLE,
  borderColor: 'var(--st-accent, #059669)',
  background: 'var(--st-accent-soft, rgba(16, 185, 129, 0.12))',
  color: 'var(--st-ink, inherit)',
  fontWeight: 600,
};

const STEP_CHIP_DONE_STYLE: CSSProperties = {
  ...STEP_CHIP_BASE_STYLE,
  borderColor: 'rgba(16, 185, 129, 0.35)',
  color: 'var(--st-accent, #059669)',
  fontWeight: 600,
};

const STEP_NUM_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  justifyContent: 'center',
  width: 18,
  height: 18,
  borderRadius: 'var(--st-r-pill, 9999px)',
  background: 'rgba(148, 163, 184, 0.2)',
  fontSize: 10,
  fontWeight: 700,
  flexShrink: 0,
};

const STEP_BODY_STYLE: CSSProperties = {
  display: 'flex',
  flexDirection: 'column',
  gap: 10,
  paddingTop: 4,
};

const INFO_BOX_STYLE: CSSProperties = {
  display: 'flex',
  flexDirection: 'column',
  gap: 6,
  padding: '8px 10px',
  borderRadius: 'var(--st-r-sm, 8px)',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.24))',
  background: 'var(--st-surface-muted, rgba(15, 23, 42, 0.04))',
  fontSize: 11,
  lineHeight: 1.5,
};

const ROW_WRAP_STYLE: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  gap: 8,
  flexWrap: 'wrap',
};

const SPACE_BETWEEN_ROW_STYLE: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'space-between',
  gap: 8,
  flexWrap: 'wrap',
};

const MODEL_LIST_STYLE: CSSProperties = {
  display: 'flex',
  flexDirection: 'column',
  gap: 6,
};

const MODEL_ITEM_BASE_STYLE: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'space-between',
  gap: 8,
  padding: '8px 10px',
  borderRadius: 'var(--st-r-sm, 8px)',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.26))',
  background: 'transparent',
  cursor: 'pointer',
  textAlign: 'left',
  width: '100%',
  appearance: 'none',
  color: 'var(--st-ink, inherit)',
  fontSize: 11,
};

const MODEL_ITEM_SELECTED_STYLE: CSSProperties = {
  ...MODEL_ITEM_BASE_STYLE,
  borderColor: 'var(--st-accent, #059669)',
  background: 'var(--st-accent-soft, rgba(16, 185, 129, 0.10))',
};

const CHECKBOX_LABEL_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  gap: 8,
  fontSize: 11.5,
  fontWeight: 500,
  cursor: 'pointer',
  userSelect: 'none',
};

const NOTICE_STYLE: CSSProperties = {
  margin: 0,
  fontSize: 11,
  color: 'var(--st-accent, #059669)',
  lineHeight: 1.45,
};

const ERROR_STYLE: CSSProperties = {
  margin: 0,
  fontSize: 11,
  color: '#b91c1c',
  lineHeight: 1.45,
};

const MUTED_TEXT_STYLE: CSSProperties = {
  margin: 0,
  fontSize: 11,
  color: 'var(--st-ink-muted, #64748b)',
  lineHeight: 1.5,
};

const NAV_FOOTER_STYLE: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'space-between',
  gap: 8,
  flexWrap: 'wrap',
  paddingTop: 6,
  borderTop: '1px solid var(--st-border, rgba(148, 163, 184, 0.2))',
};

const STEP_META: readonly { step: WizardStep; shortTitle: string }[] = [
  { step: 1, shortTitle: '環境チェック' },
  { step: 2, shortTitle: 'モデル選択' },
  { step: 3, shortTitle: '最適化適用' },
];

function isFiniteNumber(val: unknown): val is number {
  return typeof val === 'number' && Number.isFinite(val);
}

function getBaseUrl(): string {
  const host = (globalThis as { __STRATA_HOST__?: string }).__STRATA_HOST__;
  return typeof host === 'string' ? host : '';
}

async function fetchJson<T>(
  url: string,
  options?: {
    method?: 'GET' | 'POST';
    body?: unknown;
    signal?: AbortSignal;
  },
): Promise<T> {
  const method = options?.method ?? 'GET';
  const hasBody = options?.body !== undefined;
  const response = await fetch(`${getBaseUrl()}${url}`, {
    method,
    signal: options?.signal,
    headers: hasBody ? { 'content-type': 'application/json' } : undefined,
    body: hasBody ? JSON.stringify(options?.body) : undefined,
  });

  const text = await response.text();
  let parsed: unknown = null;
  let parseFailed = false;
  if (text.trim().length > 0) {
    try {
      parsed = JSON.parse(text) as unknown;
    } catch {
      parseFailed = true;
    }
  }

  if (!response.ok) {
    let message = `通信エラーが発生しました (${response.status})`;
    if (!parseFailed && parsed && typeof parsed === 'object') {
      const record = parsed as { error?: unknown; message?: unknown };
      if (typeof record.error === 'string' && record.error.trim().length > 0) {
        message = record.error.trim();
      } else if (typeof record.message === 'string' && record.message.trim().length > 0) {
        message = record.message.trim();
      }
    }
    throw new Error(message);
  }

  if (parseFailed) {
    throw new Error('サーバーからの応答を読み取れませんでした。');
  }

  return (parsed ?? {}) as T;
}

function getModelPath(entry: LinuxModelEntry, index: number): string {
  if (typeof entry.path === 'string' && entry.path.trim().length > 0) {
    return entry.path.trim();
  }
  if (typeof entry.filePath === 'string' && entry.filePath.trim().length > 0) {
    return entry.filePath.trim();
  }
  if (typeof entry.id === 'string' && entry.id.trim().length > 0) {
    return entry.id.trim();
  }
  return `model-${index}`;
}

function getModelDisplayName(entry: LinuxModelEntry, index: number): string {
  if (typeof entry.name === 'string' && entry.name.trim().length > 0) {
    return entry.name.trim();
  }
  const path = getModelPath(entry, index);
  const segments = path.split('/').filter((s) => s.length > 0);
  return segments[segments.length - 1] ?? path;
}

function formatModelSize(entry: LinuxModelEntry): string | null {
  if (isFiniteNumber(entry.sizeGib) && entry.sizeGib >= 0) {
    return `${entry.sizeGib.toFixed(1)} GiB`;
  }
  if (isFiniteNumber(entry.sizeBytes) && entry.sizeBytes >= 0) {
    const gib = entry.sizeBytes / (1024 * 1024 * 1024);
    return `${gib.toFixed(1)} GiB`;
  }
  return null;
}

function extractPickedFolder(resp: GuiActionResponse): string | null {
  const candidates = [resp.path, resp.dir, resp.folder, resp.selectedPath];
  for (const item of candidates) {
    if (typeof item === 'string' && item.trim().length > 0) {
      return item.trim();
    }
  }
  return null;
}

export const Rx7800XtZeroCliWizard = memo(function Rx7800XtZeroCliWizard({
  forceOpen = false,
  initialStep = 1,
  onApplied,
  onMinimize,
  settingsEndpoint = DEFAULT_ENDPOINTS.settings,
  preflightEndpoint = DEFAULT_ENDPOINTS.preflight,
  modelsEndpoint = DEFAULT_ENDPOINTS.models,
  modelDirsEndpoint = DEFAULT_ENDPOINTS.modelDirs,
  fixTtmEndpoint = DEFAULT_ENDPOINTS.fixTtm,
  pickFolderEndpoint = DEFAULT_ENDPOINTS.pickFolder,
  applyPresetEndpoint = DEFAULT_ENDPOINTS.applyPreset,
  autostartEndpoint = DEFAULT_ENDPOINTS.autostart,
  className,
}: Rx7800XtZeroCliWizardProps) {
  const mountedRef = useRef(true);
  const [settingsLoaded, setSettingsLoaded] = useState(false);
  const [onboardingCompleted, setOnboardingCompleted] = useState(false);
  const [settingsError, setSettingsError] = useState('');
  const [minimized, setMinimized] = useState(false);
  const [reopened, setReopened] = useState(false);
  const [step, setStep] = useState<WizardStep>(initialStep);

  const [preflight, setPreflight] = useState<LinuxPreflightResponse | null>(null);
  const [preflightLoading, setPreflightLoading] = useState(false);
  const [preflightError, setPreflightError] = useState('');

  const [modelsData, setModelsData] = useState<LinuxModelsResponse | null>(null);
  const [modelsLoading, setModelsLoading] = useState(false);
  const [modelsError, setModelsError] = useState('');
  const [selectedModelKey, setSelectedModelKey] = useState('');

  const [autostartChecked, setAutostartChecked] = useState(false);
  const [busyAction, setBusyAction] = useState(false);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [appliedDone, setAppliedDone] = useState(false);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // Load Zero-CLI onboarding settings on mount and on retry, with a plain-language recovery alert.
  const loadSettings = useCallback(
    async (signal?: AbortSignal) => {
      try {
        const data = await fetchJson<ZeroCliSettingsResponse>(settingsEndpoint, { signal });
        if (!mountedRef.current || signal?.aborted) return;
        const completed = data.onboardingCompleted === true;
        setOnboardingCompleted(completed);
        if (data.autostartEnabled === true) {
          setAutostartChecked(true);
        }
        if (completed && !forceOpen) {
          setMinimized(true);
        } else {
          setMinimized(false);
        }
        setSettingsError('');
      } catch (err) {
        if (!mountedRef.current || signal?.aborted) return;
        // If settings API is temporarily unreachable, stay minimized unless forceOpen,
        // but show why onboarding is still incomplete and offer a direct retry.
        setOnboardingCompleted(false);
        if (!forceOpen) {
          setMinimized(true);
        }
        setSettingsError(guiFailureText(err, '初期設定の状態を読み込めませんでした。アプリが起動しているか確認してください。'));
      } finally {
        if (mountedRef.current && !signal?.aborted) {
          setSettingsLoaded(true);
        }
      }
    },
    [settingsEndpoint, forceOpen],
  );

  useEffect(() => {
    const ac = new AbortController();
    void loadSettings(ac.signal);

    return () => ac.abort();
  }, [loadSettings]);

  const isVisible = forceOpen || reopened || (!minimized && !onboardingCompleted);

  const loadPreflight = useCallback(
    async (signal?: AbortSignal) => {
      setPreflightLoading(true);
      setPreflightError('');
      try {
        const data = await fetchJson<LinuxPreflightResponse>(preflightEndpoint, { signal });
        if (!mountedRef.current || signal?.aborted) return;
        setPreflight(data);
      } catch (err) {
        if (!mountedRef.current || signal?.aborted) return;
        setPreflight(null);
        setPreflightError(guiFailureText(err, '環境チェックに接続できませんでした。アプリが起動しているか確認してください。'));
      } finally {
        if (mountedRef.current && !signal?.aborted) {
          setPreflightLoading(false);
        }
      }
    },
    [preflightEndpoint],
  );

  const loadModels = useCallback(
    async (signal?: AbortSignal) => {
      setModelsLoading(true);
      setModelsError('');
      try {
        const data = await fetchJson<LinuxModelsResponse>(modelsEndpoint, { signal });
        if (!mountedRef.current || signal?.aborted) return;
        setModelsData(data);
        const list = Array.isArray(data.models)
          ? data.models
          : Array.isArray(data.items)
            ? data.items
            : [];
        if (list.length > 0) {
          setSelectedModelKey((prev) => {
            if (prev && list.some((item, idx) => getModelPath(item, idx) === prev)) {
              return prev;
            }
            return getModelPath(list[0], 0);
          });
        }
      } catch (err) {
        if (!mountedRef.current || signal?.aborted) return;
        setModelsData(null);
        setModelsError(guiFailureText(err, 'モデルの検出に失敗しました。再読み込みをお試しください。'));
      } finally {
        if (mountedRef.current && !signal?.aborted) {
          setModelsLoading(false);
        }
      }
    },
    [modelsEndpoint],
  );

  // Trigger step-specific fetches when visible and step changes
  useEffect(() => {
    if (!isVisible) return;
    const ac = new AbortController();
    if (step === 1) {
      void loadPreflight(ac.signal);
    } else if (step === 2) {
      void loadModels(ac.signal);
    }
    return () => ac.abort();
  }, [isVisible, step, loadPreflight, loadModels]);

  const modelList = useMemo<readonly LinuxModelEntry[]>(() => {
    if (!modelsData) return [];
    if (Array.isArray(modelsData.models)) return modelsData.models;
    if (Array.isArray(modelsData.items)) return modelsData.items;
    return [];
  }, [modelsData]);

  const selectedModel = useMemo<LinuxModelEntry | null>(() => {
    if (modelList.length === 0) return null;
    const idx = modelList.findIndex((item, i) => getModelPath(item, i) === selectedModelKey);
    return idx >= 0 ? modelList[idx] : modelList[0];
  }, [modelList, selectedModelKey]);

  const ttmPct = isFiniteNumber(preflight?.ttmPinnedPct)
    ? preflight.ttmPinnedPct
    : isFiniteNumber(preflight?.ttm?.pinnedPct)
      ? preflight.ttm.pinnedPct
      : null;

  const ttmCapGib = isFiniteNumber(preflight?.ttmPinnedCapGib)
    ? preflight.ttmPinnedCapGib
    : isFiniteNumber(preflight?.ttm?.pinnedCapGib)
      ? preflight.ttm.pinnedCapGib
      : null;

  const ttmNeedsFix =
    preflight?.ttmNeedsFix === true ||
    preflight?.ttm?.needsFix === true ||
    (ttmPct !== null && ttmPct < 80);

  const preflightStatusUpper =
    typeof preflight?.status === 'string' ? preflight.status.trim().toUpperCase() : '';
  const preflightReady =
    Boolean(preflight) &&
    !ttmNeedsFix &&
    (preflight?.ok === true || preflightStatusUpper === 'READY' || preflightStatusUpper === 'OK');

  const kvFp8Safe =
    preflight?.kvFp8Disabled === true || preflight?.env?.STRATA_KV_FP8 === '0';

  const handleFixTtm = useCallback(async () => {
    setBusyAction(true);
    setNotice('');
    setError('');
    try {
      const resp = await fetchJson<GuiActionResponse>(fixTtmEndpoint, {
        method: 'POST',
        body: { targetPct: 85 },
      });
      if (!mountedRef.current) return;
      if (resp.cancelled) {
        setNotice('パスワード入力がキャンセルされました。もう一度押すと設定できます。');
        return;
      }
      if (resp.ok === false) {
        setError(guiFailureText(resp.error, 'TTM 85% の自動設定に失敗しました。'));
        return;
      }
      setNotice(
        resp.message ??
          'TTM 85% の設定を完了しました。環境チェックを更新しています…',
      );
      await loadPreflight();
    } catch (err) {
      if (!mountedRef.current) return;
      setError(guiFailureText(err, 'TTM 85% の自動設定に失敗しました。'));
    } finally {
      if (mountedRef.current) setBusyAction(false);
    }
  }, [fixTtmEndpoint, loadPreflight]);

  const handleAddModelFolder = useCallback(async () => {
    setBusyAction(true);
    setNotice('');
    setError('');
    try {
      const picked = await fetchJson<GuiActionResponse>(pickFolderEndpoint, {
        method: 'POST',
        body: { title: 'モデルフォルダを選択' },
      });
      if (!mountedRef.current) return;
      if (picked.cancelled) {
        setNotice('フォルダ選択がキャンセルされました。');
        return;
      }
      const folderPath = extractPickedFolder(picked);
      if (!folderPath) {
        setError('選択されたフォルダのパスを取得できませんでした。');
        return;
      }
      await fetchJson<{ ok?: boolean }>(modelDirsEndpoint, {
        method: 'POST',
        body: { dir: folderPath, path: folderPath },
      });
      if (!mountedRef.current) return;
      setNotice(`フォルダを追加しました: ${folderPath}`);
      await loadModels();
    } catch (err) {
      if (!mountedRef.current) return;
      setError(guiFailureText(err, 'モデルフォルダの追加に失敗しました。'));
    } finally {
      if (mountedRef.current) setBusyAction(false);
    }
  }, [pickFolderEndpoint, modelDirsEndpoint, loadModels]);

  const handleApplyAndFinish = useCallback(async () => {
    setBusyAction(true);
    setNotice('');
    setError('');
    try {
      const presetId =
        (typeof selectedModel?.recommendedPresetId === 'string' &&
          selectedModel.recommendedPresetId.trim().length > 0 &&
          selectedModel.recommendedPresetId.trim()) ||
        'balanced_40_40_20';

      const modelPath = selectedModel ? getModelPath(selectedModel, 0) : undefined;

      const applyResp = await fetchJson<ApplyPresetResponse>(applyPresetEndpoint, {
        method: 'POST',
        body: {
          presetId,
          modelPath,
          reload: true,
        },
      });
      if (!mountedRef.current) return;
      if (applyResp.ok === false) {
        setError(guiFailureText(applyResp.error, '最適化設定の適用に失敗しました。'));
        return;
      }

      if (autostartChecked) {
        await fetchJson<GuiActionResponse>(autostartEndpoint, {
          method: 'POST',
          body: { enabled: true },
        });
      }

      await fetchJson<ZeroCliSettingsResponse>(settingsEndpoint, {
        method: 'POST',
        body: {
          onboardingCompleted: true,
          autostartEnabled: autostartChecked,
          selectedPresetId: presetId,
          selectedModelPath: modelPath,
        },
      });

      if (!mountedRef.current) return;
      setOnboardingCompleted(true);
      setAppliedDone(true);
      setNotice(
        applyResp.message ??
          `最適化設定（${presetId}）を適用しました。すぐに使えます！`,
      );
      onApplied?.();
    } catch (err) {
      if (!mountedRef.current) return;
      setError(guiFailureText(err, '最適化設定の適用に失敗しました。もう一度お試しください。'));
    } finally {
      if (mountedRef.current) setBusyAction(false);
    }
  }, [
    selectedModel,
    applyPresetEndpoint,
    autostartChecked,
    autostartEndpoint,
    settingsEndpoint,
    onApplied,
  ]);

  const handleMinimize = useCallback(() => {
    setReopened(false);
    setMinimized(true);
    setNotice('');
    setError('');
    onMinimize?.();
  }, [onMinimize]);

  const handleReopen = useCallback(() => {
    setAppliedDone(false);
    setNotice('');
    setError('');
    setReopened(true);
    setMinimized(false);
  }, []);

  if (!settingsLoaded && !forceOpen) {
    return null;
  }

  if (!isVisible) {
    return (
      <div
        className={className}
        style={MINIMIZED_BAR_STYLE}
        data-testid="rx7800xt-zero-cli-wizard-minimized"
      >
        <div style={ROW_WRAP_STYLE}>
          <Pill tone={onboardingCompleted ? 'accent' : 'plain'} badge>
            {onboardingCompleted ? '初期設定済み' : '未完了'}
          </Pill>
          <span className="small strong">RX 7800 XT かんたん初期設定</span>
        </div>
        <Btn
          size="sm"
          variant="ghost"
          icon="settings"
          onClick={handleReopen}
          aria-label="かんたん初期設定を開く"
        >
          初期設定を開く
        </Btn>
        {settingsError ? (
          <div style={{ flexBasis: '100%', ...ROW_WRAP_STYLE }}>
            <p style={ERROR_STYLE} role="alert" aria-live="assertive">
              {settingsError}
            </p>
            <Btn
              size="sm"
              variant="ghost"
              icon="refresh"
              onClick={() => void loadSettings()}
              aria-label="初期設定の状態を再読み込み"
            >
              再読み込み
            </Btn>
          </div>
        ) : null}
      </div>
    );
  }

  const chosenPresetId =
    (typeof selectedModel?.recommendedPresetId === 'string' &&
      selectedModel.recommendedPresetId.trim().length > 0 &&
      selectedModel.recommendedPresetId.trim()) ||
    'balanced_40_40_20';

  const scannedDirs = Array.isArray(modelsData?.scannedDirs)
    ? modelsData.scannedDirs
    : Array.isArray(modelsData?.modelDirs)
      ? modelsData.modelDirs
      : [];

  return (
    <section
      className={className}
      style={WRAPPER_STYLE}
      aria-label="RX 7800 XT かんたん初期設定ウィザード"
      data-testid="rx7800xt-zero-cli-wizard"
    >
      <Panel pad>
        <PanelHead
          icon="bolt"
          title="かんたん初期設定（3ステップ）"
          sub="ターミナルを使わずに、RX 7800 XT 向けの最適設定を完了します。"
          right={
            <div style={ROW_WRAP_STYLE}>
              <Pill tone={appliedDone ? 'accent' : 'info'} badge>
                {appliedDone ? '完了' : `ステップ ${step} / 3`}
              </Pill>
              <Btn
                size="sm"
                variant="ghost"
                onClick={handleMinimize}
                aria-label="ウィザードを折りたたむ"
              >
                最小化
              </Btn>
            </div>
          }
        />

        <div style={STEP_BODY_STYLE}>
          {/* 3-step selector */}
          <div style={STEPPER_ROW_STYLE} role="tablist" aria-label="初期設定ステップ">
            {STEP_META.map((item) => {
              const isCurrent = item.step === step;
              const isDone = item.step < step || appliedDone;
              return (
                <button
                  key={item.step}
                  type="button"
                  role="tab"
                  aria-selected={isCurrent}
                  style={
                    isCurrent
                      ? STEP_CHIP_ACTIVE_STYLE
                      : isDone
                        ? STEP_CHIP_DONE_STYLE
                        : STEP_CHIP_BASE_STYLE
                  }
                  onClick={() => {
                    setNotice('');
                    setError('');
                    setStep(item.step);
                  }}
                >
                  <span style={STEP_NUM_STYLE}>{isDone && !isCurrent ? '✓' : item.step}</span>
                  <span>{item.shortTitle}</span>
                </button>
              );
            })}
          </div>

          {/* Step 1: Environment check & TTM 85% */}
          {step === 1 ? (
            <div style={INFO_BOX_STYLE} data-testid="rx7800xt-wizard-step-1">
              <div style={SPACE_BETWEEN_ROW_STYLE}>
                <strong>ステップ1: 環境チェック &amp; TTM 85% 設定</strong>
                <Btn
                  size="sm"
                  icon="refresh"
                  disabled={preflightLoading || busyAction}
                  onClick={() => void loadPreflight()}
                >
                  {preflightLoading ? '確認中…' : '再確認'}
                </Btn>
              </div>

              <p style={MUTED_TEXT_STYLE}>
                Ubuntu 24.04.5 / ROCm 10.2 とメモリ割り当て（TTM 85%）を自動で調べます。
              </p>

              {preflightLoading && !preflight ? (
                <p style={MUTED_TEXT_STYLE}>環境を確認しています…</p>
              ) : null}

              {preflightError ? <p style={ERROR_STYLE} role="alert">{preflightError}</p> : null}

              {preflight ? (
                <div style={ROW_WRAP_STYLE}>
                  <Pill tone={preflightReady ? 'accent' : 'warn'} dot>
                    {preflightReady ? '準備OK' : '要設定あり'}
                  </Pill>
                  <Pill tone="plain" badge>
                    {preflight.rocmVersion ? `ROCm ${preflight.rocmVersion}` : 'ROCm 10.2'}
                  </Pill>
                  <Pill tone={ttmNeedsFix ? 'warn' : 'accent'} badge>
                    {ttmPct !== null
                      ? `TTM ${ttmPct}%${ttmCapGib !== null ? ` (${ttmCapGib.toFixed(1)} GiB)` : ''}`
                      : 'TTM 未検出'}
                  </Pill>
                  {kvFp8Safe ? (
                    <Pill tone="accent" badge>
                      STRATA_KV_FP8=0 ✓
                    </Pill>
                  ) : null}
                </div>
              ) : null}

              {ttmNeedsFix ? (
                <div style={ROW_WRAP_STYLE}>
                  <Btn
                    variant="primary"
                    icon="shield"
                    disabled={busyAction || preflightLoading}
                    aria-busy={busyAction}
                    onClick={() => void handleFixTtm()}
                  >
                    {busyAction ? '設定中…' : 'TTM 85% をGUIで自動設定'}
                  </Btn>
                  <span style={MUTED_TEXT_STYLE}>
                    ボタンを押すと Ubuntu のパスワード確認画面が開きます。
                  </span>
                </div>
              ) : preflight ? (
                <p style={NOTICE_STYLE}>
                  TTM 85% の設定は正常です。そのまま次のステップへ進めます。
                </p>
              ) : null}
            </div>
          ) : null}

          {/* Step 2: Model discovery & folder selection */}
          {step === 2 ? (
            <div style={INFO_BOX_STYLE} data-testid="rx7800xt-wizard-step-2">
              <div style={SPACE_BETWEEN_ROW_STYLE}>
                <strong>ステップ2: モデル自動検出 &amp; フォルダ選択</strong>
                <div style={ROW_WRAP_STYLE}>
                  <Btn
                    size="sm"
                    icon="folder-plus"
                    disabled={busyAction}
                    onClick={() => void handleAddModelFolder()}
                  >
                    モデルフォルダを追加...
                  </Btn>
                  <Btn
                    size="sm"
                    icon="refresh"
                    disabled={modelsLoading || busyAction}
                    onClick={() => void loadModels()}
                  >
                    {modelsLoading ? '検索中…' : '再検索'}
                  </Btn>
                </div>
              </div>

              <p style={MUTED_TEXT_STYLE}>
                見つかったモデルから使いたいものを1つ選んでください。おすすめの最適化設定も自動で選ばれます。
              </p>

              {modelsLoading && modelList.length === 0 ? (
                <p style={MUTED_TEXT_STYLE}>モデルを検索しています…</p>
              ) : null}

              {modelsError ? <p style={ERROR_STYLE} role="alert">{modelsError}</p> : null}

              {modelList.length > 0 ? (
                <div style={MODEL_LIST_STYLE} role="radiogroup" aria-label="検出されたモデル">
                  {modelList.map((entry, idx) => {
                    const key = getModelPath(entry, idx);
                    const name = getModelDisplayName(entry, idx);
                    const size = formatModelSize(entry);
                    const preset =
                      typeof entry.recommendedPresetId === 'string' &&
                      entry.recommendedPresetId.trim().length > 0
                        ? entry.recommendedPresetId.trim()
                        : 'balanced_40_40_20';
                    const isSelected = key === selectedModelKey || (!selectedModelKey && idx === 0);

                    return (
                      <button
                        key={key}
                        type="button"
                        role="radio"
                        aria-checked={isSelected}
                        style={isSelected ? MODEL_ITEM_SELECTED_STYLE : MODEL_ITEM_BASE_STYLE}
                        onClick={() => setSelectedModelKey(key)}
                      >
                        <div style={{ minWidth: 0 }}>
                          <div className="strong">{name}</div>
                          <div style={MUTED_TEXT_STYLE}>{key}</div>
                        </div>
                        <div style={ROW_WRAP_STYLE}>
                          {size ? (
                            <Pill tone="plain" badge>
                              {size}
                            </Pill>
                          ) : null}
                          <Pill tone={isSelected ? 'accent' : 'info'} badge>
                            推奨: {preset}
                          </Pill>
                        </div>
                      </button>
                    );
                  })}
                </div>
              ) : !modelsLoading ? (
                <p style={MUTED_TEXT_STYLE}>
                  モデルがまだ見つかりませんでした。「モデルフォルダを追加...」から保存先を選択してください。
                </p>
              ) : null}

              {scannedDirs.length > 0 ? (
                <p style={MUTED_TEXT_STYLE}>検索フォルダ: {scannedDirs.join(' / ')}</p>
              ) : null}
            </div>
          ) : null}

          {/* Step 3: 1-click apply & finish */}
          {step === 3 ? (
            <div style={INFO_BOX_STYLE} data-testid="rx7800xt-wizard-step-3">
              <strong>ステップ3: 1クリック最適化適用 &amp; 完了</strong>
              <p style={MUTED_TEXT_STYLE}>
                選んだモデルに合わせて RX 7800 XT 向けの推奨設定を適用し、すぐに使える状態にします。
              </p>

              <div style={ROW_WRAP_STYLE}>
                <Pill tone="info" badge>
                  適用プリセット: {chosenPresetId}
                </Pill>
                {selectedModel ? (
                  <Pill tone="plain" badge>
                    モデル: {getModelDisplayName(selectedModel, 0)}
                  </Pill>
                ) : null}
                <Pill tone="accent" badge>
                  自動リロード有効
                </Pill>
              </div>

              <label style={CHECKBOX_LABEL_STYLE}>
                <input
                  type="checkbox"
                  checked={autostartChecked}
                  disabled={busyAction}
                  onChange={(e) => setAutostartChecked(e.target.checked)}
                />
                <span>PC起動時に自動起動する</span>
              </label>

              <div style={ROW_WRAP_STYLE}>
                <Btn
                  variant="primary"
                  icon="check"
                  disabled={busyAction}
                  aria-busy={busyAction}
                  onClick={() => void handleApplyAndFinish()}
                >
                  {busyAction ? '適用中…' : '最適化を適用して完了する'}
                </Btn>
                {appliedDone ? (
                  <Btn size="sm" variant="ghost" onClick={handleMinimize}>
                    閉じる
                  </Btn>
                ) : null}
              </div>
            </div>
          ) : null}

          {notice ? (
            <p style={NOTICE_STYLE} role="status" aria-live="polite">
              {notice}
            </p>
          ) : null}

          {error ? (
            <p style={ERROR_STYLE} role="alert" aria-live="assertive">
              {error}
            </p>
          ) : null}
          {settingsError ? (
            <div style={ROW_WRAP_STYLE}>
              <p style={ERROR_STYLE} role="alert" aria-live="assertive">
                {settingsError}
              </p>
              <Btn
                size="sm"
                variant="ghost"
                icon="refresh"
                onClick={() => void loadSettings()}
                aria-label="初期設定の状態を再読み込み"
              >
                再読み込み
              </Btn>
            </div>
          ) : null}

          {/* Navigation footer */}
          <div style={NAV_FOOTER_STYLE}>
            <Btn
              size="sm"
              disabled={step === 1 || busyAction}
              onClick={() => {
                setNotice('');
                setError('');
                setStep((prev) => (prev === 3 ? 2 : 1));
              }}
            >
              戻る
            </Btn>

            {step < 3 ? (
              <Btn
                size="sm"
                variant="primary"
                disabled={busyAction}
                onClick={() => {
                  setNotice('');
                  setError('');
                  setStep((prev) => (prev === 1 ? 2 : 3));
                }}
              >
                次へ進む
              </Btn>
            ) : (
              <span style={MUTED_TEXT_STYLE}>
                設定はあとからいつでも変更できます
              </span>
            )}
          </div>
        </div>
      </Panel>
    </section>
  );
});

export default Rx7800XtZeroCliWizard;
