import { useEffect, useMemo, useRef, useState, type FC } from "react";
import {
  buildAutoTuneSuperLoraCliCommand,
  buildDesktopMixRuntimeConfig,
  buildSuperLoraCliCommand,
  clampLoraScale,
  clampTemperature,
  clampThinkBudget,
  clearLastLoadedModel,
  computeDesktopLoraSynergyScore,
  DESKTOP_LORA_PRESETS,
  DESKTOP_LORA_SCALE_SLIDER,
  DESKTOP_LORA_STACK_PRESETS,
  DESKTOP_MIX_PRESETS,
  DESKTOP_TEMPERATURE_SLIDER,
  DESKTOP_THINK_BUDGET_SLIDER,
  detectDoubleUncensoringConflict,
  estimateDesktopLorasVramMib,
  extendThinkingBudget,
  loadDesktopMixUiPrefs,
  loadLastLoadedModel,
  saveDesktopMixUiPrefs,
  type DesktopKvRequest,
  type DesktopLoraPreset,
  type DesktopLoraStackPreset,
  type DesktopMixLoraEntry,
  type DesktopMixPresetId,
  type DesktopMixRuntimeConfig,
  type DesktopOsProfileId,
  type RememberedModelRecord,
} from "../../lib/mixServeDesktopBridge.mjs";

export interface Rx7800XtMixBarToggleButtonProps {
  isOpen: boolean;
  alwaysShow: boolean;
  onToggle: () => void;
  summaryHint?: string;
}

/**
 * Compact toggle button intended to sit right next to the composer Send button.
 * Clicking toggles Rx7800XtMixDesktopBar directly above the input box.
 */
export const Rx7800XtMixBarToggleButton: FC<Rx7800XtMixBarToggleButtonProps> = ({
  isOpen,
  alwaysShow,
  onToggle,
  summaryHint,
}) => {
  const active = isOpen || alwaysShow;
  return (
    <button
      type="button"
      className="rx7800xt-mix-bar-toggle-btn"
      data-testid="rx7800xt-mix-bar-toggle"
      aria-expanded={active}
      aria-label={alwaysShow ? "RX 7800 XT 設定バー（常時表示中）" : "RX 7800 XT 設定バーを表示"}
      title={summaryHint ?? (alwaysShow ? "常時表示中（設定から解除可能）" : "クリックで入力欄の上に設定バーを表示")}
      onClick={onToggle}
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: 4,
        padding: "4px 8px",
        borderRadius: 8,
        border: active
          ? "1px solid var(--accent, #38bdf8)"
          : "1px solid var(--border, rgba(148,163,184,0.3))",
        background: active ? "rgba(56,189,248,0.16)" : "transparent",
        color: "inherit",
        fontSize: 12,
        cursor: "pointer",
        whiteSpace: "nowrap",
      }}
    >
      <span>7800XT</span>
      <span aria-hidden="true">{alwaysShow ? "📌" : active ? "▾" : "▴"}</span>
    </button>
  );
};

export interface Rx7800XtMixDesktopBarProps {
  osProfile?: DesktopOsProfileId;
  initialPreset?: DesktopMixPresetId;
  isOpen?: boolean;
  alwaysShow?: boolean;
  onAlwaysShowChange?: (alwaysShow: boolean) => void;
  currentModelPath?: string | null;
  onReloadRememberedModel?: (model: RememberedModelRecord) => void;
  onClearRememberedModel?: () => void;
  onApplyConfig?: (config: DesktopMixRuntimeConfig) => void;
  onLoraScaleChange?: (index: number, scale: number) => void;
  loraAutoRoute?: boolean;
  onLoraAutoRouteChange?: (enabled: boolean) => void;
  onLoraTaskRoute?: (taskIntent: string, hasImages?: boolean) => void;
}

const PRESET_ORDER: DesktopMixPresetId[] = ["chat", "code", "deep", "longctx"];
const KV_OPTIONS: DesktopKvRequest[] = ["auto", "fp16", "int8", "k8v4"];

const PREFERRED_LORA_STACK_ORDER: readonly string[] = [
  "all_in_one_super_lora",
  "ja_heretic_v3_omp_antislop",
  "ja_cyber_coding_uncensored",
  "ja_atomic_uncensored_repair",
  "ja_fix_plus_omp_v3",
  "ja_lite_omp_antislop",
  "ja_fix_omp_swiftfly_stem",
  "ja_fix_omp_coding_max",
  "ja_fix_omp_all_alpha",
];

const PREFERRED_LORA_PRESET_ORDER: readonly string[] = [
  "japanese_fix",
  "japanese_fix_lite",
  "heretic_v3",
  "cyber_uncensored",
  "uncensored_repair",
  "omp_v3",
  "antislop_v2",
  "swiftfly_2_0",
  "stem_rft_v4",
  "cot_compress_rft",
  "pi_coding_070",
  "uncensored_r2",
];

interface LoraTaskRouteOption {
  readonly id: string;
  readonly label: string;
  readonly taskIntent: string;
  readonly hasImages: boolean;
  readonly descriptionJa: string;
}

const LORA_TASK_ROUTE_OPTIONS: readonly LoraTaskRouteOption[] = [
  {
    id: "vision_safe",
    label: "Vision Safe",
    taskIntent: "vision",
    hasImages: true,
    descriptionJa: "画像入力時に STEM RFT v4 等を一時バイパス (scale=0.0)",
  },
  {
    id: "coding",
    label: "Coding",
    taskIntent: "coding",
    hasImages: false,
    descriptionJa: "Pi Coding + omp-v3 を優先したコード生成ルーティング",
  },
  {
    id: "stem",
    label: "STEM",
    taskIntent: "stem",
    hasImages: false,
    descriptionJa: "STEM RFT v4 + CoT Compress + omp-v3 を最大化",
  },
  {
    id: "japanese",
    label: "Japanese",
    taskIntent: "japanese",
    hasImages: false,
    descriptionJa: "Japanese-Fix + Swiftfly 2.0 による日本語最適化",
  },
  {
    id: "full_synergy",
    label: "Full Synergy",
    taskIntent: "full_synergy",
    hasImages: false,
    descriptionJa: "全ロード済み LoRA を推奨直交シナジー倍率で一括有効化",
  },
];

type LoraMergeMethod = "knots" | "orthogonal" | "ties";

function buildLoraMergeCommand(
  loras: readonly DesktopMixLoraEntry[],
  method: LoraMergeMethod,
  useQ8: boolean
): string {
  const activeInputs = loras
    .filter((item) => item.enabled && item.path.trim().length > 0)
    .map((item) => `${item.path.trim()}@${clampLoraScale(item.scale).toFixed(2)}`);
  const inputs =
    activeInputs.length >= 2
      ? activeInputs
      : [
          "/models/loras/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf@1.00",
          "/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.80",
        ];
  const dtypeFlag = useQ8 ? " --out-dtype q8_0" : " --out-dtype f16";
  const outName = useQ8
    ? `/models/loras/qwen4-${method}-merged-q8_0.gguf`
    : `/models/loras/qwen4-${method}-merged-f16.gguf`;
  return `python3 scripts/mix_lora_merge.py merge ${inputs.join(" ")} --method ${method}${dtypeFlag} -o ${outName} --json`;
}

function normalizeLoraKey(rawPath: string): string {
  const trimmed = rawPath.trim().replace(/\\/g, "/");
  return (trimmed.split("/").filter(Boolean).pop() || trimmed).toLowerCase();
}

function formatLoraChipLabel(labelJa: string): string {
  return labelJa.replace(/\s*LoRA$/i, "").trim() || labelJa;
}

function getOrderedLoraStackPresets(): DesktopLoraStackPreset[] {
  const record = DESKTOP_LORA_STACK_PRESETS as Readonly<
    Record<string, DesktopLoraStackPreset>
  >;
  const ordered: DesktopLoraStackPreset[] = [];
  const seen = new Set<string>();

  for (const id of PREFERRED_LORA_STACK_ORDER) {
    const preset = record[id];
    if (preset) {
      ordered.push(preset);
      seen.add(id);
    }
  }
  for (const [id, preset] of Object.entries(record)) {
    if (!seen.has(id) && preset) {
      ordered.push(preset);
    }
  }
  return ordered;
}

function getOrderedLoraPresets(): DesktopLoraPreset[] {
  const record = DESKTOP_LORA_PRESETS as Readonly<
    Record<string, DesktopLoraPreset>
  >;
  const ordered: DesktopLoraPreset[] = [];
  const seen = new Set<string>();

  for (const id of PREFERRED_LORA_PRESET_ORDER) {
    const preset = record[id];
    if (preset) {
      ordered.push(preset);
      seen.add(id);
    }
  }
  for (const [id, preset] of Object.entries(record)) {
    if (!seen.has(id) && preset) {
      ordered.push(preset);
    }
  }
  return ordered;
}

interface LoraFormatBadge {
  label: ".GGUF" | ".LHL" | "要確認";
  isSupported: boolean;
}

function getLoraFormatBadge(rawPath: string): LoraFormatBadge {
  const lower = rawPath.trim().toLowerCase();
  if (lower.endsWith(".gguf")) {
    return { label: ".GGUF", isSupported: true };
  }
  if (lower.endsWith(".lhl")) {
    return { label: ".LHL", isSupported: true };
  }
  return { label: "要確認", isSupported: false };
}

function summarizeLoraStack(loras: readonly DesktopMixLoraEntry[]) {
  let activeCount = 0;
  let emptyEnabledCount = 0;
  let unsupportedFormatCount = 0;
  const seenPaths = new Set<string>();
  const duplicateNames = new Set<string>();

  for (const entry of loras) {
    const trimmed = entry.path.trim();
    const normalized = trimmed.toLowerCase();
    if (normalized) {
      if (seenPaths.has(normalized)) {
        duplicateNames.add(trimmed.split(/[\\/]/).filter(Boolean).pop() || trimmed);
      } else {
        seenPaths.add(normalized);
      }
      if (!getLoraFormatBadge(trimmed).isSupported) {
        unsupportedFormatCount += 1;
      }
    } else if (entry.enabled) {
      emptyEnabledCount += 1;
    }

    if (entry.enabled && trimmed.length > 0) {
      activeCount += 1;
    }
  }

  const estimatedVramMib = Math.round(estimateDesktopLorasVramMib(loras));

  const warnings: string[] = [];
  if (duplicateNames.size > 0) {
    warnings.push(`重複パス: ${Array.from(duplicateNames).join(", ")}`);
  }
  if (unsupportedFormatCount > 0) {
    warnings.push(`拡張子要確認: ${unsupportedFormatCount}件（.gguf / .lhl 推奨）`);
  }
  if (emptyEnabledCount > 0) {
    warnings.push(`パス未入力の有効LoRA: ${emptyEnabledCount}件`);
  }

  return {
    activeCount,
    estimatedVramMib,
    warnings,
  };
}

/**
 * Ubuntu-first daily-driver Desktop App control bar rendered directly above the input box.
 * Supports:
 * - Toggleable display (via Rx7800XtMixBarToggleButton near Send) + persisted "常時表示" setting
 * - Range sliders for 思考トークン上限 (256..4096) and Temperature (0.00..1.20)
 * - 1-click Extend Thinking (+512 / 2x)
 * - Last-loaded model chip with 1-click reload (selected from the normal model picker)
 */
export const Rx7800XtMixDesktopBar: FC<Rx7800XtMixDesktopBarProps> = ({
  osProfile = "ubuntu_2404_display",
  initialPreset,
  isOpen = true,
  alwaysShow: controlledAlwaysShow,
  onAlwaysShowChange,
  currentModelPath = null,
  onReloadRememberedModel,
  onClearRememberedModel,
  onApplyConfig,
  onLoraScaleChange,
  loraAutoRoute: controlledLoraAutoRoute,
  onLoraAutoRouteChange,
  onLoraTaskRoute,
}) => {
  const savedPrefs = useMemo(() => loadDesktopMixUiPrefs(), []);
  const [presetId, setPresetId] = useState<DesktopMixPresetId>(
    initialPreset ?? savedPrefs.presetId
  );
  const [thinkBudget, setThinkBudget] = useState<number | undefined>(savedPrefs.thinkBudget);
  const [temperature, setTemperature] = useState<number | undefined>(savedPrefs.temperature);
  const [kvFormat, setKvFormat] = useState<DesktopKvRequest>(savedPrefs.kvFormat);
  const [loras, setLoras] = useState<DesktopMixLoraEntry[]>(() => savedPrefs.loras ?? []);
  const [loraPanelOpen, setLoraPanelOpen] = useState<boolean>(false);
  const [loraCliCopied, setLoraCliCopied] = useState<boolean>(false);
  const loraCopyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [internalLoraAutoRoute, setInternalLoraAutoRoute] = useState<boolean>(false);
  const [activeTaskRouteId, setActiveTaskRouteId] = useState<string | null>(null);
  const [mergeHelperOpen, setMergeHelperOpen] = useState<boolean>(false);
  const [mergeMethod, setMergeMethod] = useState<LoraMergeMethod>("knots");
  const [mergeQ8, setMergeQ8] = useState<boolean>(true);
  const [mergeCmdCopied, setMergeCmdCopied] = useState<boolean>(false);
  const mergeCopyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [superLoraCmdCopied, setSuperLoraCmdCopied] = useState<boolean>(false);
  const superLoraCopyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [autoTuneSuperLoraCmdCopied, setAutoTuneSuperLoraCmdCopied] = useState<boolean>(false);
  const autoTuneSuperLoraCopyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const loraAutoRoute = controlledLoraAutoRoute ?? internalLoraAutoRoute;
  const [internalAlwaysShow, setInternalAlwaysShow] = useState<boolean>(
    savedPrefs.alwaysShowMixBar
  );
  const [rememberedModel, setRememberedModel] = useState<RememberedModelRecord | null>(() =>
    loadLastLoadedModel()
  );

  const alwaysShow = controlledAlwaysShow ?? internalAlwaysShow;

  const config = useMemo(
    () =>
      buildDesktopMixRuntimeConfig({
        presetId,
        osProfile,
        thinkBudget,
        temperature,
        kvFormat,
        loras,
      }),
    [presetId, osProfile, thinkBudget, temperature, kvFormat, loras]
  );

  const loraSummary = useMemo(() => summarizeLoraStack(loras), [loras]);
  const loraSynergy = useMemo(
    () => computeDesktopLoraSynergyScore(loras, osProfile),
    [loras, osProfile]
  );
  const doubleUncensoringConflict = useMemo(
    () => detectDoubleUncensoringConflict(loras),
    [loras]
  );
  const loraStackPresets = useMemo(() => getOrderedLoraStackPresets(), []);
  const loraPresets = useMemo(() => getOrderedLoraPresets(), []);
  const presentLoraKeys = useMemo(
    () =>
      new Set(
        loras
          .map((item) => normalizeLoraKey(item.path))
          .filter((key) => key.length > 0)
      ),
    [loras]
  );

  useEffect(() => {
    saveDesktopMixUiPrefs({
      alwaysShowMixBar: alwaysShow,
      presetId,
      thinkBudget,
      temperature,
      kvFormat,
      loras,
    });
  }, [alwaysShow, presetId, thinkBudget, temperature, kvFormat, loras]);

  const onApplyConfigRef = useRef(onApplyConfig);
  onApplyConfigRef.current = onApplyConfig;

  useEffect(() => {
    onApplyConfigRef.current?.(config);
  }, [config]);

  useEffect(() => {
    return () => {
      if (loraCopyTimerRef.current !== null) {
        clearTimeout(loraCopyTimerRef.current);
      }
      if (mergeCopyTimerRef.current !== null) {
        clearTimeout(mergeCopyTimerRef.current);
      }
      if (superLoraCopyTimerRef.current !== null) {
        clearTimeout(superLoraCopyTimerRef.current);
      }
      if (autoTuneSuperLoraCopyTimerRef.current !== null) {
        clearTimeout(autoTuneSuperLoraCopyTimerRef.current);
      }
    };
  }, []);

  if (!isOpen && !alwaysShow) {
    return null;
  }

  const handlePresetClick = (id: DesktopMixPresetId) => {
    setPresetId(id);
    setThinkBudget(undefined);
    setTemperature(undefined);
    setKvFormat("auto");
  };

  const handleAlwaysShowToggle = (checked: boolean) => {
    setInternalAlwaysShow(checked);
    onAlwaysShowChange?.(checked);
  };

  const handleForgetModel = () => {
    clearLastLoadedModel();
    setRememberedModel(null);
    onClearRememberedModel?.();
  };

  const handleAddLora = () => {
    setLoras((prev) => [...prev, { path: "", scale: 1.0, enabled: true }]);
    setLoraPanelOpen(true);
  };

  const handleQuickAddLoraPreset = (preset: DesktopLoraPreset) => {
    const targetKey = normalizeLoraKey(preset.defaultFilename);
    setLoras((prev) => {
      const exists = prev.some((item) => normalizeLoraKey(item.path) === targetKey);
      if (exists) return prev;
      return [
        ...prev,
        {
          path: preset.defaultFilename,
          scale: clampLoraScale(preset.scale),
          enabled: true,
          label: preset.labelJa,
          estimatedVramMib: preset.estimatedVramMib,
        },
      ];
    });
    setLoraPanelOpen(true);
  };

  const handleApplyStackPreset = (preset: DesktopLoraStackPreset) => {
    setLoras(
      preset.entries.map((entry) => ({
        path: entry.path,
        scale: clampLoraScale(entry.scale),
        enabled: entry.enabled !== false,
        ...(entry.label ? { label: entry.label } : {}),
        ...(typeof entry.estimatedVramMib === "number"
          ? { estimatedVramMib: entry.estimatedVramMib }
          : {}),
      }))
    );
    setLoraPanelOpen(true);
  };

  const isStackPresetActive = (preset: DesktopLoraStackPreset): boolean => {
    if (loras.length !== preset.entries.length) return false;
    return preset.entries.every((entry, idx) => {
      const current = loras[idx];
      return (
        Boolean(current) &&
        current.enabled &&
        normalizeLoraKey(current.path) === normalizeLoraKey(entry.path) &&
        Math.abs(clampLoraScale(current.scale) - clampLoraScale(entry.scale)) < 0.001
      );
    });
  };

  const handleClearAllLoras = () => {
    setLoras([]);
  };

  const handleUpdateLora = (idx: number, patch: Partial<DesktopMixLoraEntry>) => {
    setLoras((prev) => prev.map((item, i) => (i === idx ? { ...item, ...patch } : item)));
  };

  const handleMoveLora = (idx: number, delta: -1 | 1) => {
    setLoras((prev) => {
      const target = idx + delta;
      if (target < 0 || target >= prev.length) return prev;
      const next = [...prev];
      const [moved] = next.splice(idx, 1);
      next.splice(target, 0, moved);
      return next;
    });
  };

  const handleRemoveLora = (idx: number) => {
    setLoras((prev) => prev.filter((_, i) => i !== idx));
  };

  const projectedPeakWithLoraMib = Math.round(
    config.budget?.estimatedPeakMib ?? 0
  );
  const safeCapMib = config.budget?.safeCapMib ?? 0;
  const exceedsSafeCapWithLora = safeCapMib > 0 && projectedPeakWithLoraMib > safeCapMib;
  const tightMarginWithLora =
    !exceedsSafeCapWithLora &&
    loraSummary.activeCount > 0 &&
    config.budget?.fitsWithMargin === false;
  const loraWarnings = [
    ...loraSummary.warnings,
    ...(exceedsSafeCapWithLora
      ? [
          `LoRA込みピーク予測 (${projectedPeakWithLoraMib} MiB) が安全上限 (${safeCapMib} MiB) を超過`,
        ]
      : tightMarginWithLora
      ? [
          `LoRA込みピーク予測 (${projectedPeakWithLoraMib} MiB) が安全マージン圏外（上限 ${safeCapMib} MiB）`,
        ]
      : []),
  ];

  const strataMixLorasValue =
    config.env?.STRATA_MIX_LORAS ||
    loras
      .filter((item) => item.enabled && item.path.trim().length > 0)
      .map((item) => `${item.path.trim()}@${clampLoraScale(item.scale)}`)
      .join(";");
  const loraCliPreview = strataMixLorasValue
    ? `STRATA_MIX_LORAS="${strataMixLorasValue}"`
    : "";

  const handleLoraAutoRouteToggle = (checked: boolean) => {
    setInternalLoraAutoRoute(checked);
    onLoraAutoRouteChange?.(checked);
  };

  const handleTaskRouteClick = (route: LoraTaskRouteOption) => {
    setActiveTaskRouteId(route.id);
    if (loras.length > 0) {
      setLoras((prev) =>
        prev.map((entry, idx) => {
          const key = normalizeLoraKey(entry.path);
          let nextScale = entry.scale;
          if (route.id === "vision_safe") {
            if (key.includes("stem_rft") || key.includes("cot_compress") || key.includes("cyber-lora") || key.includes("cyber_lora")) {
              nextScale = 0.0;
            } else if (key.includes("heretic-v3") || key.includes("heretic_v3")) {
              nextScale = 0.5;
            }
          } else if (route.id === "coding") {
            if (key.includes("cyber-lora") || key.includes("cyber_lora")) nextScale = 1.0;
            else if (key.includes("heretic-v3") || key.includes("heretic_v3")) nextScale = 0.0;
            else if (key.includes("pi_coding") || key.includes("pi-lora")) nextScale = 0.7;
            else if (key.includes("omp")) nextScale = 0.8;
            else if (key.includes("stem_rft")) nextScale = 0.3;
          } else if (route.id === "stem") {
            if (key.includes("heretic-v3") || key.includes("heretic_v3")) nextScale = 0.5;
            else if (key.includes("cyber-lora") || key.includes("cyber_lora")) nextScale = 0.0;
            else if (key.includes("stem_rft")) nextScale = 0.65;
            else if (key.includes("cot_compress")) nextScale = 0.8;
            else if (key.includes("omp")) nextScale = 0.8;
          } else if (route.id === "japanese") {
            if (key.includes("heretic-v3") || key.includes("heretic_v3")) nextScale = 1.0;
            else if (key.includes("cyber-lora") || key.includes("cyber_lora")) nextScale = 0.0;
            else if (key.includes("japanese")) nextScale = 1.0;
            else if (key.includes("swiftfly")) nextScale = 0.7;
          } else if (route.id === "full_synergy") {
            if (key.includes("heretic-v3") || key.includes("heretic_v3")) nextScale = 1.0;
            else if (key.includes("cyber-lora") || key.includes("cyber_lora")) nextScale = 0.0;
            else if (key.includes("japanese")) nextScale = 1.0;
            else if (key.includes("omp")) nextScale = 0.65;
            else if (key.includes("swiftfly")) nextScale = 0.6;
            else if (key.includes("stem_rft")) nextScale = 0.5;
            else if (key.includes("cot_compress")) nextScale = 0.8;
            else if (key.includes("pi_coding") || key.includes("pi-lora")) nextScale = 0.5;
            else if (key.includes("uncensored") && !key.includes("repair-lora") && !key.includes("repair_lora")) nextScale = 0.4;
          }
          const clamped = clampLoraScale(nextScale);
          if (Math.abs(clamped - entry.scale) > 0.001) {
            onLoraScaleChange?.(idx, clamped);
          }
          return Math.abs(clamped - entry.scale) > 0.001
            ? { ...entry, scale: clamped }
            : entry;
        })
      );
    }
    onLoraTaskRoute?.(route.taskIntent, route.hasImages);
  };

  const loraVramMib = Math.round(loraSynergy.loraVramMib);
  const q8_0VramMib = Math.round(loraSynergy.q8_0VramMib);
  const vramHeadroomMib = Math.round(loraSynergy.vramHeadroomMib);
  const interferenceRiskPct = Math.round(loraSynergy.interferenceRisk * 100);
  const loraMergeCommand = buildLoraMergeCommand(loras, mergeMethod, mergeQ8);
  const superLoraCliCommand = useMemo(
    () => buildSuperLoraCliCommand("all_in_one_super_lora").command,
    []
  );
  const autoTuneSuperLoraCliCommand = useMemo(
    () => buildAutoTuneSuperLoraCliCommand("all_in_one_super_lora", osProfile).command,
    [osProfile]
  );

  const handleCopyLoraCli = () => {
    if (!loraCliPreview || !navigator.clipboard?.writeText) return;
    const markCopied = () => {
      setLoraCliCopied(true);
      if (loraCopyTimerRef.current !== null) {
        clearTimeout(loraCopyTimerRef.current);
      }
      loraCopyTimerRef.current = setTimeout(() => {
        setLoraCliCopied(false);
        loraCopyTimerRef.current = null;
      }, 1800);
    };
    void Promise.resolve(navigator.clipboard.writeText(loraCliPreview))
      .then(markCopied)
      .catch(() => {
        // ignore clipboard permission errors
      });
  };

  const handleCopyMergeCommand = () => {
    if (!loraMergeCommand || !navigator.clipboard?.writeText) return;
    const markCopied = () => {
      setMergeCmdCopied(true);
      if (mergeCopyTimerRef.current !== null) {
        clearTimeout(mergeCopyTimerRef.current);
      }
      mergeCopyTimerRef.current = setTimeout(() => {
        setMergeCmdCopied(false);
        mergeCopyTimerRef.current = null;
      }, 1800);
    };
    void Promise.resolve(navigator.clipboard.writeText(loraMergeCommand))
      .then(markCopied)
      .catch(() => {
        // ignore clipboard permission errors
      });
  };

  const handleCopySuperLoraCommand = () => {
    if (!superLoraCliCommand || !navigator.clipboard?.writeText) return;
    const markCopied = () => {
      setSuperLoraCmdCopied(true);
      if (superLoraCopyTimerRef.current !== null) {
        clearTimeout(superLoraCopyTimerRef.current);
      }
      superLoraCopyTimerRef.current = setTimeout(() => {
        setSuperLoraCmdCopied(false);
        superLoraCopyTimerRef.current = null;
      }, 1800);
    };
    void Promise.resolve(navigator.clipboard.writeText(superLoraCliCommand))
      .then(markCopied)
      .catch(() => {
        // ignore clipboard permission errors
      });
  };

  const handleCopyAutoTuneSuperLoraCommand = () => {
    if (!autoTuneSuperLoraCliCommand || !navigator.clipboard?.writeText) return;
    const markCopied = () => {
      setAutoTuneSuperLoraCmdCopied(true);
      if (autoTuneSuperLoraCopyTimerRef.current !== null) {
        clearTimeout(autoTuneSuperLoraCopyTimerRef.current);
      }
      autoTuneSuperLoraCopyTimerRef.current = setTimeout(() => {
        setAutoTuneSuperLoraCmdCopied(false);
        autoTuneSuperLoraCopyTimerRef.current = null;
      }, 1800);
    };
    void Promise.resolve(navigator.clipboard.writeText(autoTuneSuperLoraCliCommand))
      .then(markCopied)
      .catch(() => {
        // ignore clipboard permission errors
      });
  };

  const isRememberedCurrentlyLoaded =
    Boolean(rememberedModel) &&
    Boolean(currentModelPath) &&
    rememberedModel?.path === currentModelPath;

  return (
    <div
      className="rx7800xt-mix-desktop-bar"
      data-testid="rx7800xt-mix-desktop-bar"
      data-preset={config.presetId}
      data-kv={config.budget.kvFormat}
      data-chunk={config.budget.prefillChunk}
      data-always-show={String(alwaysShow)}
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 10,
        padding: "12px 14px",
        borderRadius: 14,
        border: "1px solid var(--line, rgba(15, 23, 42, 0.12))",
        background: "var(--surface, #ffffff)",
        color: "var(--ink, #111827)",
        boxShadow: "0 12px 32px rgba(15, 23, 42, 0.12)",
        fontSize: 12,
      }}
    >
      {/* Row 1: Presets, KV selector, Always-Visible toggle */}
      <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8 }}>
        <div role="group" aria-label="デスクトップモード" style={{ display: "flex", gap: 4 }}>
          {PRESET_ORDER.map((id) => {
            const item = DESKTOP_MIX_PRESETS[id];
            const active = id === presetId;
            return (
              <button
                key={id}
                type="button"
                aria-pressed={active}
                onClick={() => handlePresetClick(id)}
                style={{
                  padding: "4px 10px",
                  borderRadius: 999,
                  border: active
                    ? "1px solid var(--accent, #2563eb)"
                    : "1px solid var(--line, rgba(15, 23, 42, 0.12))",
                  background: active ? "var(--accent-soft, rgba(37, 99, 235, 0.10))" : "var(--bg-subtle, #f8fafc)",
                  color: active ? "var(--accent, #1d4ed8)" : "inherit",
                  cursor: "pointer",
                  fontWeight: active ? 600 : 500,
                }}
              >
                {item.labelJa}
              </button>
            );
          })}
        </div>

        <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
          <span>KV</span>
          <select
            aria-label="KVキャッシュ形式"
            value={kvFormat}
            onChange={(e) => setKvFormat(e.target.value as DesktopKvRequest)}
            style={{
              fontSize: 12,
              padding: "3px 8px",
              borderRadius: 8,
              border: "1px solid var(--line, rgba(15, 23, 42, 0.14))",
              background: "var(--bg-subtle, #f8fafc)",
              color: "inherit",
            }}
          >
            {KV_OPTIONS.map((opt) => (
              <option key={opt} value={opt}>
                {opt.toUpperCase()}
              </option>
            ))}
          </select>
        </label>

        <button
          type="button"
          data-testid="rx7800xt-lora-panel-toggle"
          aria-expanded={loraPanelOpen}
          onClick={() => setLoraPanelOpen((v) => !v)}
          style={{
            padding: "3px 9px",
            borderRadius: 999,
            border: config.loras.length > 0
              ? "1px solid var(--accent, #2563eb)"
              : "1px solid var(--line, rgba(15, 23, 42, 0.14))",
            background: config.loras.length > 0
              ? "var(--accent-soft, rgba(37, 99, 235, 0.10))"
              : "var(--bg-subtle, #f8fafc)",
            color: config.loras.length > 0 ? "var(--accent, #1d4ed8)" : "inherit",
            fontSize: 11,
            cursor: "pointer",
          }}
        >
          {config.loras.length > 0 ? `LoRA (${config.loras.length})` : "LoRA"}
        </button>

        <label
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: 4,
            marginLeft: "auto",
            cursor: "pointer",
          }}
        >
          <input
            type="checkbox"
            data-testid="rx7800xt-always-show-toggle"
            checked={alwaysShow}
            onChange={(e) => handleAlwaysShowToggle(e.target.checked)}
          />
          <span>常時表示</span>
        </label>
      </div>

      {/* Row 2: Sliders for 思考トークン上限 & Temperature + 1-click Extend Thinking */}
      <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 12 }}>
        <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <span>思考上限</span>
          <input
            type="range"
            aria-label="思考トークン上限"
            data-testid="rx7800xt-think-budget-slider"
            min={0}
            max={DESKTOP_THINK_BUDGET_SLIDER.max}
            step={DESKTOP_THINK_BUDGET_SLIDER.step}
            value={thinkBudget === 0 ? 0 : config.thinkBudget}
            onChange={(e) => {
              const v = Number(e.target.value);
              setThinkBudget(v <= 0 ? 0 : clampThinkBudget(v));
            }}
            style={{ width: 120 }}
          />
          <span style={{ minWidth: 58, fontVariantNumeric: "tabular-nums" }}>
            {thinkBudget === 0 ? "上限なし" : `${config.thinkBudget} tok`}
          </span>
        </label>

        <div style={{ display: "inline-flex", gap: 4 }}>
          <button
            type="button"
            data-testid="rx7800xt-extend-think-step"
            onClick={() => setThinkBudget(extendThinkingBudget(thinkBudget === 0 ? 512 : config.thinkBudget, "step"))}
            style={{
              padding: "3px 8px",
              borderRadius: 999,
              border: "1px solid var(--line, rgba(15, 23, 42, 0.14))",
              background: "var(--bg-subtle, #f8fafc)",
              color: "inherit",
              fontSize: 11,
              cursor: "pointer",
            }}
          >
            +512
          </button>
          <button
            type="button"
            data-testid="rx7800xt-extend-think-double"
            onClick={() => setThinkBudget(extendThinkingBudget(thinkBudget === 0 ? 512 : config.thinkBudget, "double"))}
            style={{
              padding: "3px 8px",
              borderRadius: 999,
              border: "1px solid var(--line, rgba(15, 23, 42, 0.14))",
              background: "var(--bg-subtle, #f8fafc)",
              color: "inherit",
              fontSize: 11,
              cursor: "pointer",
            }}
          >
            2倍
          </button>
        </div>

        <label style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          <span>Temp</span>
          <input
            type="range"
            aria-label="Temperature"
            data-testid="rx7800xt-temperature-slider"
            min={DESKTOP_TEMPERATURE_SLIDER.min}
            max={DESKTOP_TEMPERATURE_SLIDER.max}
            step={DESKTOP_TEMPERATURE_SLIDER.step}
            value={config.temperature}
            onChange={(e) => setTemperature(clampTemperature(Number(e.target.value)))}
            style={{ width: 96 }}
          />
          <span style={{ minWidth: 34, fontVariantNumeric: "tabular-nums" }}>
            {config.temperature.toFixed(2)}
          </span>
        </label>
      </div>

      {/* Optional Multi-LoRA Stack Panel (OS-Software JA + omp-v3 etc.) */}
      {loraPanelOpen && (
        <div
          data-testid="rx7800xt-lora-panel"
          style={{
            display: "flex",
            flexDirection: "column",
            gap: 6,
            padding: "8px 10px",
            borderRadius: 10,
            border: "1px solid var(--line, rgba(15, 23, 42, 0.12))",
            background: "var(--bg-subtle, #f8fafc)",
          }}
        >
          <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
            <div style={{ display: "inline-flex", flexWrap: "wrap", alignItems: "center", gap: 8 }}>
              <span style={{ fontWeight: 600 }}>マルチLoRAスタック（GGUF / .lhl 複数同時適用）</span>
              <span
                data-testid="rx7800xt-lora-synergy-badge"
                title={`有効LoRA ${loraSummary.activeCount}/${loras.length}件 / VRAM ~${loraVramMib}MiB (Q8_0: ~${q8_0VramMib}MiB) / 余剰VRAM ${vramHeadroomMib >= 0 ? `+${vramHeadroomMib}` : vramHeadroomMib}MiB / 干渉リスク ${interferenceRiskPct}% / 推奨 ${loraSynergy.recommendedMethod}/${loraSynergy.recommendedOutDtype}`}
                style={{
                  display: "inline-flex",
                  flexWrap: "wrap",
                  alignItems: "center",
                  gap: 6,
                  padding: "2px 8px",
                  borderRadius: 999,
                  border: "1px solid var(--accent, #2563eb)",
                  background: "var(--accent-soft, rgba(37, 99, 235, 0.10))",
                  color: "var(--accent, #1d4ed8)",
                  fontSize: 10.5,
                  fontWeight: 600,
                  fontVariantNumeric: "tabular-nums",
                }}
              >
                <span>
                  VRAM: ~{loraVramMib}MiB (Q8_0: ~{q8_0VramMib}MiB)
                </span>
                <span>|</span>
                <span>
                  余剰VRAM: {vramHeadroomMib >= 0 ? `+${vramHeadroomMib}` : vramHeadroomMib}MiB
                </span>
                <span>|</span>
                <span>干渉リスク: {interferenceRiskPct}%</span>
                <span>|</span>
                <span>
                  推奨: {loraSynergy.recommendedMethod}/{loraSynergy.recommendedOutDtype}
                </span>
              </span>
            </div>
            <div style={{ display: "inline-flex", flexWrap: "wrap", alignItems: "center", gap: 4 }}>
              <label
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: 4,
                  padding: "2px 7px",
                  borderRadius: 6,
                  border: loraAutoRoute
                    ? "1px solid var(--accent, #2563eb)"
                    : "1px solid var(--line, rgba(15, 23, 42, 0.16))",
                  background: loraAutoRoute
                    ? "var(--accent-soft, rgba(37, 99, 235, 0.12))"
                    : "var(--surface, #ffffff)",
                  color: loraAutoRoute ? "var(--accent, #1d4ed8)" : "inherit",
                  fontSize: 11,
                  fontWeight: loraAutoRoute ? 600 : 400,
                  cursor: "pointer",
                }}
              >
                <input
                  type="checkbox"
                  data-testid="rx7800xt-lora-auto-route-toggle"
                  aria-label="Auto-Router"
                  checked={loraAutoRoute}
                  onChange={(e) => handleLoraAutoRouteToggle(e.target.checked)}
                />
                <span>Auto-Router</span>
              </label>
              <button
                type="button"
                data-testid="rx7800xt-lora-add"
                onClick={handleAddLora}
                style={{
                  padding: "2px 8px",
                  borderRadius: 6,
                  border: "1px solid var(--line, rgba(15, 23, 42, 0.16))",
                  background: "var(--surface, #ffffff)",
                  color: "inherit",
                  fontSize: 11,
                  cursor: "pointer",
                }}
              >
                + 空行を追加
              </button>
              {loras.length > 0 && (
                <button
                  type="button"
                  data-testid="rx7800xt-lora-clear-all"
                  onClick={handleClearAllLoras}
                  style={{
                    padding: "2px 8px",
                    borderRadius: 6,
                    border: "1px solid var(--line, rgba(15, 23, 42, 0.16))",
                    background: "var(--surface, #ffffff)",
                    color: "inherit",
                    fontSize: 11,
                    cursor: "pointer",
                    opacity: 0.85,
                  }}
                >
                  全クリア
                </button>
              )}
            </div>
          </div>

          <div
            role="group"
            aria-label="タスク別クイックルート"
            data-testid="rx7800xt-lora-task-routes"
            style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 4 }}
          >
            <span style={{ fontSize: 11, opacity: 0.72, marginRight: 2 }}>タスク別ルート:</span>
            {LORA_TASK_ROUTE_OPTIONS.map((route) => {
              const active = activeTaskRouteId === route.id;
              return (
                <button
                  key={route.id}
                  type="button"
                  data-testid={`rx7800xt-lora-route-${route.id}`}
                  aria-pressed={active}
                  title={route.descriptionJa}
                  onClick={() => handleTaskRouteClick(route)}
                  style={{
                    padding: "2px 8px",
                    borderRadius: 999,
                    border: active
                      ? "1px solid var(--accent, #2563eb)"
                      : "1px solid var(--line, rgba(15, 23, 42, 0.16))",
                    background: active
                      ? "var(--accent-soft, rgba(37, 99, 235, 0.14))"
                      : "var(--surface, #ffffff)",
                    color: active ? "var(--accent, #1d4ed8)" : "inherit",
                    fontSize: 11,
                    fontWeight: active ? 600 : 500,
                    cursor: "pointer",
                  }}
                >
                  {route.label}
                </button>
              );
            })}
          </div>

          {loraStackPresets.length > 0 && (
            <div
              role="group"
              aria-label="おすすめLoRAスタック"
              data-testid="rx7800xt-lora-stack-presets"
              style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 4 }}
            >
              <span style={{ fontSize: 11, opacity: 0.72, marginRight: 2 }}>構成プリセット:</span>
              {loraStackPresets.map((stack) => {
                const active = isStackPresetActive(stack);
                const isRecommended = stack.id === "ja_fix_plus_omp_v3";
                const isFlagshipUncensored = stack.id === "ja_heretic_v3_omp_antislop";
                const isSuperLoraFlagship = stack.id === "all_in_one_super_lora";
                const highlighted = isSuperLoraFlagship || isFlagshipUncensored || isRecommended;
                const vramHint =
                  typeof stack.estimatedQ8_0VramMib === "number"
                    ? `${stack.estimatedVramMib} MiB FP16 / ${stack.estimatedQ8_0VramMib} MiB Q8_0`
                    : `~${stack.estimatedVramMib} MiB`;
                return (
                  <button
                    key={stack.id}
                    type="button"
                    data-testid={
                      isRecommended
                        ? "rx7800xt-lora-preset-ja-omp"
                        : `rx7800xt-lora-stack-${stack.id}`
                    }
                    data-stack-preset={stack.id}
                    aria-pressed={active}
                    title={`${stack.descriptionJa}（${vramHint}）`}
                    onClick={() => handleApplyStackPreset(stack)}
                    style={{
                      display: "inline-flex",
                      alignItems: "center",
                      gap: 5,
                      padding: "2px 8px",
                      borderRadius: 6,
                      border:
                        active || highlighted
                          ? "1px solid var(--accent, #2563eb)"
                          : "1px solid var(--line, rgba(15, 23, 42, 0.18))",
                      background: active
                        ? "var(--accent, #2563eb)"
                        : highlighted
                        ? "var(--accent-soft, rgba(37, 99, 235, 0.12))"
                        : "var(--surface, #ffffff)",
                      color: active
                        ? "#ffffff"
                        : highlighted
                        ? "var(--accent, #1d4ed8)"
                        : "inherit",
                      fontSize: 11,
                      fontWeight: active || highlighted ? 600 : 500,
                      cursor: "pointer",
                    }}
                  >
                    <span>
                      {highlighted ? "★ " : ""}
                      {stack.labelJa}
                    </span>
                    {isSuperLoraFlagship && (
                      <span
                        data-testid="rx7800xt-lora-super-metrics"
                        style={{
                          padding: "0 5px",
                          borderRadius: 999,
                          background: active
                            ? "rgba(255, 255, 255, 0.22)"
                            : "rgba(37, 99, 235, 0.12)",
                          fontSize: 10,
                          fontWeight: 600,
                          fontVariantNumeric: "tabular-nums",
                        }}
                      >
                        9-LoRA · 209.43 MiB Q8_0
                      </span>
                    )}
                    {isFlagshipUncensored && (
                      <span
                        data-testid="rx7800xt-lora-flagship-metrics"
                        style={{
                          padding: "0 5px",
                          borderRadius: 999,
                          background: active
                            ? "rgba(255, 255, 255, 0.22)"
                            : "rgba(37, 99, 235, 0.12)",
                          fontSize: 10,
                          fontWeight: 600,
                          fontVariantNumeric: "tabular-nums",
                        }}
                      >
                        2/208 refusals · 159.59 MiB Q8_0
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          )}

          {loraPresets.length > 0 && (
            <div
              role="group"
              aria-label="個別LoRAクイック追加"
              data-testid="rx7800xt-lora-quick-add"
              style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 4 }}
            >
              <span style={{ fontSize: 11, opacity: 0.72, marginRight: 2 }}>個別追加 (+α):</span>
              {loraPresets.map((preset) => {
                const alreadyAdded = presentLoraKeys.has(
                  normalizeLoraKey(preset.defaultFilename)
                );
                const chipLabel = formatLoraChipLabel(preset.labelJa);
                return (
                  <button
                    key={preset.id}
                    type="button"
                    data-testid={`rx7800xt-lora-add-${preset.id}`}
                    aria-pressed={alreadyAdded}
                    title={`${preset.labelJa} — ${preset.defaultFilename} (推奨倍率 ${clampLoraScale(
                      preset.scale
                    ).toFixed(2)} / 約${preset.estimatedVramMib} MiB)${
                      alreadyAdded ? "［追加済み］" : ""
                    }`}
                    onClick={() => handleQuickAddLoraPreset(preset)}
                    style={{
                      padding: "2px 8px",
                      borderRadius: 999,
                      border: alreadyAdded
                        ? "1px solid var(--accent, #2563eb)"
                        : "1px solid var(--line, rgba(15, 23, 42, 0.18))",
                      background: alreadyAdded
                        ? "var(--accent-soft, rgba(37, 99, 235, 0.12))"
                        : "var(--surface, #ffffff)",
                      color: alreadyAdded ? "var(--accent, #1d4ed8)" : "inherit",
                      fontSize: 11,
                      fontWeight: alreadyAdded ? 600 : 400,
                      cursor: alreadyAdded ? "default" : "pointer",
                    }}
                  >
                    {alreadyAdded ? `✓ ${chipLabel}` : `+ ${chipLabel}`}
                  </button>
                );
              })}
            </div>
          )}

          {doubleUncensoringConflict.hasConflict && (
            <div
              data-testid="rx7800xt-lora-double-uncensoring-warning"
              role="alert"
              style={{
                display: "flex",
                alignItems: "center",
                gap: 6,
                padding: "5px 8px",
                borderRadius: 6,
                border: "1px solid rgba(217, 119, 6, 0.55)",
                background: "rgba(245, 158, 11, 0.14)",
                color: "#b45309",
                fontSize: 11,
                fontWeight: 600,
              }}
            >
              <span aria-hidden="true">⚠</span>
              <span>{doubleUncensoringConflict.warningJa}</span>
            </div>
          )}

          {loras.length > 0 && (
            <div
              data-testid="rx7800xt-lora-vram-banner"
              role={loraWarnings.length > 0 ? "alert" : "status"}
              style={{
                display: "flex",
                flexDirection: "column",
                gap: 2,
                padding: "5px 8px",
                borderRadius: 6,
                border: loraWarnings.length > 0
                  ? "1px solid rgba(217, 119, 6, 0.45)"
                  : "1px solid var(--line, rgba(15, 23, 42, 0.12))",
                background: loraWarnings.length > 0
                  ? "rgba(245, 158, 11, 0.10)"
                  : "var(--surface, #ffffff)",
                fontSize: 11,
              }}
            >
              <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8 }}>
                <span style={{ fontWeight: 600, fontVariantNumeric: "tabular-nums" }}>
                  LoRA追加VRAM目安: ~{loraSummary.estimatedVramMib} MiB（有効 {loraSummary.activeCount}/{loras.length}件）
                </span>
                {safeCapMib > 0 && (
                  <span style={{ opacity: 0.82, fontVariantNumeric: "tabular-nums" }}>
                    合計ピーク目安: {projectedPeakWithLoraMib} / {safeCapMib} MiB
                  </span>
                )}
              </div>
              {loraWarnings.length > 0 && (
                <div style={{ color: "#b45309", fontWeight: 500 }}>
                  ⚠ {loraWarnings.join(" / ")}
                </div>
              )}
            </div>
          )}

          {loras.length === 0 ? (
            <div style={{ opacity: 0.72, fontSize: 11 }}>
              未設定（上の構成プリセットまたは個別LoRAチップから1クリックで重ね掛け可能）
            </div>
          ) : (
            loras.map((entry, idx) => {
              const badge = getLoraFormatBadge(entry.path);
              const isFirst = idx === 0;
              const isLast = idx === loras.length - 1;
              return (
                <div
                  key={idx}
                  data-testid={`rx7800xt-lora-row-${idx}`}
                  style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 6 }}
                >
                  <input
                    type="checkbox"
                    aria-label={`LoRA ${idx + 1} 有効`}
                    checked={entry.enabled}
                    onChange={(e) => handleUpdateLora(idx, { enabled: e.target.checked })}
                  />
                  <span
                    data-testid={`rx7800xt-lora-format-${idx}`}
                    title={badge.isSupported ? `対応形式 (${badge.label})` : "拡張子を .gguf または .lhl で確認してください"}
                    style={{
                      display: "inline-flex",
                      alignItems: "center",
                      justifyContent: "center",
                      minWidth: 42,
                      padding: "1px 5px",
                      borderRadius: 4,
                      border: badge.isSupported
                        ? "1px solid var(--accent, #2563eb)"
                        : "1px solid rgba(217, 119, 6, 0.55)",
                      background: badge.isSupported
                        ? "var(--surface, #ffffff)"
                        : "rgba(245, 158, 11, 0.14)",
                      color: badge.isSupported ? "var(--accent, #1d4ed8)" : "#b45309",
                      fontSize: 10,
                      fontWeight: 600,
                      whiteSpace: "nowrap",
                    }}
                  >
                    {badge.label}
                  </span>
                  <input
                    type="text"
                    aria-label={`LoRA ${idx + 1} パス`}
                    placeholder="/path/to/Qwen4-35B-A3B-omp-v3-lora-f16.gguf"
                    value={entry.path}
                    onChange={(e) => handleUpdateLora(idx, { path: e.target.value })}
                    style={{
                      flex: "1 1 220px",
                      minWidth: 160,
                      padding: "3px 6px",
                      borderRadius: 6,
                      border: "1px solid var(--line, rgba(15, 23, 42, 0.16))",
                      background: "var(--surface, #ffffff)",
                      color: "inherit",
                      fontSize: 11,
                    }}
                  />
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                    <span style={{ fontSize: 11 }}>倍率</span>
                    <input
                      type="range"
                      aria-label={`LoRA ${idx + 1} 倍率`}
                      min={DESKTOP_LORA_SCALE_SLIDER.min}
                      max={DESKTOP_LORA_SCALE_SLIDER.max}
                      step={DESKTOP_LORA_SCALE_SLIDER.step}
                      value={entry.scale}
                      onChange={(e) => {
                        const nextScale = clampLoraScale(Number(e.target.value));
                        handleUpdateLora(idx, { scale: nextScale });
                        onLoraScaleChange?.(idx, nextScale);
                      }}
                      style={{ width: 68 }}
                    />
                    <span style={{ minWidth: 28, fontSize: 11, fontVariantNumeric: "tabular-nums" }}>
                      {entry.scale.toFixed(2)}
                    </span>
                  </label>
                  <div style={{ display: "inline-flex", alignItems: "center", gap: 2 }}>
                    <button
                      type="button"
                      data-testid={`rx7800xt-lora-up-${idx}`}
                      aria-label={`LoRA ${idx + 1} を上へ移動`}
                      disabled={isFirst}
                      onClick={() => handleMoveLora(idx, -1)}
                      style={{
                        padding: "1px 5px",
                        borderRadius: 4,
                        border: "1px solid var(--line, rgba(15, 23, 42, 0.16))",
                        background: "var(--surface, #ffffff)",
                        color: "inherit",
                        fontSize: 11,
                        cursor: isFirst ? "not-allowed" : "pointer",
                        opacity: isFirst ? 0.4 : 1,
                      }}
                    >
                      ↑
                    </button>
                    <button
                      type="button"
                      data-testid={`rx7800xt-lora-down-${idx}`}
                      aria-label={`LoRA ${idx + 1} を下へ移動`}
                      disabled={isLast}
                      onClick={() => handleMoveLora(idx, 1)}
                      style={{
                        padding: "1px 5px",
                        borderRadius: 4,
                        border: "1px solid var(--line, rgba(15, 23, 42, 0.16))",
                        background: "var(--surface, #ffffff)",
                        color: "inherit",
                        fontSize: 11,
                        cursor: isLast ? "not-allowed" : "pointer",
                        opacity: isLast ? 0.4 : 1,
                      }}
                    >
                      ↓
                    </button>
                  </div>
                  <button
                    type="button"
                    aria-label={`LoRA ${idx + 1} を削除`}
                    onClick={() => handleRemoveLora(idx)}
                    style={{
                      padding: "1px 6px",
                      borderRadius: 4,
                      border: "1px solid var(--line, rgba(15, 23, 42, 0.16))",
                      background: "var(--surface, #ffffff)",
                      color: "inherit",
                      fontSize: 11,
                      cursor: "pointer",
                    }}
                  >
                    ×
                  </button>
                </div>
              );
            })
          )}

          {loraSummary.activeCount > 0 && loraCliPreview && (
            <div
              data-testid="rx7800xt-lora-cli-preview"
              style={{
                display: "flex",
                alignItems: "center",
                gap: 6,
                padding: "4px 8px",
                borderRadius: 6,
                border: "1px solid var(--line, rgba(15, 23, 42, 0.12))",
                background: "var(--surface, #ffffff)",
                fontSize: 11,
              }}
            >
              <code
                title={loraCliPreview}
                style={{
                  flex: "1 1 auto",
                  minWidth: 0,
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                  fontFamily: "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
                  fontSize: 10.5,
                  opacity: 0.9,
                }}
              >
                {loraCliPreview}
              </code>
              <button
                type="button"
                data-testid="rx7800xt-lora-cli-copy"
                aria-label="STRATA_MIX_LORAS をコピー"
                onClick={handleCopyLoraCli}
                style={{
                  flexShrink: 0,
                  padding: "2px 8px",
                  borderRadius: 5,
                  border: loraCliCopied
                    ? "1px solid var(--accent, #2563eb)"
                    : "1px solid var(--line, rgba(15, 23, 42, 0.16))",
                  background: loraCliCopied
                    ? "var(--accent-soft, rgba(37, 99, 235, 0.12))"
                    : "var(--bg-subtle, #f8fafc)",
                  color: loraCliCopied ? "var(--accent, #1d4ed8)" : "inherit",
                  fontSize: 11,
                  cursor: "pointer",
                  whiteSpace: "nowrap",
                }}
              >
                {loraCliCopied ? "コピー済" : "コピー"}
              </button>
            </div>
          )}

          <div
            data-testid="rx7800xt-super-lora-cli"
            style={{
              display: "flex",
              alignItems: "center",
              gap: 6,
              padding: "4px 8px",
              borderRadius: 6,
              border: "1px solid var(--accent, #2563eb)",
              background: "var(--accent-soft, rgba(37, 99, 235, 0.08))",
              fontSize: 11,
            }}
          >
            <span
              style={{
                flexShrink: 0,
                fontWeight: 600,
                color: "var(--accent, #1d4ed8)",
                whiteSpace: "nowrap",
              }}
            >
              ★ Super-LoRA KnOTS Q8_0 (1ファイル生成):
            </span>
            <code
              title={superLoraCliCommand}
              style={{
                flex: "1 1 auto",
                minWidth: 0,
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
                fontFamily: "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
                fontSize: 10.5,
                opacity: 0.92,
              }}
            >
              {superLoraCliCommand}
            </code>
            <button
              type="button"
              data-testid="rx7800xt-super-lora-copy"
              aria-label="Super-LoRA 生成コマンドをコピー"
              onClick={handleCopySuperLoraCommand}
              style={{
                flexShrink: 0,
                padding: "2px 8px",
                borderRadius: 5,
                border: superLoraCmdCopied
                  ? "1px solid var(--accent, #2563eb)"
                  : "1px solid var(--line, rgba(15, 23, 42, 0.18))",
                background: superLoraCmdCopied
                  ? "var(--accent, #2563eb)"
                  : "var(--surface, #ffffff)",
                color: superLoraCmdCopied ? "#ffffff" : "inherit",
                fontSize: 11,
                fontWeight: 600,
                cursor: "pointer",
                whiteSpace: "nowrap",
              }}
            >
              {superLoraCmdCopied ? "コピー済" : "コマンドコピー"}
            </button>
          </div>

          <div
            data-testid="rx7800xt-auto-tune-super-lora-cli"
            style={{
              display: "flex",
              alignItems: "center",
              gap: 6,
              padding: "4px 8px",
              borderRadius: 6,
              border: "1px solid var(--line, rgba(15, 23, 42, 0.16))",
              background: "var(--surface, #ffffff)",
              fontSize: 11,
            }}
          >
            <span
              style={{
                flexShrink: 0,
                fontWeight: 600,
                color: "var(--accent, #1d4ed8)",
                whiteSpace: "nowrap",
              }}
            >
              Auto-Tune Super-LoRA (自動最適化):
            </span>
            <code
              title={autoTuneSuperLoraCliCommand}
              style={{
                flex: "1 1 auto",
                minWidth: 0,
                overflow: "hidden",
                textOverflow: "ellipsis",
                whiteSpace: "nowrap",
                fontFamily: "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
                fontSize: 10.5,
                opacity: 0.92,
              }}
            >
              {autoTuneSuperLoraCliCommand}
            </code>
            <button
              type="button"
              data-testid="rx7800xt-auto-tune-super-lora-copy"
              aria-label="Auto-Tune Super-LoRA コマンドをコピー"
              onClick={handleCopyAutoTuneSuperLoraCommand}
              style={{
                flexShrink: 0,
                padding: "2px 8px",
                borderRadius: 5,
                border: autoTuneSuperLoraCmdCopied
                  ? "1px solid var(--accent, #2563eb)"
                  : "1px solid var(--line, rgba(15, 23, 42, 0.18))",
                background: autoTuneSuperLoraCmdCopied
                  ? "var(--accent, #2563eb)"
                  : "var(--bg-subtle, #f8fafc)",
                color: autoTuneSuperLoraCmdCopied ? "#ffffff" : "inherit",
                fontSize: 11,
                fontWeight: 600,
                cursor: "pointer",
                whiteSpace: "nowrap",
              }}
            >
              {autoTuneSuperLoraCmdCopied ? "コピー済" : "コマンドコピー"}
            </button>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <button
                type="button"
                data-testid="rx7800xt-lora-merge-helper-toggle"
                aria-expanded={mergeHelperOpen}
                onClick={() => setMergeHelperOpen((v) => !v)}
                style={{
                  padding: "2px 8px",
                  borderRadius: 6,
                  border: "1px solid var(--line, rgba(15, 23, 42, 0.16))",
                  background: "var(--surface, #ffffff)",
                  color: "inherit",
                  fontSize: 11,
                  cursor: "pointer",
                }}
              >
                {mergeHelperOpen ? "▾ " : "▸ "}直交マージ / Q8_0 圧縮コマンド
              </button>
            </div>
            {mergeHelperOpen && (
              <div
                data-testid="rx7800xt-lora-merge-helper"
                style={{
                  display: "flex",
                  flexDirection: "column",
                  gap: 6,
                  padding: "6px 8px",
                  borderRadius: 6,
                  border: "1px solid var(--line, rgba(15, 23, 42, 0.12))",
                  background: "var(--surface, #ffffff)",
                  fontSize: 11,
                }}
              >
                <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8 }}>
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                    <span>手法:</span>
                    <select
                      aria-label="マージ手法"
                      data-testid="rx7800xt-lora-merge-method"
                      value={mergeMethod}
                      onChange={(e) => setMergeMethod(e.target.value as LoraMergeMethod)}
                      style={{
                        fontSize: 11,
                        padding: "2px 6px",
                        borderRadius: 5,
                        border: "1px solid var(--line, rgba(15, 23, 42, 0.16))",
                        background: "var(--bg-subtle, #f8fafc)",
                        color: "inherit",
                      }}
                    >
                      <option value="knots">★ knots (Flagship Order-Independent Super-LoRA)</option>
                      <option value="orthogonal">orthogonal (Gram-Schmidt)</option>
                      <option value="ties">ties (TIES-Merging)</option>
                    </select>
                  </label>
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      data-testid="rx7800xt-lora-merge-q8"
                      checked={mergeQ8}
                      onChange={(e) => setMergeQ8(e.target.checked)}
                    />
                    <span>Q8_0 圧縮 (~47% VRAM削減)</span>
                  </label>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  <code
                    title={loraMergeCommand}
                    style={{
                      flex: "1 1 auto",
                      minWidth: 0,
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                      fontFamily: "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
                      fontSize: 10.5,
                      opacity: 0.9,
                    }}
                  >
                    {loraMergeCommand}
                  </code>
                  <button
                    type="button"
                    data-testid="rx7800xt-lora-merge-copy"
                    aria-label="直交マージコマンドをコピー"
                    onClick={handleCopyMergeCommand}
                    style={{
                      flexShrink: 0,
                      padding: "2px 8px",
                      borderRadius: 5,
                      border: mergeCmdCopied
                        ? "1px solid var(--accent, #2563eb)"
                        : "1px solid var(--line, rgba(15, 23, 42, 0.16))",
                      background: mergeCmdCopied
                        ? "var(--accent-soft, rgba(37, 99, 235, 0.12))"
                        : "var(--bg-subtle, #f8fafc)",
                      color: mergeCmdCopied ? "var(--accent, #1d4ed8)" : "inherit",
                      fontSize: 11,
                      cursor: "pointer",
                      whiteSpace: "nowrap",
                    }}
                  >
                    {mergeCmdCopied ? "コピー済" : "コピー"}
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Row 3: Remembered last-loaded model + VRAM/0-SSD summary badge */}
      <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8 }}>
        {rememberedModel && (
          <div
            data-testid="rx7800xt-remembered-model"
            style={{ display: "inline-flex", alignItems: "center", gap: 6, opacity: 0.92 }}
          >
            <span>前回モデル: {rememberedModel.name}</span>
            {!isRememberedCurrentlyLoaded && onReloadRememberedModel && (
              <button
                type="button"
                data-testid="rx7800xt-reload-remembered-model"
                onClick={() => onReloadRememberedModel(rememberedModel)}
                style={{ padding: "2px 7px", borderRadius: 5, fontSize: 11, cursor: "pointer" }}
              >
                再ロード
              </button>
            )}
            <button
              type="button"
              aria-label="記憶済みモデルをクリア"
              onClick={handleForgetModel}
              style={{ padding: "1px 5px", borderRadius: 4, fontSize: 11, cursor: "pointer" }}
            >
              ×
            </button>
          </div>
        )}

        <span
          data-testid="rx7800xt-mix-summary-badge"
          title={`ピーク予測 ${config.budget.estimatedPeakMib} / ${config.budget.safeCapMib} MiB (MTP: ${config.mtpMode})`}
          style={{ opacity: 0.85, marginLeft: "auto" }}
        >
          {thinkBudget === 0
            ? config.summaryBadgeJa.replace(/思考:\d+/, "思考:上限なし")
            : config.summaryBadgeJa}
        </span>
      </div>
    </div>
  );
};

export default Rx7800XtMixDesktopBar;
