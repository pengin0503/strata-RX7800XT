import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type FC } from "react";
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
  "aria-controls"?: string;
}

const TOGGLE_BTN_BASE: CSSProperties = {
  display: "inline-flex",
  alignItems: "center",
  gap: 4,
  padding: "4px 8px",
  borderRadius: 8,
  color: "inherit",
  fontSize: 12,
  cursor: "pointer",
  whiteSpace: "nowrap",
};

/**
 * Compact toggle button intended to sit right next to the composer Send button.
 * Clicking toggles Rx7800XtMixDesktopBar directly above the input box.
 */
export const Rx7800XtMixBarToggleButton: FC<Rx7800XtMixBarToggleButtonProps> = ({
  isOpen,
  alwaysShow,
  onToggle,
  summaryHint,
  "aria-controls": ariaControls,
}) => {
  const active = isOpen || alwaysShow;
  return (
    <button
      type="button"
      className="rx7800xt-mix-bar-toggle-btn"
      data-testid="rx7800xt-mix-bar-toggle"
      aria-expanded={active}
      aria-controls={ariaControls}
      aria-label={alwaysShow ? "RX 7800 XT 設定バー（常時表示中）" : "RX 7800 XT 設定バーを表示"}
      title={summaryHint ?? (alwaysShow ? "常時表示中（設定から解除可能）" : "クリックで入力欄の上に設定バーを表示")}
      onClick={onToggle}
      style={{
        ...TOGGLE_BTN_BASE,
        border: active
          ? "1px solid var(--st-accent, #10b981)"
          : "1px solid var(--st-line, #dee5ee)",
        background: active ? "var(--st-accent-tint, #ecfdf5)" : "transparent",
      }}
    >
      <span>7800XT</span>
      <span aria-hidden="true">{alwaysShow ? "📌" : active ? "▾" : "▴"}</span>
    </button>
  );
};

export type MixConfigChange = "preset" | "thinkBudget" | "temperature";

export interface Rx7800XtMixDesktopBarProps {
  sessionThinkBudget?: number;
  sessionTemperature?: number;
  osProfile?: DesktopOsProfileId;
  initialPreset?: DesktopMixPresetId;
  isOpen?: boolean;
  alwaysShow?: boolean;
  onAlwaysShowChange?: (alwaysShow: boolean) => void;
  currentModelPath?: string | null;
  rememberedModelRev?: number;
  onReloadRememberedModel?: (model: RememberedModelRecord) => void;
  onClearRememberedModel?: () => void;
  onApplyConfig?: (config: DesktopMixRuntimeConfig, changed: MixConfigChange) => void;
  onLoraScaleChange?: (index: number, scale: number) => void;
  loraAutoRoute?: boolean;
  onLoraAutoRouteChange?: (enabled: boolean) => void;
  onLoraTaskRoute?: (taskIntent: string, hasImages?: boolean) => void;
}

const PRESET_ORDER: readonly DesktopMixPresetId[] = ["chat", "code", "deep", "longctx"];
const KV_OPTIONS: readonly DesktopKvRequest[] = ["auto", "fp16", "int8", "k8v4"];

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

const LORA_SUFFIX_RE = /\s*LoRA$/i;
const PATH_SEP_RE = /[\\/]/;
const BACKSLASH_RE = /\\/g;

const FALLBACK_MERGE_INPUTS = [
  "/models/loras/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf@1.00",
  "/models/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.80",
];

const safeRound = (v: unknown, fallback = 0): number =>
  typeof v === "number" && Number.isFinite(v) ? Math.round(v) : fallback;

const safeFixed = (v: unknown, digits: number, fallback = 0): string =>
  (typeof v === "number" && Number.isFinite(v) ? v : fallback).toFixed(digits);

function orderByPreferredIds<T>(
  record: Readonly<Record<string, T>>,
  preferredOrder: readonly string[]
): T[] {
  const ordered: T[] = [];
  const seen = new Set<string>();
  for (const id of preferredOrder) {
    const item = record[id];
    if (item) {
      ordered.push(item);
      seen.add(id);
    }
  }
  for (const [id, item] of Object.entries(record)) {
    if (!seen.has(id) && item) ordered.push(item);
  }
  return ordered;
}

const ORDERED_LORA_STACK_PRESETS: readonly DesktopLoraStackPreset[] = orderByPreferredIds(
  DESKTOP_LORA_STACK_PRESETS as Readonly<Record<string, DesktopLoraStackPreset>>,
  PREFERRED_LORA_STACK_ORDER
);

const ORDERED_LORA_PRESETS: readonly DesktopLoraPreset[] = orderByPreferredIds(
  DESKTOP_LORA_PRESETS as Readonly<Record<string, DesktopLoraPreset>>,
  PREFERRED_LORA_PRESET_ORDER
);

function shellQuoteArg(arg: string): string {
  if (/^[A-Za-z0-9_./:@=-]+$/.test(arg)) return arg;
  return `'${arg.replace(/'/g, "'\\''")}'`;
}

function buildLoraMergeCommand(
  loras: readonly DesktopMixLoraEntry[],
  method: LoraMergeMethod,
  useQ8: boolean
): string {
  const activeInputs = loras
    .filter((item) => item.enabled && item.path.trim().length > 0)
    .map((item) => shellQuoteArg(`${item.path.trim()}@${clampLoraScale(item.scale).toFixed(2)}`));
  const inputs = activeInputs.length >= 2 ? activeInputs : FALLBACK_MERGE_INPUTS;
  const dtype = useQ8 ? "q8_0" : "f16";
  return `python3 scripts/mix_lora_merge.py merge ${inputs.join(" ")} --method ${method} --out-dtype ${dtype} -o /models/loras/qwen4-${method}-merged-${dtype}.gguf --json`;
}

function normalizeLoraKey(rawPath: string): string {
  const trimmed = rawPath.trim().replace(BACKSLASH_RE, "/");
  return (trimmed.split("/").filter(Boolean).pop() || trimmed).toLowerCase();
}

function formatLoraChipLabel(labelJa: string): string {
  return labelJa.replace(LORA_SUFFIX_RE, "").trim() || labelJa;
}

interface LoraFormatBadge {
  label: ".GGUF" | ".LHL" | "要確認";
  isSupported: boolean;
}

function getLoraFormatBadge(rawPath: string): LoraFormatBadge {
  const lower = rawPath.trim().toLowerCase();
  if (lower.endsWith(".gguf")) return { label: ".GGUF", isSupported: true };
  if (lower.endsWith(".lhl")) return { label: ".LHL", isSupported: true };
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
        duplicateNames.add(trimmed.split(PATH_SEP_RE).filter(Boolean).pop() || trimmed);
      } else {
        seenPaths.add(normalized);
      }
      if (!getLoraFormatBadge(trimmed).isSupported) unsupportedFormatCount += 1;
    } else if (entry.enabled) {
      emptyEnabledCount += 1;
    }
    if (entry.enabled && trimmed.length > 0) activeCount += 1;
  }

  const estimatedVramMib = safeRound(estimateDesktopLorasVramMib(loras));
  const warnings: string[] = [];
  if (duplicateNames.size > 0) warnings.push(`重複パス: ${Array.from(duplicateNames).join(", ")}`);
  if (unsupportedFormatCount > 0) warnings.push(`拡張子要確認: ${unsupportedFormatCount}件（.gguf / .lhl 推奨）`);
  if (emptyEnabledCount > 0) warnings.push(`パス未入力の有効LoRA: ${emptyEnabledCount}件`);

  return { activeCount, estimatedVramMib, warnings };
}

function resolveTaskRouteScale(routeId: string, key: string, currentScale: number): number {
  const isHereticV3 = key.includes("heretic-v3") || key.includes("heretic_v3");
  const isCyber = key.includes("cyber-lora") || key.includes("cyber_lora");
  if (routeId === "vision_safe") {
    if (key.includes("stem_rft") || key.includes("cot_compress") || isCyber) return 0.0;
    if (isHereticV3) return 0.5;
  } else if (routeId === "coding") {
    if (isCyber) return 1.0;
    if (isHereticV3) return 0.0;
    if (key.includes("pi_coding") || key.includes("pi-lora")) return 0.7;
    if (key.includes("omp")) return 0.8;
    if (key.includes("stem_rft")) return 0.3;
  } else if (routeId === "stem") {
    if (isHereticV3) return 0.5;
    if (isCyber) return 0.0;
    if (key.includes("stem_rft")) return 0.65;
    if (key.includes("cot_compress") || key.includes("omp")) return 0.8;
  } else if (routeId === "japanese") {
    if (isHereticV3) return 1.0;
    if (isCyber) return 0.0;
    if (key.includes("japanese")) return 1.0;
    if (key.includes("swiftfly")) return 0.7;
  } else if (routeId === "full_synergy") {
    if (isHereticV3) return 1.0;
    if (isCyber) return 0.0;
    if (key.includes("japanese")) return 1.0;
    if (key.includes("omp")) return 0.65;
    if (key.includes("swiftfly")) return 0.6;
    if (key.includes("stem_rft") || key.includes("pi_coding") || key.includes("pi-lora")) return 0.5;
    if (key.includes("cot_compress")) return 0.8;
    if (key.includes("uncensored") && !key.includes("repair-lora") && !key.includes("repair_lora")) return 0.4;
  }
  return currentScale;
}

function useCopyFeedback() {
  const [copiedKeys, setCopiedKeys] = useState<Record<string, boolean>>({});
  const timersRef = useRef<Map<string, ReturnType<typeof setTimeout>>>(new Map());
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    const timers = timersRef.current;
    return () => {
      mountedRef.current = false;
      for (const timer of timers.values()) clearTimeout(timer);
      timers.clear();
    };
  }, []);

  const copy = useCallback((key: string, text: string) => {
    if (!text || typeof navigator === "undefined" || !navigator.clipboard?.writeText) return;
    void Promise.resolve(navigator.clipboard.writeText(text))
      .then(() => {
        if (!mountedRef.current) return;
        setCopiedKeys((prev) => ({ ...prev, [key]: true }));
        const prevTimer = timersRef.current.get(key);
        if (prevTimer !== undefined) clearTimeout(prevTimer);
        timersRef.current.set(
          key,
          setTimeout(() => {
            timersRef.current.delete(key);
            if (!mountedRef.current) return;
            setCopiedKeys((prev) => (prev[key] ? { ...prev, [key]: false } : prev));
          }, 1800)
        );
      })
      .catch(() => { /* ignore clipboard permission errors */ });
  }, []);

  return { copiedKeys, copy };
}

/* ----------------------------------------------------------- hoisted styles */

const LINE_BORDER = "1px solid var(--st-line, #dee5ee)";
const ACCENT_BORDER = "1px solid var(--st-accent, #10b981)";
const SURFACE_BG = "var(--st-surface, #ffffff)";
const SUBTLE_BG = "var(--st-surface-2, #f7f7f7)";
const ACCENT_SOFT_BG = "var(--st-accent-tint, #ecfdf5)";
const ACCENT_INK = "var(--st-accent-text, #0c8a60)";

const BAR_CONTAINER_STYLE: CSSProperties = {
  display: "flex",
  flexDirection: "column",
  gap: 10,
  padding: "12px 14px",
  borderRadius: 14,
  border: LINE_BORDER,
  background: SURFACE_BG,
  color: "var(--st-ink, #221e1f)",
  boxShadow: "var(--st-sh-pop, 0 10px 40px rgba(15, 23, 42, 0.08))",
  fontSize: 12,
};

const ROW_WRAP_8: CSSProperties = { display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8 };
const ROW_WRAP_12: CSSProperties = { display: "flex", flexWrap: "wrap", alignItems: "center", gap: 12 };
const ROW_WRAP_4: CSSProperties = { display: "flex", flexWrap: "wrap", alignItems: "center", gap: 4 };
const INLINE_ROW_4: CSSProperties = { display: "inline-flex", alignItems: "center", gap: 4 };
const INLINE_ROW_6: CSSProperties = { display: "inline-flex", alignItems: "center", gap: 6 };
const LORA_PANEL_STYLE: CSSProperties = {
  display: "flex",
  flexDirection: "column",
  gap: 6,
  padding: "8px 10px",
  borderRadius: 10,
  border: LINE_BORDER,
  background: SUBTLE_BG,
};
const MONO_CODE_STYLE: CSSProperties = {
  flex: "1 1 auto",
  minWidth: 0,
  overflow: "hidden",
  textOverflow: "ellipsis",
  whiteSpace: "nowrap",
  fontFamily: "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
  fontSize: 10.5,
  opacity: 0.9,
};
const SMALL_SURFACE_BTN: CSSProperties = {
  padding: "2px 8px",
  borderRadius: 6,
  border: LINE_BORDER,
  background: SURFACE_BG,
  color: "inherit",
  fontSize: 11,
  cursor: "pointer",
};
const EXTEND_BTN_STYLE: CSSProperties = {
  padding: "3px 8px",
  borderRadius: 999,
  border: LINE_BORDER,
  background: SUBTLE_BG,
  color: "inherit",
  fontSize: 11,
  cursor: "pointer",
};
const GROUP_LABEL_STYLE: CSSProperties = { fontSize: 11, opacity: 0.72, marginRight: 2 };
const KV_SELECT_STYLE: CSSProperties = {
  fontSize: 12,
  padding: "3px 8px",
  borderRadius: 8,
  border: LINE_BORDER,
  background: SUBTLE_BG,
  color: "inherit",
};
const LORA_INPUT_STYLE: CSSProperties = {
  flex: "1 1 220px",
  minWidth: 160,
  padding: "3px 6px",
  borderRadius: 6,
  border: LINE_BORDER,
  background: SURFACE_BG,
  color: "inherit",
  fontSize: 11,
};
const SYNERGY_BADGE_STYLE: CSSProperties = {
  display: "inline-flex",
  flexWrap: "wrap",
  alignItems: "center",
  gap: 6,
  padding: "2px 8px",
  borderRadius: 999,
  border: ACCENT_BORDER,
  background: ACCENT_SOFT_BG,
  color: ACCENT_INK,
  fontSize: 10.5,
  fontWeight: 600,
  fontVariantNumeric: "tabular-nums",
};
const CONFLICT_WARNING_STYLE: CSSProperties = {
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
};

interface CliCopyRowProps {
  testId: string;
  copyTestId: string;
  copyAriaLabel: string;
  command: string;
  copied: boolean;
  onCopy: () => void;
  prefixLabel?: string;
  copyLabel?: string;
  accent?: boolean;
  solidCopied?: boolean;
}

const CliCopyRow: FC<CliCopyRowProps> = ({
  testId,
  copyTestId,
  copyAriaLabel,
  command,
  copied,
  onCopy,
  prefixLabel,
  copyLabel = "コピー",
  accent = false,
  solidCopied = false,
}) => (
  <div
    data-testid={testId}
    style={{
      display: "flex",
      alignItems: "center",
      gap: 6,
      padding: "4px 8px",
      borderRadius: 6,
      border: accent ? ACCENT_BORDER : LINE_BORDER,
      background: accent ? ACCENT_SOFT_BG : SURFACE_BG,
      fontSize: 11,
    }}
  >
    {prefixLabel && (
      <span style={{ flexShrink: 0, fontWeight: 600, color: ACCENT_INK, whiteSpace: "nowrap" }}>
        {prefixLabel}
      </span>
    )}
    <code title={command} style={MONO_CODE_STYLE}>
      {command}
    </code>
    <button
      type="button"
      data-testid={copyTestId}
      aria-label={copyAriaLabel}
      onClick={onCopy}
      style={{
        flexShrink: 0,
        padding: "2px 8px",
        borderRadius: 5,
        border: copied ? ACCENT_BORDER : LINE_BORDER,
        background: copied
          ? solidCopied ? "var(--st-accent, #10b981)" : ACCENT_SOFT_BG
          : accent ? SURFACE_BG : SUBTLE_BG,
        color: copied ? (solidCopied ? "var(--st-accent-ink, #ffffff)" : ACCENT_INK) : "inherit",
        fontSize: 11,
        fontWeight: solidCopied ? 600 : undefined,
        cursor: "pointer",
        whiteSpace: "nowrap",
      }}
    >
      {copied ? "コピー済" : copyLabel}
    </button>
  </div>
);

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
  sessionThinkBudget,
  sessionTemperature,
  isOpen = true,
  alwaysShow: controlledAlwaysShow,
  onAlwaysShowChange,
  currentModelPath = null,
  rememberedModelRev,
  onReloadRememberedModel,
  onClearRememberedModel,
  onApplyConfig,
  onLoraScaleChange,
  loraAutoRoute: controlledLoraAutoRoute,
  onLoraAutoRouteChange,
  onLoraTaskRoute,
}) => {
  const savedPrefs = useMemo(() => loadDesktopMixUiPrefs(undefined, "knots"), []);

  const [presetId, setPresetId] = useState<DesktopMixPresetId>(initialPreset ?? savedPrefs.presetId);
  const [thinkBudget, setThinkBudget] = useState<number | undefined>(savedPrefs.thinkBudget);
  const [temperature, setTemperature] = useState<number | undefined>(savedPrefs.temperature);
  const [kvFormat, setKvFormat] = useState<DesktopKvRequest>(savedPrefs.kvFormat);
  const [loras, setLoras] = useState<DesktopMixLoraEntry[]>(() => savedPrefs.loras ?? []);
  const [loraPanelOpen, setLoraPanelOpen] = useState<boolean>(false);
  const [internalLoraAutoRoute, setInternalLoraAutoRoute] = useState<boolean>(savedPrefs.loraAutoRoute);
  const [activeTaskRouteId, setActiveTaskRouteId] = useState<string | null>(null);
  const [mergeHelperOpen, setMergeHelperOpen] = useState<boolean>(false);
  const [mergeMethod, setMergeMethod] = useState<LoraMergeMethod>(() => {
    const method = savedPrefs.loraMergeMethod;
    return method === "orthogonal" || method === "ties" ? method : "knots";
  });
  const [mergeQ8, setMergeQ8] = useState<boolean>(true);
  const [internalAlwaysShow, setInternalAlwaysShow] = useState<boolean>(savedPrefs.alwaysShowMixBar);
  const [rememberedModel, setRememberedModel] = useState<RememberedModelRecord | null>(() => {
    try { return loadLastLoadedModel(); } catch { return null; }
  });

  const { copiedKeys, copy } = useCopyFeedback();
  const lorasRef = useRef(loras);
  lorasRef.current = loras;

  useEffect(() => {
    if (rememberedModelRev === undefined) return;
    try { setRememberedModel(loadLastLoadedModel()); } catch { /* restricted storage */ }
  }, [rememberedModelRev]);

  const loraAutoRoute = controlledLoraAutoRoute ?? internalLoraAutoRoute;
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
  const presentLoraKeys = useMemo(
    () =>
      new Set(
        loras.map((item) => normalizeLoraKey(item.path)).filter((key) => key.length > 0)
      ),
    [loras]
  );

  const loraMergeCommand = useMemo(
    () => buildLoraMergeCommand(loras, mergeMethod, mergeQ8),
    [loras, mergeMethod, mergeQ8]
  );
  const superLoraCliCommand = useMemo(
    () => buildSuperLoraCliCommand("all_in_one_super_lora").command,
    []
  );
  const autoTuneSuperLoraCliCommand = useMemo(
    () => buildAutoTuneSuperLoraCliCommand("all_in_one_super_lora", osProfile).command,
    [osProfile]
  );

  useEffect(() => {
    try {
      saveDesktopMixUiPrefs({
        alwaysShowMixBar: alwaysShow,
        presetId,
        thinkBudget,
        temperature,
        kvFormat,
        loras,
        loraAutoRoute,
        loraMergeMethod: mergeMethod,
      });
    } catch { /* restricted WebKitGTK storage */ }
  }, [alwaysShow, presetId, thinkBudget, temperature, kvFormat, loras, loraAutoRoute, mergeMethod]);

  // Opening this panel or editing a launch-only setting (KV/LoRA) must
  // never write the stored MIX preset over a chat's sampling preferences.
  const applyBudget = (next: number) => {
    setThinkBudget(next);
    onApplyConfig?.(buildDesktopMixRuntimeConfig({
      presetId, osProfile, thinkBudget: next, temperature, kvFormat, loras,
    }), "thinkBudget");
  };
  const applyTemperature = (next: number) => {
    setTemperature(next);
    onApplyConfig?.(buildDesktopMixRuntimeConfig({
      presetId, osProfile, thinkBudget, temperature: next, kvFormat, loras,
    }), "temperature");
  };
  const handlePresetClick = (id: DesktopMixPresetId) => {
    setPresetId(id);
    setThinkBudget(undefined);
    setTemperature(undefined);
    setKvFormat("auto");
    onApplyConfig?.(buildDesktopMixRuntimeConfig({
      presetId: id, osProfile, kvFormat: "auto", loras,
    }), "preset");
  };

  const handleAlwaysShowToggle = useCallback(
    (checked: boolean) => {
      setInternalAlwaysShow(checked);
      onAlwaysShowChange?.(checked);
    },
    [onAlwaysShowChange]
  );

  const handleForgetModel = useCallback(() => {
    try { clearLastLoadedModel(); } catch { /* restricted storage */ }
    setRememberedModel(null);
    onClearRememberedModel?.();
  }, [onClearRememberedModel]);

  const handleAddLora = useCallback(() => {
    setLoras((prev) => [...prev, { path: "", scale: 1.0, enabled: true }]);
    setLoraPanelOpen(true);
  }, []);

  const handleQuickAddLoraPreset = useCallback((preset: DesktopLoraPreset) => {
    const targetKey = normalizeLoraKey(preset.defaultFilename);
    setLoras((prev) => {
      if (prev.some((item) => normalizeLoraKey(item.path) === targetKey)) return prev;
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
  }, []);

  const handleApplyStackPreset = useCallback((preset: DesktopLoraStackPreset) => {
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
  }, []);

  const handleClearAllLoras = useCallback(() => setLoras([]), []);

  const handleUpdateLora = useCallback((idx: number, patch: Partial<DesktopMixLoraEntry>) => {
    setLoras((prev) => prev.map((item, i) => (i === idx ? { ...item, ...patch } : item)));
  }, []);

  const handleMoveLora = useCallback((idx: number, delta: -1 | 1) => {
    setLoras((prev) => {
      const target = idx + delta;
      if (target < 0 || target >= prev.length) return prev;
      const next = [...prev];
      const [moved] = next.splice(idx, 1);
      next.splice(target, 0, moved);
      return next;
    });
  }, []);

  const handleRemoveLora = useCallback((idx: number) => {
    setLoras((prev) => prev.filter((_, i) => i !== idx));
  }, []);

  const handleLoraAutoRouteToggle = useCallback(
    (checked: boolean) => {
      setInternalLoraAutoRoute(checked);
      onLoraAutoRouteChange?.(checked);
    },
    [onLoraAutoRouteChange]
  );

  const handleTaskRouteClick = useCallback(
    (route: LoraTaskRouteOption) => {
      setActiveTaskRouteId(route.id);
      const current = lorasRef.current;
      if (current.length > 0) {
        const scaleChanges: Array<[number, number]> = [];
        const nextLoras = current.map((entry, idx) => {
          const clamped = clampLoraScale(
            resolveTaskRouteScale(route.id, normalizeLoraKey(entry.path), entry.scale)
          );
          if (Math.abs(clamped - entry.scale) > 0.001) {
            scaleChanges.push([idx, clamped]);
            return { ...entry, scale: clamped };
          }
          return entry;
        });
        if (scaleChanges.length > 0) {
          setLoras(nextLoras);
          for (const [idx, scale] of scaleChanges) {
            onLoraScaleChange?.(idx, scale);
          }
        }
      }
      onLoraTaskRoute?.(route.taskIntent, route.hasImages);
    },
    [onLoraScaleChange, onLoraTaskRoute]
  );

  const projectedPeakWithLoraMib = safeRound(config.budget?.estimatedPeakMib);
  const safeCapMib = safeRound(config.budget?.safeCapMib);
  const loraWarnings = useMemo(() => {
    const exceeds = safeCapMib > 0 && projectedPeakWithLoraMib > safeCapMib;
    const tight = !exceeds && loraSummary.activeCount > 0 && config.budget?.fitsWithMargin === false;
    return [
      ...loraSummary.warnings,
      ...(exceeds
        ? [`LoRA込みピーク予測 (${projectedPeakWithLoraMib} MiB) が安全上限 (${safeCapMib} MiB) を超過`]
        : tight
        ? [`LoRA込みピーク予測 (${projectedPeakWithLoraMib} MiB) が安全マージン圏外（上限 ${safeCapMib} MiB）`]
        : []),
    ];
  }, [loraSummary.warnings, loraSummary.activeCount, projectedPeakWithLoraMib, safeCapMib, config.budget?.fitsWithMargin]);

  const loraCliPreview = useMemo(() => {
    const val =
      config.env?.STRATA_MIX_LORAS ||
      loras
        .filter((item) => item.enabled && item.path.trim().length > 0)
        .map((item) => `${item.path.trim()}@${clampLoraScale(item.scale)}`)
        .join(";");
    return val ? `STRATA_MIX_LORAS="${val}"` : "";
  }, [config.env?.STRATA_MIX_LORAS, loras]);

  if (!isOpen && !alwaysShow) {
    return null;
  }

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

  const loraVramMib = safeRound(loraSynergy.loraVramMib);
  const q8_0VramMib = safeRound(loraSynergy.q8_0VramMib);
  const vramHeadroomMib = safeRound(loraSynergy.vramHeadroomMib);
  const interferenceRiskPct = safeRound(
    Number.isFinite(loraSynergy.interferenceRisk) ? loraSynergy.interferenceRisk * 100 : 0
  );
  const safeTemperature = Number.isFinite(sessionTemperature) ? sessionTemperature! : config.temperature;
  const safeThinkBudget = Number.isFinite(sessionThinkBudget) ? sessionThinkBudget! : config.thinkBudget;
  const canExtend = safeThinkBudget > 0 && safeThinkBudget < DESKTOP_THINK_BUDGET_SLIDER.max;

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
      style={BAR_CONTAINER_STYLE}
    >
      {/* Row 1: Presets, KV selector, Always-Visible toggle */}
      <div style={ROW_WRAP_8}>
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
                  border: active ? ACCENT_BORDER : LINE_BORDER,
                  background: active ? ACCENT_SOFT_BG : SUBTLE_BG,
                  color: active ? ACCENT_INK : "inherit",
                  cursor: "pointer",
                  fontWeight: active ? 600 : 500,
                }}
              >
                {item.labelJa}
              </button>
            );
          })}
        </div>

        <label style={INLINE_ROW_4}>
          <span>KV（起動案）</span>
          <select
            aria-label="KVキャッシュ形式"
            value={kvFormat}
            onChange={(e) => setKvFormat(e.target.value as DesktopKvRequest)}
            style={KV_SELECT_STYLE}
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
            border: config.loras.length > 0 ? ACCENT_BORDER : LINE_BORDER,
            background: config.loras.length > 0 ? ACCENT_SOFT_BG : SUBTLE_BG,
            color: config.loras.length > 0 ? ACCENT_INK : "inherit",
            fontSize: 11,
            cursor: "pointer",
          }}
        >
          {config.loras.length > 0 ? `LoRA (${config.loras.length})` : "LoRA"}
        </button>

        <label style={{ ...INLINE_ROW_4, marginLeft: "auto", cursor: "pointer" }}>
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
      <div style={ROW_WRAP_12}>
        <label style={INLINE_ROW_6}>
          <span>思考上限</span>
          <input
            type="range"
            aria-label="思考トークン上限"
            data-testid="rx7800xt-think-budget-slider"
            min={0}
            max={DESKTOP_THINK_BUDGET_SLIDER.max}
            step={DESKTOP_THINK_BUDGET_SLIDER.step}
            value={Math.min(safeThinkBudget, DESKTOP_THINK_BUDGET_SLIDER.max)}
            onChange={(e) => {
              const v = Number(e.target.value);
              if (!Number.isFinite(v)) return;
              applyBudget(v <= 0 ? 0 : clampThinkBudget(v));
            }}
            style={{ width: 120 }}
          />
          <span style={{ minWidth: 58, fontVariantNumeric: "tabular-nums" }}>
            {safeThinkBudget === 0 ? "上限なし" : `${safeThinkBudget} tok`}
          </span>
        </label>

        <div style={{ display: "inline-flex", gap: 4 }}>
          <button
            type="button"
            data-testid="rx7800xt-extend-think-step"
            disabled={!canExtend}
            onClick={() => applyBudget(extendThinkingBudget(safeThinkBudget, "step"))}
            style={EXTEND_BTN_STYLE}
          >
            +512
          </button>
          <button
            type="button"
            data-testid="rx7800xt-extend-think-double"
            disabled={!canExtend}
            onClick={() => applyBudget(extendThinkingBudget(safeThinkBudget, "double"))}
            style={EXTEND_BTN_STYLE}
          >
            2倍
          </button>
        </div>

        <label style={INLINE_ROW_6}>
          <span title="温度はローカルの通常チャットで適用。エージェントには適用されません。">Temp（通常チャット）</span>
          <input
            type="range"
            aria-label="Temperature"
            data-testid="rx7800xt-temperature-slider"
            min={DESKTOP_TEMPERATURE_SLIDER.min}
            max={DESKTOP_TEMPERATURE_SLIDER.max}
            step={DESKTOP_TEMPERATURE_SLIDER.step}
            value={safeTemperature}
            onChange={(e) => {
              const v = Number(e.target.value);
              if (Number.isFinite(v)) applyTemperature(clampTemperature(v));
            }}
            style={{ width: 96 }}
          />
          <span style={{ minWidth: 34, fontVariantNumeric: "tabular-nums" }}>
            {safeFixed(safeTemperature, 2)}
          </span>
        </label>
      </div>

      {/* Optional Multi-LoRA Stack Panel (OS-Software JA + omp-v3 etc.) */}
      {loraPanelOpen && (
        <div data-testid="rx7800xt-lora-panel" style={LORA_PANEL_STYLE}>
          <div style={{ ...ROW_WRAP_8, justifyContent: "space-between" }}>
            <div style={{ display: "inline-flex", flexWrap: "wrap", alignItems: "center", gap: 8 }}>
              <span style={{ fontWeight: 600 }}>LoRA 起動設定案（読み込み中のモデルには反映されません）</span>
              <span
                data-testid="rx7800xt-lora-synergy-badge"
                title={`有効LoRA ${loraSummary.activeCount}/${loras.length}件 / VRAM ~${loraVramMib}MiB (Q8_0: ~${q8_0VramMib}MiB) / 余剰VRAM ${vramHeadroomMib >= 0 ? `+${vramHeadroomMib}` : vramHeadroomMib}MiB / 干渉リスク ${interferenceRiskPct}% / 推奨 ${loraSynergy.recommendedMethod}/${loraSynergy.recommendedOutDtype}`}
                style={SYNERGY_BADGE_STYLE}
              >
                <span>VRAM: ~{loraVramMib}MiB (Q8_0: ~{q8_0VramMib}MiB)</span>
                <span>|</span>
                <span>余剰VRAM: {vramHeadroomMib >= 0 ? `+${vramHeadroomMib}` : vramHeadroomMib}MiB</span>
                <span>|</span>
                <span>干渉リスク: {interferenceRiskPct}%</span>
                <span>|</span>
                <span>推奨: {loraSynergy.recommendedMethod}/{loraSynergy.recommendedOutDtype}</span>
              </span>
            </div>
            <div style={{ display: "inline-flex", flexWrap: "wrap", alignItems: "center", gap: 4 }}>
              <label
                style={{
                  ...INLINE_ROW_4,
                  padding: "2px 7px",
                  borderRadius: 6,
                  border: loraAutoRoute ? ACCENT_BORDER : LINE_BORDER,
                  background: loraAutoRoute ? ACCENT_SOFT_BG : SURFACE_BG,
                  color: loraAutoRoute ? ACCENT_INK : "inherit",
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
                <span>{onLoraAutoRouteChange ? "Auto-Router" : "Auto-Router（設定案）"}</span>
              </label>
              <button
                type="button"
                data-testid="rx7800xt-lora-add"
                onClick={handleAddLora}
                style={SMALL_SURFACE_BTN}
              >
                + 空行を追加
              </button>
              {loras.length > 0 && (
                <button
                  type="button"
                  data-testid="rx7800xt-lora-clear-all"
                  onClick={handleClearAllLoras}
                  style={{ ...SMALL_SURFACE_BTN, opacity: 0.85 }}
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
            style={ROW_WRAP_4}
          >
            <span style={GROUP_LABEL_STYLE}>タスク別ルート:</span>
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
                    border: active ? ACCENT_BORDER : LINE_BORDER,
                    background: active ? ACCENT_SOFT_BG : SURFACE_BG,
                    color: active ? ACCENT_INK : "inherit",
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

          {ORDERED_LORA_STACK_PRESETS.length > 0 && (
            <div
              role="group"
              aria-label="おすすめLoRAスタック"
              data-testid="rx7800xt-lora-stack-presets"
              style={ROW_WRAP_4}
            >
              <span style={GROUP_LABEL_STYLE}>構成プリセット:</span>
              {ORDERED_LORA_STACK_PRESETS.map((stack) => {
                const active = isStackPresetActive(stack);
                const isRecommended = stack.id === "ja_fix_plus_omp_v3";
                const isFlagshipUncensored = stack.id === "ja_heretic_v3_omp_antislop";
                const isSuperLoraFlagship = stack.id === "all_in_one_super_lora";
                const highlighted = isSuperLoraFlagship || isFlagshipUncensored || isRecommended;
                const vramHint =
                  typeof stack.estimatedQ8_0VramMib === "number"
                    ? `${stack.estimatedVramMib} MiB FP16 / ${stack.estimatedQ8_0VramMib} MiB Q8_0`
                    : `~${stack.estimatedVramMib} MiB`;
                const metricPillBg = active ? "rgba(255, 255, 255, 0.22)" : "rgba(37, 99, 235, 0.12)";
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
                      border: active || highlighted ? ACCENT_BORDER : LINE_BORDER,
                      background: active ? "var(--st-accent, #10b981)" : highlighted ? ACCENT_SOFT_BG : SURFACE_BG,
                      color: active ? "var(--st-accent-ink, #ffffff)" : highlighted ? ACCENT_INK : "inherit",
                      fontSize: 11,
                      fontWeight: active || highlighted ? 600 : 500,
                      cursor: "pointer",
                    }}
                  >
                    <span>
                      {highlighted ? "★ " : ""}
                      {stack.labelJa}
                    </span>
                    {(isSuperLoraFlagship || isFlagshipUncensored) && (
                      <span
                        data-testid={
                          isSuperLoraFlagship
                            ? "rx7800xt-lora-super-metrics"
                            : "rx7800xt-lora-flagship-metrics"
                        }
                        style={{
                          padding: "0 5px",
                          borderRadius: 999,
                          background: metricPillBg,
                          fontSize: 10,
                          fontWeight: 600,
                          fontVariantNumeric: "tabular-nums",
                        }}
                      >
                        {isSuperLoraFlagship
                          ? "9-LoRA · 209.43 MiB Q8_0"
                          : "2/208 refusals · 159.59 MiB Q8_0"}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          )}

          {ORDERED_LORA_PRESETS.length > 0 && (
            <div
              role="group"
              aria-label="個別LoRAクイック追加"
              data-testid="rx7800xt-lora-quick-add"
              style={ROW_WRAP_4}
            >
              <span style={GROUP_LABEL_STYLE}>個別追加 (+α):</span>
              {ORDERED_LORA_PRESETS.map((preset) => {
                const alreadyAdded = presentLoraKeys.has(normalizeLoraKey(preset.defaultFilename));
                const chipLabel = formatLoraChipLabel(preset.labelJa);
                return (
                  <button
                    key={preset.id}
                    type="button"
                    data-testid={`rx7800xt-lora-add-${preset.id}`}
                    aria-pressed={alreadyAdded}
                    title={`${preset.labelJa} — ${preset.defaultFilename} (推奨倍率 ${clampLoraScale(
                      preset.scale
                    ).toFixed(2)} / 約${preset.estimatedVramMib} MiB)${alreadyAdded ? "［追加済み］" : ""}`}
                    onClick={() => handleQuickAddLoraPreset(preset)}
                    style={{
                      padding: "2px 8px",
                      borderRadius: 999,
                      border: alreadyAdded ? ACCENT_BORDER : LINE_BORDER,
                      background: alreadyAdded ? ACCENT_SOFT_BG : SURFACE_BG,
                      color: alreadyAdded ? ACCENT_INK : "inherit",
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
              style={CONFLICT_WARNING_STYLE}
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
                  : LINE_BORDER,
                background: loraWarnings.length > 0 ? "rgba(245, 158, 11, 0.10)" : SURFACE_BG,
                fontSize: 11,
              }}
            >
              <div style={ROW_WRAP_8}>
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
                      border: badge.isSupported ? ACCENT_BORDER : "1px solid rgba(217, 119, 6, 0.55)",
                      background: badge.isSupported ? SURFACE_BG : "rgba(245, 158, 11, 0.14)",
                      color: badge.isSupported ? ACCENT_INK : "#b45309",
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
                    style={LORA_INPUT_STYLE}
                  />
                  <label style={INLINE_ROW_4}>
                    <span style={{ fontSize: 11 }}>倍率</span>
                    <input
                      type="range"
                      aria-label={`LoRA ${idx + 1} 倍率`}
                      min={DESKTOP_LORA_SCALE_SLIDER.min}
                      max={DESKTOP_LORA_SCALE_SLIDER.max}
                      step={DESKTOP_LORA_SCALE_SLIDER.step}
                      value={Number.isFinite(entry.scale) ? entry.scale : 1}
                      onChange={(e) => {
                        const raw = Number(e.target.value);
                        if (!Number.isFinite(raw)) return;
                        const nextScale = clampLoraScale(raw);
                        handleUpdateLora(idx, { scale: nextScale });
                        onLoraScaleChange?.(idx, nextScale);
                      }}
                      style={{ width: 68 }}
                    />
                    <span style={{ minWidth: 28, fontSize: 11, fontVariantNumeric: "tabular-nums" }}>
                      {safeFixed(entry.scale, 2, 1)}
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
                        border: LINE_BORDER,
                        background: SURFACE_BG,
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
                        border: LINE_BORDER,
                        background: SURFACE_BG,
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
                      border: LINE_BORDER,
                      background: SURFACE_BG,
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
            <CliCopyRow
              testId="rx7800xt-lora-cli-preview"
              copyTestId="rx7800xt-lora-cli-copy"
              copyAriaLabel="STRATA_MIX_LORAS をコピー"
              command={loraCliPreview}
              copied={!!copiedKeys.loraCli}
              onCopy={() => copy("loraCli", loraCliPreview)}
            />
          )}

          <CliCopyRow
            testId="rx7800xt-super-lora-cli"
            copyTestId="rx7800xt-super-lora-copy"
            copyAriaLabel="Super-LoRA 生成コマンドをコピー"
            prefixLabel="★ Super-LoRA KnOTS Q8_0 (1ファイル生成):"
            command={superLoraCliCommand}
            copied={!!copiedKeys.superLora}
            onCopy={() => copy("superLora", superLoraCliCommand)}
            copyLabel="コマンドコピー"
            accent
            solidCopied
          />

          <CliCopyRow
            testId="rx7800xt-auto-tune-super-lora-cli"
            copyTestId="rx7800xt-auto-tune-super-lora-copy"
            copyAriaLabel="Auto-Tune Super-LoRA コマンドをコピー"
            prefixLabel="Auto-Tune Super-LoRA (自動最適化):"
            command={autoTuneSuperLoraCliCommand}
            copied={!!copiedKeys.autoTuneSuperLora}
            onCopy={() => copy("autoTuneSuperLora", autoTuneSuperLoraCliCommand)}
            copyLabel="コマンドコピー"
            solidCopied
          />

          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <button
                type="button"
                data-testid="rx7800xt-lora-merge-helper-toggle"
                aria-expanded={mergeHelperOpen}
                onClick={() => setMergeHelperOpen((v) => !v)}
                style={SMALL_SURFACE_BTN}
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
                  border: LINE_BORDER,
                  background: SURFACE_BG,
                  fontSize: 11,
                }}
              >
                <div style={ROW_WRAP_8}>
                  <label style={INLINE_ROW_4}>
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
                        border: LINE_BORDER,
                        background: SUBTLE_BG,
                        color: "inherit",
                      }}
                    >
                      <option value="knots">★ knots (Flagship Order-Independent Super-LoRA)</option>
                      <option value="orthogonal">orthogonal (Gram-Schmidt)</option>
                      <option value="ties">ties (TIES-Merging)</option>
                    </select>
                  </label>
                  <label style={{ ...INLINE_ROW_4, cursor: "pointer" }}>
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
                  <code title={loraMergeCommand} style={MONO_CODE_STYLE}>
                    {loraMergeCommand}
                  </code>
                  <button
                    type="button"
                    data-testid="rx7800xt-lora-merge-copy"
                    aria-label="直交マージコマンドをコピー"
                    onClick={() => copy("mergeCmd", loraMergeCommand)}
                    style={{
                      flexShrink: 0,
                      padding: "2px 8px",
                      borderRadius: 5,
                      border: copiedKeys.mergeCmd ? ACCENT_BORDER : LINE_BORDER,
                      background: copiedKeys.mergeCmd ? ACCENT_SOFT_BG : SUBTLE_BG,
                      color: copiedKeys.mergeCmd ? ACCENT_INK : "inherit",
                      fontSize: 11,
                      cursor: "pointer",
                      whiteSpace: "nowrap",
                    }}
                  >
                    {copiedKeys.mergeCmd ? "コピー済" : "コピー"}
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Row 3: Remembered last-loaded model + VRAM/0-SSD summary badge */}
      <div style={ROW_WRAP_8}>
        {rememberedModel && (
          <div
            data-testid="rx7800xt-remembered-model"
            style={{ ...INLINE_ROW_6, opacity: 0.92 }}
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
          title={`ピーク予測 ${projectedPeakWithLoraMib} / ${safeCapMib} MiB (MTP: ${config.mtpMode})`}
          style={{ opacity: 0.85, marginLeft: "auto" }}
        >
          起動案: {config.summaryBadgeJa}
        </span>
      </div>
    </div>
  );
};

export default Rx7800XtMixDesktopBar;
