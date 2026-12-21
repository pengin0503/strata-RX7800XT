export type DesktopOsProfileId =
  | "windows_11_wddm"
  | "ubuntu_2404_display"
  | "ubuntu_2404_headless";

export type DesktopKvFormat = "fp16" | "int8" | "k8v4";
export type DesktopKvRequest = "auto" | DesktopKvFormat;
export type DesktopMixPresetId = "chat" | "code" | "deep" | "longctx";
export type DesktopLoraPresetId =
  | "japanese_fix"
  | "japanese_fix_lite"
  | "omp_v3"
  | "antislop_v2"
  | "swiftfly_2_0"
  | "stem_rft_v4"
  | "cot_compress_rft"
  | "pi_coding_070"
  | "uncensored_r2"
  | "heretic_v3"
  | "cyber_uncensored"
  | "uncensored_repair";
export type DesktopLoraStackPresetId =
  | "ja_fix_plus_omp_v3"
  | "ja_lite_omp_antislop"
  | "ja_fix_omp_swiftfly_stem"
  | "ja_fix_omp_coding_max"
  | "ja_fix_omp_all_alpha"
  | "ja_heretic_v3_omp_antislop"
  | "ja_cyber_coding_uncensored"
  | "ja_atomic_uncensored_repair"
  | "all_in_one_super_lora";
export type ExtendThinkingMode = "step" | "double";
export type DesktopLoraMergeMethod = "additive" | "ties" | "dare" | "orthogonal" | "knots";
export type DesktopLoraOutDtype = "f16" | "q8_0";
export type DesktopLoraRoleId =
  | "japanese_fix"
  | "omp_v3"
  | "antislop_v2"
  | "swiftfly"
  | "stem_rft_v4"
  | "cot_compress"
  | "pi_lora"
  | "uncensored"
  | "heretic_v3"
  | "cyber_uncensored";
export type DesktopLoraTaskRouteId =
  | "vision"
  | "coding"
  | "math_stem"
  | "japanese_chat"
  | "uncensored_creative"
  | "fast_reasoning"
  | "full_synergy";

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem?(key: string): void;
}

export interface SliderSpec {
  readonly min: number;
  readonly max: number;
  readonly step: number;
  readonly default: number;
}

export interface RememberedModelRecord {
  path: string;
  name: string;
  plePath: string | null;
  format: string;
  loadedAt: string;
}

export interface DesktopLoraPreset {
  readonly id: DesktopLoraPresetId;
  readonly labelJa: string;
  readonly defaultFilename: string;
  readonly scale: number;
  readonly estimatedVramMib: number;
}

export interface DesktopMixLoraEntry {
  path: string;
  scale: number;
  enabled: boolean;
  label?: string;
  estimatedVramMib?: number;
}

export interface DesktopLoraStackPreset {
  readonly id: DesktopLoraStackPresetId;
  readonly labelJa: string;
  readonly descriptionJa: string;
  readonly estimatedVramMib: number;
  readonly estimatedQ8_0VramMib?: number;
  readonly recommendedMergeMethod?: DesktopLoraMergeMethod;
  readonly recommendedOutDtype?: DesktopLoraOutDtype;
  readonly entries: readonly Readonly<DesktopMixLoraEntry>[];
}

export interface LoraScaleApiRequest {
  method: "POST";
  path: "/v1/loras/scale";
  body: {
    index: number;
    scale: number;
  };
}

export interface DesktopLoraTaskRoute {
  readonly id: DesktopLoraTaskRouteId;
  readonly labelJa: string;
  readonly labelEn: string;
  readonly descriptionJa: string;
  readonly recommendedMethod: DesktopLoraMergeMethod;
  readonly scales: Readonly<Record<DesktopLoraRoleId, number>>;
  readonly entries: readonly Readonly<DesktopMixLoraEntry>[];
}

export interface DesktopLoraSynergyScore {
  activeCount: number;
  totalAdapters: number;
  osProfile: DesktopOsProfileId;
  safeCapMib: number;
  loraVramMib: number;
  q8_0VramMib: number;
  q8_0SavingsMib: number;
  q8_0SavingsPct: number;
  fusedKernelGain: number;
  multiplicativeSynergyIndex: number;
  vramHeadroomMib: number;
  effectiveScaleSum: number;
  synergyScore: number;
  interferenceRisk: number;
  recommendedMethod: DesktopLoraMergeMethod;
  recommendedOutDtype: DesktopLoraOutDtype;
  fitsVram: boolean;
  warnings: string[];
}

export interface LoraRouteApiRequest {
  method: "POST";
  path: "/v1/loras/route";
  body: {
    task_intent: DesktopLoraTaskRouteId;
    has_images: boolean;
    recommended_method: DesktopLoraMergeMethod;
    scales: Record<DesktopLoraRoleId, number>;
    loras: Array<{ path: string; scale: number }>;
  };
}

export interface LoraMergeCliCommand {
  script: string;
  argv: string[];
  command: string;
  method: DesktopLoraMergeMethod;
  outPath: string;
  outDtype: DesktopLoraOutDtype;
  svdEnergy: number | null;
  inputCount: number;
}

export interface SuperLoraCliCommand {
  script: string;
  argv: string[];
  command: string;
  presetId: DesktopLoraStackPresetId;
  method: DesktopLoraMergeMethod;
  normCapRatio: number;
  sparseLayerBoost: number;
  svdEnergy: number;
  outDtype: DesktopLoraOutDtype;
  q8RefineIters: number | null;
  pruneThreshold: number;
  rankBudgetMib: number | null;
  outputPath: string | null;
}

export interface VerifySuperLoraCliCommand {
  script: string;
  argv: string[];
  command: string;
  mergedPath: string;
  osProfile: DesktopOsProfileId;
}

export interface AutoTuneSuperLoraCliCommand {
  script: string;
  argv: string[];
  command: string;
  presetId: DesktopLoraStackPresetId;
  osProfile: DesktopOsProfileId;
}

export interface DesktopMixLoraValidationResult {
  valid: boolean;
  warnings: string[];
}

export interface DoubleUncensoringConflictAdapter {
  path: string;
  scale: number;
  label: string;
}

export interface DoubleUncensoringConflictResult {
  hasConflict: boolean;
  conflictingAdapters: DoubleUncensoringConflictAdapter[];
  warning: string | null;
  warningJa: string | null;
}

export interface DesktopMixUiPrefs {
  alwaysShowMixBar: boolean;
  presetId: DesktopMixPresetId;
  thinkBudget?: number;
  temperature?: number;
  kvFormat: DesktopKvRequest;
  loras?: DesktopMixLoraEntry[];
  loraAutoRoute: boolean;
  loraMergeMethod: DesktopLoraMergeMethod;
}

export interface ThinkingSpeedSummary {
  headerLabelJa: string;
  speedBadge: string;
  isTruncated: boolean;
}

export interface DesktopMixPreset {
  readonly id: DesktopMixPresetId;
  readonly labelJa: string;
  readonly labelEn: string;
  readonly temperature: number;
  readonly thinkBudget: number;
  readonly nCtx: number;
  readonly kvFormat: DesktopKvRequest;
  readonly frspecProfile: string;
  readonly mtpRejectionSampling: boolean;
}

export interface DesktopMixVramBudget {
  osProfile: DesktopOsProfileId;
  safeCapMib: number;
  nCtx: number;
  kvFormat: DesktopKvFormat;
  prefillChunk: number;
  loraVramMib: number;
  residentMib: number;
  estimatedPeakMib: number;
  fitsWithMargin: boolean;
  zeroSsdGuaranteed: boolean;
}

export interface DesktopMixRuntimeConfig {
  presetId: DesktopMixPresetId;
  labelJa: string;
  labelEn: string;
  temperature: number;
  thinkBudget: number;
  frspecProfile: string;
  mtpMode: "rejection" | "greedy";
  loras: DesktopMixLoraEntry[];
  budget: DesktopMixVramBudget;
  env: Record<string, string>;
  unsetEnv: string[];
  summaryBadgeJa: string;
}

export const DESKTOP_OS_CAPS_MIB: Readonly<Record<DesktopOsProfileId, number>>;
export const DESKTOP_KV_MIB_PER_1K: Readonly<Record<DesktopKvFormat, number>>;
export const DESKTOP_THINK_BUDGET_SLIDER: Readonly<SliderSpec>;
export const DESKTOP_TEMPERATURE_SLIDER: Readonly<SliderSpec>;
export const DESKTOP_LORA_SCALE_SLIDER: Readonly<SliderSpec>;
export const DESKTOP_LORA_PRESETS: Readonly<Record<DesktopLoraPresetId, DesktopLoraPreset>>;
export const DESKTOP_LORA_STACK_PRESETS: Readonly<
  Record<DesktopLoraStackPresetId, DesktopLoraStackPreset>
>;
export const DESKTOP_LORA_MERGE_METHODS: readonly DesktopLoraMergeMethod[];
export const DESKTOP_LORA_OUT_DTYPES: readonly DesktopLoraOutDtype[];
export const DESKTOP_LORA_TASK_ROUTES: Readonly<
  Record<DesktopLoraTaskRouteId, DesktopLoraTaskRoute>
>;
export const LAST_LOADED_MODEL_STORAGE_KEY: string;
export const DESKTOP_MIX_UI_PREFS_STORAGE_KEY: string;
export const DESKTOP_MIX_PRESETS: Readonly<Record<DesktopMixPresetId, DesktopMixPreset>>;

export function clampThinkBudget(value: number): number;
export function clampTemperature(value: number): number;
export function extendThinkingBudget(current: number, mode?: ExtendThinkingMode): number;
export function clampLoraScale(value: number): number;
export function normalizeDesktopMixLoras(loras?: readonly Partial<DesktopMixLoraEntry>[]): DesktopMixLoraEntry[];
export function estimateDesktopLorasVramMib(loras?: readonly Partial<DesktopMixLoraEntry>[]): number;
export function validateDesktopMixLoras(loras?: readonly Partial<DesktopMixLoraEntry>[]): DesktopMixLoraValidationResult;
export function detectDoubleUncensoringConflict(
  loras?: readonly (Partial<DesktopMixLoraEntry> | string)[]
): DoubleUncensoringConflictResult;
export function formatDesktopMixLorasEnv(loras?: readonly Partial<DesktopMixLoraEntry>[]): string;
export function formatDesktopMixCliFlags(loras?: readonly Partial<DesktopMixLoraEntry>[]): string[];
export function buildLoraScaleApiRequest(index: number, scale: number): LoraScaleApiRequest;
export function computeDesktopLoraSynergyScore(
  loras?: readonly Partial<DesktopMixLoraEntry>[],
  osProfile?: string
): DesktopLoraSynergyScore;
export function buildLoraRouteApiRequest(
  taskIntent?: string,
  hasImages?: boolean
): LoraRouteApiRequest;
export function buildLoraMergeCliCommand(
  loras: readonly Partial<DesktopMixLoraEntry>[],
  opts?: {
    method?: DesktopLoraMergeMethod;
    outPath?: string;
    outDtype?: DesktopLoraOutDtype;
    svdEnergy?: number;
  }
): LoraMergeCliCommand;
export function buildSuperLoraCliCommand(
  presetId?: DesktopLoraStackPresetId,
  options?: {
    method?: DesktopLoraMergeMethod;
    normCapRatio?: number;
    sparseLayerBoost?: number;
    svdEnergy?: number;
    outDtype?: DesktopLoraOutDtype;
    q8RefineIters?: number;
    pruneThreshold?: number;
    rankBudgetMib?: number | null;
    outputPath?: string;
    outPath?: string;
  }
): SuperLoraCliCommand;
export function buildVerifySuperLoraCliCommand(
  mergedPath: string,
  osProfile?: DesktopOsProfileId
): VerifySuperLoraCliCommand;
export function buildAutoTuneSuperLoraCliCommand(
  presetId?: DesktopLoraStackPresetId,
  osProfile?: DesktopOsProfileId
): AutoTuneSuperLoraCliCommand;

export function saveLastLoadedModel(
  model: { path: string; name?: string; plePath?: string | null; format?: string; loadedAt?: string },
  storage?: StorageLike
): RememberedModelRecord | null;
export function loadLastLoadedModel(storage?: StorageLike): RememberedModelRecord | null;
export function clearLastLoadedModel(storage?: StorageLike): void;

export function loadDesktopMixUiPrefs(storage?: StorageLike, fallbackMethod?: DesktopLoraMergeMethod): DesktopMixUiPrefs;
export function saveDesktopMixUiPrefs(
  prefs: Partial<DesktopMixUiPrefs>,
  storage?: StorageLike
): DesktopMixUiPrefs | null;

export function formatThinkingSpeedSummary(opts?: {
  thinkingTokens?: number;
  elapsedMs?: number;
  prefillTokS?: number | null;
  decodeTokS?: number | null;
  truncated?: boolean;
  estimated?: boolean;
}): ThinkingSpeedSummary;

export function resolveDesktopSafeCapMib(osProfile?: string): number;
export function selectDesktopKvFormat(nCtx: number, requested?: string): DesktopKvFormat;
export function computeDesktopMixVramBudget(opts?: {
  nCtx?: number;
  kvFormat?: string;
  osProfile?: string;
  requestedChunk?: number;
  loraVramMib?: number;
}): DesktopMixVramBudget;
export function buildDesktopMixRuntimeConfig(opts?: {
  presetId?: DesktopMixPresetId;
  osProfile?: string;
  nCtx?: number;
  kvFormat?: DesktopKvRequest;
  thinkBudget?: number;
  temperature?: number;
  frspecProfile?: string;
  loras?: readonly Partial<DesktopMixLoraEntry>[];
}): DesktopMixRuntimeConfig;

export type Rx7800XtOptimizedPresetId =
  | "qwen4_35b_k5v4_262k"
  | "muse_glimmer_15_30b_dflash2_256k"
  | "qwen4_35b_k5v4_512k_single"
  | "nemochonk_95b_compact_16gb_hybrid";

export type Rx7800XtOptimizedKvFormat = "k5v4" | "q8_0" | "k8v4";
export type Rx7800XtPleIoMode = "direct" | "auto" | "none";
export type Rx7800XtVisionMode = "cpu" | "gpu" | "auto" | "off";

export interface Rx7800XtOptimizedPreset {
  readonly id: Rx7800XtOptimizedPresetId;
  readonly labelJa: string;
  readonly labelEn: string;
  readonly family: "qwen4" | "muse-glimmer" | "nemochonk";
  readonly badgeJa: string;
  readonly kvFormat: Rx7800XtOptimizedKvFormat;
  readonly kvFallback: Rx7800XtOptimizedKvFormat;
  readonly maxContext: number;
  readonly pleIo: Rx7800XtPleIoMode;
  readonly pleIoFallback: Rx7800XtPleIoMode;
  readonly maxRunningShallow: number;
  readonly maxRunningDeep64k: number;
  readonly maxRunningUltra: number;
  readonly drafter: string;
  readonly visionMode?: Rx7800XtVisionMode;
  readonly vramReserveMib: number;
  readonly vramReserveMibWin11: number;
  readonly singleStreamOnly: boolean;
  readonly recommendedForJa: string;
  readonly descriptionJa: string;
}

export interface Rx7800XtPresetLaunchPaths {
  mixPath?: string | null;
  modelPath?: string | null;
  plePath?: string | null;
  osProfile?: DesktopOsProfileId | string;
  visionMode?: Rx7800XtVisionMode | string;
  loras?: readonly Partial<DesktopMixLoraEntry>[];
  serve?: boolean;
}

export type Rx7800XtOptimizedConfigRecord = Record<string, unknown> & {
  osProfile?: DesktopOsProfileId | string;
  env?: Record<string, string>;
  optimizedPresetId: Rx7800XtOptimizedPresetId;
  kvFormat: Rx7800XtOptimizedKvFormat;
  maxContext: number;
  nCtx: number;
  pleIo: Rx7800XtPleIoMode;
  maxRunningShallow: number;
  maxRunningDeep64k: number;
  maxRunningUltra: number;
  drafter: string;
  visionMode?: Rx7800XtVisionMode;
  vramReserveMib: number;
  singleStreamOnly: boolean;
};

export const RX7800XT_OPTIMIZED_PRESETS: Readonly<
  Record<Rx7800XtOptimizedPresetId, Rx7800XtOptimizedPreset>
>;

export function applyOptimizedPreset(
  currentConfig: Record<string, unknown> | null | undefined,
  presetId: Rx7800XtOptimizedPresetId | string
): Rx7800XtOptimizedConfigRecord;

export function getPresetLaunchArgs(
  presetId: Rx7800XtOptimizedPresetId | string,
  paths?: Rx7800XtPresetLaunchPaths
): string[];

