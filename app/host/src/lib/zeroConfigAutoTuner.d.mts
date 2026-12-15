export type OsProfileId =
  | "windows_11_wddm"
  | "ubuntu_2404_display"
  | "ubuntu_2404_headless";

export interface OsProfileSpec {
  readonly id: OsProfileId;
  readonly label: string;
  readonly vramBudgetMib: number;
  readonly safeCeilingMib: number;
  readonly maxCtxTokens: number;
}

export type IntentId = "code" | "analysis" | "chat" | "creative";

export interface IntentPreset {
  readonly id: IntentId;
  readonly label: string;
  readonly temperature: number;
  readonly minP: number;
  readonly topP: number;
  readonly repeatPenalty: number;
}

export interface DynamicContextResult {
  osProfile: OsProfileId;
  vramBudgetMib: number;
  activeCtx: number;
  maxCtx: number;
  autoExpanded: boolean;
  zeroSsdGuaranteed: boolean;
}

export interface BatchSizeResult {
  nBatch: number;
  nUbatch: number;
}

export interface AdaptiveDraftResult {
  ewmaAcceptanceRate: number;
  draftN: number;
}

export interface ZeroConfigAutoTuneResult {
  intent: IntentId;
  intentLabel: string;
  temperature: number;
  minP: number;
  topP: number;
  repeatPenalty: number;
  currentCtx: number;
  nCtx: number;
  maxCtx: number;
  autoExpanded: boolean;
  zeroSsdGuaranteed: boolean;
  vramBudgetMib: number;
  osProfile: OsProfileId;
  nBatch: number;
  nUbatch: number;
  draftN: number;
  ewmaAcceptanceRate: number;
  isOverridden: boolean;
}

export interface ManualAutoTuneOverrides {
  temperature?: number | null;
  nCtx?: number | null;
  draftN?: number | null;
  osProfile?: OsProfileId | null;
}

export interface ContextRingState {
  usedTokens: number;
  activeCtx: number;
  maxCtx: number;
  percent: number;
  radius: number;
  circumference: number;
  strokeDashoffset: number;
  tone: "calm" | "growing" | "near-cap";
  autoExpanded: boolean;
  tierLabel: string;
  tooltipText: string;
  ariaLabel: string;
}

export const DEFAULT_INITIAL_CTX: number;
export const OS_PROFILES: Readonly<Record<OsProfileId, OsProfileSpec>>;
export const CONTEXT_TIERS: readonly number[];

export function classifyPromptIntent(promptText?: string): IntentPreset;

export function resolveDynamicContext(options?: {
  usedTokens?: number;
  currentCtx?: number;
  osProfile?: OsProfileId;
  growThresholdRatio?: number;
}): DynamicContextResult;

export function resolveBatchSizes(promptTokens?: number): BatchSizeResult;

export function resolveAdaptiveDraftN(options?: {
  observedAcceptanceRate?: number;
  previousEwma?: number | null;
  alpha?: number;
}): AdaptiveDraftResult;

export function formatCtxK(tokens: number): string;

export function computeZeroConfigAutoTune(options?: {
  promptText?: string;
  usedTokens?: number;
  promptTokens?: number;
  currentCtx?: number;
  osProfile?: OsProfileId;
  observedAcceptanceRate?: number;
  previousEwma?: number | null;
}): ZeroConfigAutoTuneResult;

export function applyManualAutoTuneOverrides(
  autoTune: ZeroConfigAutoTuneResult,
  overrides?: ManualAutoTuneOverrides | null
): ZeroConfigAutoTuneResult;

export function computeContextRingState(options?: {
  usedTokens?: number;
  autoTune?: ZeroConfigAutoTuneResult;
  radius?: number;
}): ContextRingState;
