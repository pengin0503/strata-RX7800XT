import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type FC,
} from "react";
import {
  CONTEXT_TIERS,
  DEFAULT_INITIAL_CTX,
  OS_PROFILES,
  applyManualAutoTuneOverrides,
  computeContextRingState,
  computeZeroConfigAutoTune,
  formatCtxK,
} from "../../lib/zeroConfigAutoTuner.mjs";
import type {
  ManualAutoTuneOverrides,
  OsProfileId,
  ZeroConfigAutoTuneResult,
} from "../../lib/zeroConfigAutoTuner.mjs";
import {
  DESKTOP_TEMPERATURE_SLIDER,
  loadDesktopMixUiPrefs,
  saveLastLoadedModel,
  type DesktopMixRuntimeConfig,
  type RememberedModelRecord,
} from "../../lib/mixServeDesktopBridge.mjs";
import {
  Rx7800XtMixBarToggleButton,
  Rx7800XtMixDesktopBar,
  type MixConfigChange,
} from "./Rx7800XtMixDesktopBar";

export type { OsProfileId };

export interface Rx7800XtContextRingProps {
  usedTokens: number;
  promptText?: string;
  promptTokens?: number;
  currentCtx?: number;
  sessionThinkBudget?: number;
  osProfile?: OsProfileId;
  observedAcceptanceRate?: number;
  previousEwma?: number | null;
  overrides?: ManualAutoTuneOverrides | null;
  onOverridesChange?: (next: ManualAutoTuneOverrides | null) => void;
  onInspect?: (state: ZeroConfigAutoTuneResult) => void;
  currentModelPath?: string | null;
  currentModelName?: string | null;
  onReloadRememberedModel?: (model: RememberedModelRecord) => void;
}

const TONE_COLORS: Readonly<Record<string, string>> = {
  calm: "var(--st-accent)",
  growing: "var(--st-warn)",
  "near-cap": "var(--st-danger, #dc2626)",
};

const OS_PROFILE_LIST = Object.values(OS_PROFILES);

const WRAP_STYLE: CSSProperties = {
  position: "relative",
  display: "inline-flex",
  alignItems: "center",
  gap: 6,
};

const RING_BTN_STYLE: CSSProperties = {
  display: "inline-flex",
  alignItems: "center",
  justifyContent: "center",
  width: 24,
  height: 24,
  padding: 0,
  border: "none",
  background: "transparent",
  color: "var(--st-ink-soft)",
  cursor: "pointer",
  borderRadius: "var(--st-r-pill, 9999px)",
};

const SVG_STYLE: CSSProperties = { transform: "rotate(-90deg)" };

const RING_STROKE_STYLE: CSSProperties = {
  transition:
    "stroke-dashoffset var(--st-t-local, 240ms) var(--st-ease-standard, ease), stroke var(--st-t-local, 240ms) var(--st-ease-standard, ease)",
};

const MIX_BAR_DOCK_STYLE: CSSProperties = {
  position: "absolute",
  bottom: "calc(100% + 10px)",
  right: 0,
  zIndex: 45,
  width: "min(680px, calc(100vw - 48px))",
  borderRadius: "var(--st-r-md, 14px)",
};

const POPOVER_STYLE: CSSProperties = {
  position: "absolute",
  bottom: "calc(100% + 8px)",
  right: 0,
  zIndex: 50,
  width: 272,
  padding: 14,
  borderRadius: "var(--st-r-md, 14px)",
  background: "var(--st-surface)",
  color: "var(--st-ink)",
  border: "1px solid var(--st-line)",
  boxShadow: "var(--st-sh-card, 0 12px 28px rgba(0, 0, 0, 0.18))",
  fontSize: "var(--st-fs-xs, 12px)",
  fontFamily: "var(--st-font)",
  lineHeight: 1.45,
};

const POPOVER_HEADER_STYLE: CSSProperties = {
  display: "flex",
  justifyContent: "space-between",
  alignItems: "center",
  marginBottom: 10,
  fontWeight: 600,
};

const POPOVER_SELECT_STYLE: CSSProperties = {
  width: "100%",
  marginTop: 4,
  padding: "4px 8px",
  borderRadius: "var(--st-r-sm, 8px)",
  border: "1px solid var(--st-line)",
  background: "var(--st-surface-2)",
  color: "var(--st-ink)",
  fontSize: "var(--st-fs-xs, 12px)",
  fontFamily: "var(--st-font)",
};

const FIELD_LABEL_STYLE: CSSProperties = { display: "block", marginBottom: 8, color: "var(--st-ink-soft)" };
const FIELD_ROW_STYLE: CSSProperties = { display: "flex", justifyContent: "space-between" };
const RANGE_STYLE: CSSProperties = { width: "100%", accentColor: "var(--st-accent)" };
const TABULAR_INK_STYLE: CSSProperties = { color: "var(--st-ink)", fontVariantNumeric: "tabular-nums" };
const TABULAR_MUTED_STYLE: CSSProperties = { color: "var(--st-ink-muted)", fontVariantNumeric: "tabular-nums" };
const FOOTER_STYLE: CSSProperties = {
  display: "flex",
  justifyContent: "space-between",
  alignItems: "center",
  paddingTop: 8,
  borderTop: "1px solid var(--st-line-soft)",
};
const RESET_BTN_BASE: CSSProperties = {
  padding: "3px 10px",
  fontSize: 11,
  fontWeight: 500,
  borderRadius: "var(--st-r-pill, 9999px)",
  border: "1px solid var(--st-line)",
  background: "var(--st-surface-2)",
  color: "var(--st-ink-soft)",
};

const finNonNeg = (v: unknown, fallback = 0): number =>
  typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : fallback;
const finPos = (v: unknown, fallback: number): number =>
  typeof v === "number" && Number.isFinite(v) && v > 0 ? v : fallback;
const clampUnit = (v: unknown, fallback: number): number =>
  typeof v === "number" && Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : fallback;

/**
 * Silent circular context ring + RX 7800 XT control-bar toggle harmonized
 * with upstream Strata's --st-* design system (both light and dark themes).
 */
export const Rx7800XtContextRing: FC<Rx7800XtContextRingProps> = ({
  usedTokens,
  promptText = "",
  promptTokens = 0,
  currentCtx,
  sessionThinkBudget,
  osProfile = "ubuntu_2404_display",
  observedAcceptanceRate = 0.72,
  previousEwma = null,
  overrides: controlledOverrides,
  onOverridesChange,
  onInspect,
  currentModelPath = null,
  currentModelName = null,
  onReloadRememberedModel,
}) => {
  const [popoverOpen, setPopoverOpen] = useState(false);
  const [mixBarOpen, setMixBarOpen] = useState(false);
  const [alwaysShowMixBar, setAlwaysShowMixBar] = useState<boolean>(() => {
    try { return loadDesktopMixUiPrefs().alwaysShowMixBar; } catch { return false; }
  });
  const [localOverrides, setLocalOverrides] =
    useState<ManualAutoTuneOverrides | null>(null);
  const [rememberedModelRev, setRememberedModelRev] = useState(0);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const popoverId = useId();
  const mixBarId = useId();

  useEffect(() => {
    if (currentModelPath && currentModelPath.trim()) {
      try {
        saveLastLoadedModel({
          path: currentModelPath,
          name: currentModelName ?? undefined,
        });
      } catch { /* restricted WebKitGTK storage */ }
      setRememberedModelRev((rev) => rev + 1);
    }
  }, [currentModelPath, currentModelName]);

  const listenDismiss = popoverOpen || (mixBarOpen && !alwaysShowMixBar);
  useEffect(() => {
    if (!listenDismiss || typeof document === "undefined") return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.isComposing || event.keyCode === 229 || event.key === "Process") return;
      if (event.key === "Escape") {
        setPopoverOpen(false);
        if (!alwaysShowMixBar) setMixBarOpen(false);
      }
    };
    const handlePointerDown = (event: MouseEvent) => {
      if (wrapRef.current && event.target instanceof Node && !wrapRef.current.contains(event.target)) {
        setPopoverOpen(false);
      }
    };
    document.addEventListener("keydown", handleKeyDown);
    document.addEventListener("mousedown", handlePointerDown);
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
      document.removeEventListener("mousedown", handlePointerDown);
    };
  }, [listenDismiss, alwaysShowMixBar]);

  const activeOverrides =
    controlledOverrides !== undefined ? controlledOverrides : localOverrides;

  const updateOverrides = useCallback(
    (next: ManualAutoTuneOverrides | null) => {
      if (controlledOverrides === undefined) setLocalOverrides(next);
      onOverridesChange?.(next);
    },
    [controlledOverrides, onOverridesChange]
  );

  const handleMixConfigApply = useCallback(
    (config: DesktopMixRuntimeConfig, changed: MixConfigChange) => {
      if (changed !== "thinkBudget") {
        updateOverrides({
          ...activeOverrides,
          temperature: config.temperature,
          ...(changed === "preset" ? { nCtx: config.budget.nCtx, osProfile: config.budget.osProfile } : {}),
        });
      }
      if (changed !== "temperature" && typeof window !== "undefined" && typeof CustomEvent !== "undefined") {
        window.dispatchEvent(
          new CustomEvent("strata:rx7800xt-mix-config", { detail: { thinkBudget: config.thinkBudget } })
        );
      }
    },
    [activeOverrides, updateOverrides]
  );

  const handleReloadRemembered = useCallback(
    (model: RememberedModelRecord) => {
      if (onReloadRememberedModel) {
        onReloadRememberedModel(model);
        return;
      }
      if (typeof window !== "undefined" && typeof CustomEvent !== "undefined") {
        window.dispatchEvent(
          new CustomEvent("strata:rx7800xt-reload-model", { detail: model })
        );
      }
    },
    [onReloadRememberedModel]
  );

  const handleToggleMixBar = useCallback(() => {
    setPopoverOpen(false);
    setMixBarOpen((prev) => !prev);
  }, []);

  const safeUsedTokens = finNonNeg(usedTokens);
  const safePromptTokens = finNonNeg(promptTokens);
  const safeCurrentCtx = finPos(currentCtx, DEFAULT_INITIAL_CTX);
  const ctxKnown = typeof currentCtx === 'number' && Number.isFinite(currentCtx) && currentCtx > 0;
  const safeAcceptance = clampUnit(observedAcceptanceRate, 0.72);
  const safePreviousEwma =
    typeof previousEwma === "number" && Number.isFinite(previousEwma)
      ? Math.min(1, Math.max(0, previousEwma))
      : null;

  const baseAutoTune = useMemo(
    () =>
      computeZeroConfigAutoTune({
        promptText,
        usedTokens: safeUsedTokens,
        promptTokens: safePromptTokens,
        currentCtx: safeCurrentCtx,
        osProfile,
        observedAcceptanceRate: safeAcceptance,
        previousEwma: safePreviousEwma,
      }),
    [
      promptText,
      safeUsedTokens,
      safePromptTokens,
      safeCurrentCtx,
      osProfile,
      safeAcceptance,
      safePreviousEwma,
    ]
  );

  const effectiveTune = useMemo(
    () => applyManualAutoTuneOverrides(baseAutoTune, activeOverrides),
    [baseAutoTune, activeOverrides]
  );

  const ring = useMemo(
    () => computeContextRingState({ usedTokens: safeUsedTokens, autoTune: effectiveTune, radius: 8 }),
    [safeUsedTokens, effectiveTune]
  );

  const safeRadius = finPos(ring.radius, 8);
  const safeCircumference = finPos(ring.circumference, 2 * Math.PI * safeRadius);
  const safeDashoffset = Number.isFinite(ring.strokeDashoffset)
    ? Math.min(safeCircumference, Math.max(0, ring.strokeDashoffset))
    : safeCircumference;
  const safePercent = Number.isFinite(ring.percent)
    ? Math.min(100, Math.max(0, Math.round(ring.percent)))
    : 0;
  const safeTemp = Number.isFinite(effectiveTune.temperature)
    ? effectiveTune.temperature
    : DESKTOP_TEMPERATURE_SLIDER.min;
  const safeDraftN = Number.isFinite(effectiveTune.draftN)
    ? Math.min(6, Math.max(0, Math.round(effectiveTune.draftN)))
    : 0;

  const strokeColor = TONE_COLORS[ring.tone] ?? TONE_COLORS.calm;
  const safeMaxCtx = finPos(effectiveTune.maxCtx, DEFAULT_INITIAL_CTX);
  const safeNCtx = finPos(effectiveTune.nCtx, DEFAULT_INITIAL_CTX);
  const safeNBatch = finNonNeg(effectiveTune.nBatch);
  const safeNUbatch = finNonNeg(effectiveTune.nUbatch);
  const allowedTiers = useMemo(
    () => CONTEXT_TIERS.filter((tier) => tier <= safeMaxCtx),
    [safeMaxCtx]
  );

  const showMixBar = mixBarOpen || alwaysShowMixBar;

  return (
    <div ref={wrapRef} className="strata-composer-context-ring-wrap" style={WRAP_STYLE}>
      <Rx7800XtMixBarToggleButton
        isOpen={mixBarOpen}
        alwaysShow={alwaysShowMixBar}
        aria-controls={showMixBar ? mixBarId : undefined}
        onToggle={handleToggleMixBar}
      />

      <button
        type="button"
        className="strata-composer-context-ring"
        data-testid="rx7800xt-context-ring"
        data-tone={ring.tone}
        data-intent={effectiveTune.intent}
        data-ctx={ctxKnown ? ring.activeCtx : undefined}
        data-overridden={effectiveTune.isOverridden ? "true" : "false"}
        title={ctxKnown ? ring.tooltipText : "Context size unknown"}
        aria-label={ctxKnown ? ring.ariaLabel : "Context size unknown"}
        aria-expanded={popoverOpen}
        aria-controls={popoverOpen ? popoverId : undefined}
        onClick={() => {
          setPopoverOpen((prev) => !prev);
          onInspect?.(effectiveTune);
        }}
        style={RING_BTN_STYLE}
      >
        <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true" style={SVG_STYLE}>
          <circle
            cx="10"
            cy="10"
            r={safeRadius}
            fill="none"
            stroke="currentColor"
            strokeOpacity={0.18}
            strokeWidth={2.2}
          />
          <circle
            cx="10"
            cy="10"
            r={safeRadius}
            fill="none"
            stroke={strokeColor}
            strokeWidth={2.2}
            strokeLinecap="round"
            strokeDasharray={safeCircumference}
            strokeDashoffset={safeDashoffset}
            style={RING_STROKE_STYLE}
          />
        </svg>
      </button>

      {showMixBar && (
        <div id={mixBarId} data-testid="rx7800xt-mix-bar-dock" style={MIX_BAR_DOCK_STYLE}>
          <Rx7800XtMixDesktopBar
            osProfile={effectiveTune.osProfile}
            sessionThinkBudget={sessionThinkBudget}
            sessionTemperature={activeOverrides?.temperature ?? undefined}
            isOpen={mixBarOpen}
            alwaysShow={alwaysShowMixBar}
            onAlwaysShowChange={setAlwaysShowMixBar}
            currentModelPath={currentModelPath}
            rememberedModelRev={rememberedModelRev}
            onReloadRememberedModel={handleReloadRemembered}
            onApplyConfig={handleMixConfigApply}
          />
        </div>
      )}

      {popoverOpen && (
        <div
          id={popoverId}
          role="dialog"
          aria-modal="false"
          aria-label="RX 7800 XT Auto-Tune Inspector"
          data-testid="rx7800xt-context-popover"
          style={POPOVER_STYLE}
        >
          <div style={POPOVER_HEADER_STYLE}>
            <span>
              {effectiveTune.isOverridden
                ? "Manual Override"
                : `Auto (${effectiveTune.intentLabel})`}
            </span>
            <span style={TABULAR_MUTED_STYLE}>
              {ctxKnown ? `${safePercent}% · ${ring.tierLabel}` : "Context size unknown"}
            </span>
          </div>

          <label style={FIELD_LABEL_STYLE}>
            <div style={FIELD_ROW_STYLE}>
              <span>Temperature（通常チャット）</span>
              <span style={TABULAR_INK_STYLE}>{safeTemp.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={DESKTOP_TEMPERATURE_SLIDER.min}
              max={DESKTOP_TEMPERATURE_SLIDER.max}
              step={DESKTOP_TEMPERATURE_SLIDER.step}
              value={safeTemp}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (!Number.isFinite(v)) return;
                updateOverrides({ ...activeOverrides, temperature: v });
              }}
              style={RANGE_STYLE}
            />
          </label>

          <label style={FIELD_LABEL_STYLE}>
            <div>Context Window（起動案）</div>
            <select
              value={safeNCtx}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (!Number.isFinite(v) || v <= 0) return;
                updateOverrides({ ...activeOverrides, nCtx: v });
              }}
              style={POPOVER_SELECT_STYLE}
            >
              {allowedTiers.map((tier) => (
                <option key={tier} value={tier}>
                  {formatCtxK(tier)} ({tier.toLocaleString()} tokens)
                </option>
              ))}
            </select>
          </label>

          <label style={FIELD_LABEL_STYLE}>
            <div style={FIELD_ROW_STYLE}>
              <span>MTP Draft n（起動案）</span>
              <span style={TABULAR_INK_STYLE}>{safeDraftN}</span>
            </div>
            <input
              type="range"
              min={0}
              max={6}
              step={1}
              value={safeDraftN}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (!Number.isFinite(v)) return;
                updateOverrides({ ...activeOverrides, draftN: v });
              }}
              style={RANGE_STYLE}
            />
          </label>

          <label style={{ ...FIELD_LABEL_STYLE, marginBottom: 10 }}>
            <div>OS VRAM Profile（試算用）</div>
            <select
              value={effectiveTune.osProfile}
              onChange={(e) =>
                updateOverrides({ ...activeOverrides, osProfile: e.target.value as OsProfileId })
              }
              style={POPOVER_SELECT_STYLE}
            >
              {OS_PROFILE_LIST.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label} ({p.vramBudgetMib} MiB)
                </option>
              ))}
            </select>
          </label>

          <div style={FOOTER_STYLE}>
            <span style={TABULAR_MUTED_STYLE}>
              Batch案 {safeNBatch}/{safeNUbatch} · SSD未計測
            </span>
            <button
              type="button"
              onClick={() => updateOverrides(null)}
              disabled={!effectiveTune.isOverridden}
              style={{
                ...RESET_BTN_BASE,
                cursor: effectiveTune.isOverridden ? "pointer" : "default",
                opacity: effectiveTune.isOverridden ? 1 : 0.45,
              }}
            >
              Reset to Auto
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
