import { useId, useMemo, useRef, useState, type FC, type KeyboardEvent } from "react";
import {
  clampThinkBudget,
  extendThinkingBudget,
  formatThinkingSpeedSummary,
} from "../../lib/mixServeDesktopBridge.mjs";

export interface Rx7800XtThinkingPanelProps {
  thinkingText: string;
  thinkingTokens: number;
  elapsedMs: number;
  prefillTokS?: number | null;
  decodeTokS?: number | null;
  truncated?: boolean;
  estimated?: boolean;
  currentThinkBudget?: number;
  defaultOpen?: boolean;
  onOpenChange?: (open: boolean) => void;
  onExtendThinking?: (nextBudget: number) => void;
}

/**
 * Collapsible thinking block for Desktop chat messages.
 * Styled natively with upstream Strata --st-* design tokens.
 */
export const Rx7800XtThinkingPanel: FC<Rx7800XtThinkingPanelProps> = ({
  thinkingText,
  thinkingTokens,
  elapsedMs,
  prefillTokS = null,
  decodeTokS = null,
  truncated = false,
  estimated = false,
  currentThinkBudget = 768,
  defaultOpen = false,
  onOpenChange,
  onExtendThinking,
}) => {
  const [open, setOpen] = useState<boolean>(defaultOpen);
  const contentId = useId();
  const toggleBtnRef = useRef<HTMLButtonElement>(null);

  const safeTokens = Number.isFinite(thinkingTokens) && thinkingTokens >= 0 ? thinkingTokens : 0;
  const safeElapsedMs = Number.isFinite(elapsedMs) && elapsedMs >= 0 ? elapsedMs : 0;
  const safePrefill = typeof prefillTokS === "number" && Number.isFinite(prefillTokS) && prefillTokS >= 0 ? prefillTokS : null;
  const safeDecode = typeof decodeTokS === "number" && Number.isFinite(decodeTokS) && decodeTokS >= 0 ? decodeTokS : null;
  const safeBudget = Number.isFinite(currentThinkBudget) ? currentThinkBudget : 768;

  const summary = useMemo(
    () =>
      formatThinkingSpeedSummary({
        thinkingTokens: safeTokens,
        elapsedMs: safeElapsedMs,
        prefillTokS: safePrefill,
        decodeTokS: safeDecode,
        truncated,
        estimated,
      }),
    [safeTokens, safeElapsedMs, safePrefill, safeDecode, truncated, estimated]
  );

  const clampedCurrentBudget = clampThinkBudget(safeBudget);
  const nextBudget = extendThinkingBudget(clampedCurrentBudget, "step");
  const canExtend = nextBudget > clampedCurrentBudget;

  const handleToggle = () => {
    const next = !open;
    setOpen(next);
    onOpenChange?.(next);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.nativeEvent.isComposing || e.nativeEvent.keyCode === 229 || e.keyCode === 229 || e.key === "Process") return;
    if (open && e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      setOpen(false);
      onOpenChange?.(false);
      toggleBtnRef.current?.focus();
    }
  };

  return (
    <div
      className="rx7800xt-thinking-panel"
      data-testid="rx7800xt-thinking-panel"
      data-open={String(open)}
      data-truncated={String(summary.isTruncated)}
      onKeyDown={handleKeyDown}
      style={{
        borderRadius: "var(--st-r-md, 14px)",
        border: "1px solid var(--st-line-soft)",
        background: "var(--st-surface-2)",
        color: "var(--st-ink)",
        padding: "8px 12px",
        marginBottom: 8,
        fontSize: "var(--st-fs-xs, 12px)",
        fontFamily: "var(--st-font)",
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        <button
          ref={toggleBtnRef}
          type="button"
          aria-expanded={open}
          aria-controls={contentId}
          onClick={handleToggle}
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: 6,
            background: "transparent",
            border: "none",
            color: "var(--st-ink)",
            padding: 0,
            cursor: "pointer",
            fontWeight: 600,
            fontSize: "inherit",
            fontFamily: "inherit",
          }}
        >
          <span aria-hidden="true" style={{ color: "var(--st-ink-muted)" }}>{open ? "▾" : "▸"}</span>
          <span>{summary.headerLabelJa}</span>
        </button>

        {summary.speedBadge && (
          <span
            data-testid="rx7800xt-thinking-speed-badge"
            style={{ color: "var(--st-ink-muted)", fontVariantNumeric: "tabular-nums" }}
          >
            {summary.speedBadge}
          </span>
        )}

        {summary.isTruncated && canExtend && onExtendThinking && (
          <button
            type="button"
            data-testid="rx7800xt-thinking-extend-btn"
            onClick={() => onExtendThinking(nextBudget)}
            style={{
              marginLeft: "auto",
              padding: "3px 10px",
              borderRadius: "var(--st-r-pill, 9999px)",
              border: "1px solid var(--st-accent-surface-edge, var(--st-line))",
              background: "var(--st-accent-tint)",
              color: "var(--st-accent-text)",
              fontSize: 11,
              fontWeight: 500,
              cursor: "pointer",
            }}
          >
            次の回答の思考上限を延長 ({nextBudget})
          </button>
        )}
      </div>

      {open && (
        <pre
          id={contentId}
          tabIndex={0}
          data-testid="rx7800xt-thinking-content"
          style={{
            marginTop: 8,
            marginBottom: 0,
            paddingTop: 8,
            borderTop: "1px solid var(--st-line-soft)",
            whiteSpace: "pre-wrap",
            wordBreak: "break-word",
            fontFamily: "var(--st-font-mono)",
            color: "var(--st-ink-soft)",
            maxHeight: 280,
            overflowY: "auto",
          }}
        >
          {thinkingText}
        </pre>
      )}
    </div>
  );
};
