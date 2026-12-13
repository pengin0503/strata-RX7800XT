import { tr } from '../lib/i18n';
import { useCallback, useLayoutEffect, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { IconBtn } from './ui';
import { useSurfaceFocus } from '../lib/focus';
import { IME_COMMIT_WINDOW_MS } from '../lib/ime-enter';
import { measureFrame, placeAnchored } from '../lib/overlay-place';
/** True when a pointer event outside the popover and its anchor should dismiss it.
 *  Clicks inside a portaled modal dialog (.dialog-layer / aria-modal) never dismiss an underlying popover (#6516). */
export function shouldClosePopover(target: EventTarget | null, popover: Node | null, anchor: Node | null): boolean {
    const node = target as Node | null;
    if (!node) return false;
    if (popover?.contains(node) || anchor?.contains(node)) return false;
    const element = node instanceof Element ? node : (node as { parentElement?: Element | null }).parentElement ?? null;
    if (element?.closest?.('.dialog-layer, [role="dialog"][aria-modal="true"]')) return false;
    return true;
}

/** Anchored, non-modal surface. Focus and dismissal stay with its own trigger. */
export function Popover({ anchor, title, detail, onClose, children, above = false, width = 360 }: {
    anchor: HTMLElement | null;
    title: string;
    /** A short line to the right of the title, on the same row (the Subagents list puts its counts here). */
    detail?: ReactNode;
    onClose: () => void;
    children: ReactNode;
    above?: boolean;
    width?: number;
}) {
    const ref = useRef<HTMLDivElement>(null);
    const onCloseRef = useRef(onClose);
    onCloseRef.current = onClose;
    const [placed, setPlaced] = useState<{ left: number; top: number; maxWidth?: number; maxHeight?: number }>({ left: 12, top: 12 });
    useSurfaceFocus(!!anchor, ref);
    const close = useCallback(() => {
        onCloseRef.current();
        if (anchor?.isConnected) {
            try { anchor.focus({ preventScroll: true }); }
            catch { anchor.focus(); }
        }
    }, [anchor]);
    useLayoutEffect(() => {
        const place = () => {
            const { scale, viewport } = measureFrame();
            const r = anchor?.getBoundingClientRect();
            const el = ref.current;
            const naturalH = el ? Math.max(el.getBoundingClientRect().height, el.scrollHeight * scale) : 200 * scale;
            const home = { left: 12, top: 12, right: 12, bottom: 12 };
            const p = placeAnchored({
                anchor: r ?? home,
                size: { width: width * scale, height: naturalH },
                viewport,
                scale,
                gapBelow: above ? 9999 : 8,
                gapAbove: 10,
            });
            setPlaced(prev => (prev.left === p.left && prev.top === p.top && prev.maxWidth === p.maxWidth && prev.maxHeight === p.maxHeight
                ? prev
                : { left: p.left, top: p.top, maxWidth: p.maxWidth, maxHeight: p.maxHeight }));
        };
        place();
        const outside = (e: PointerEvent) => {
            if (shouldClosePopover(e.target, ref.current, anchor))
                onCloseRef.current();
        };
        let composing = false;
        let lastCompEnd = -Infinity;
        const onCompStart = () => { composing = true; };
        const onCompEnd = (e: CompositionEvent) => { composing = false; lastCompEnd = e.timeStamp; };
        const onKey = (e: KeyboardEvent) => {
            const justEnded = Number.isFinite(e.timeStamp) && e.timeStamp - lastCompEnd >= 0 && e.timeStamp - lastCompEnd <= IME_COMMIT_WINDOW_MS;
            if (composing || justEnded || e.isComposing || e.keyCode === 229 || e.key === 'Process') return;
            if (e.key === 'Escape') {
                e.preventDefault();
                e.stopPropagation();
                close();
            }
        };
        const resize = typeof ResizeObserver === 'function' ? new ResizeObserver(place) : null;
        if (ref.current && resize)
            resize.observe(ref.current);
        document.addEventListener('pointerdown', outside, true);
        document.addEventListener('compositionstart', onCompStart, true);
        document.addEventListener('compositionend', onCompEnd, true);
        document.addEventListener('keydown', onKey);
        window.addEventListener('resize', place);
        window.addEventListener('scroll', place, true);
        return () => {
            resize?.disconnect();
            document.removeEventListener('pointerdown', outside, true);
            document.removeEventListener('compositionstart', onCompStart, true);
            document.removeEventListener('compositionend', onCompEnd, true);
            document.removeEventListener('keydown', onKey);
            window.removeEventListener('resize', place);
            window.removeEventListener('scroll', place, true);
        };
    }, [anchor, width, above, close]);
    if (typeof document === 'undefined' || !document.body) return null;
    const titleStr = String(title ?? '');
    return createPortal(<div ref={ref} role="dialog" aria-label={tr(titleStr)} tabIndex={-1} className="telepop anchored-popover" style={{ left: placed.left, top: placed.top, zIndex: anchor?.closest('[role="dialog"]') ? 'var(--layer-dialog-popover)' : 'var(--layer-popover)', width, maxWidth: placed.maxWidth ?? 'calc(100vw - 24px)', maxHeight: placed.maxHeight ?? 'calc(100dvh - 24px)', overflowY: 'auto' }}><div className="telepop__head"><strong>{tr(titleStr)}</strong>{detail ? <span className="telepop__detail">{detail}</span> : null}<IconBtn name="x" title={tr("Close {0}", [titleStr.toLowerCase()])} onClick={close}/></div>{tr(children)}</div>, document.body);
}
