import { sessionTitle } from '../lib/session-title';
import { tr } from '../lib/i18n';
/** Conversation statistics are deliberately separate from engine telemetry. */
import { useCallback, useEffect, useMemo, useState } from 'react';
import { Btn, Dialog, IconBtn } from '../components/ui';
import { api } from '../lib/client';
import { tokens } from '../lib/format';
import { go, useStore } from '../lib/store';
import type { ChatMessage, Session, ToolCall } from '../lib/types';

const INSPECTOR_SECTIONS_KEY = 'strata.inspector-sections';

export function ContextPanel({ session, open, inline = false, onClose }: {
    session: Session | null;
    open: boolean;
    inline?: boolean;
    onClose: () => void;
}) {
    const library = useStore(s => s.library);
    const [agentStatus, setAgentStatus] = useState<{ state?: string; reason?: string } | null>(null);
    useEffect(() => {
        if (!open) return;
        let alive = true;
        const controller = new AbortController();
        void api.get<{ state?: string; reason?: string }>('/api/agent/status', controller.signal)
            .then(s => { if (alive && !controller.signal.aborted) setAgentStatus(s); })
            .catch(() => undefined);
        return () => { alive = false; controller.abort(); };
    }, [open]);
    const [expanded, setExpanded] = useState<Record<string, boolean>>(() => {
        try {
            if (typeof localStorage === 'undefined') return { conversation: true };
            const parsed: unknown = JSON.parse(localStorage.getItem(INSPECTOR_SECTIONS_KEY) ?? '{"conversation":true}');
            return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
                ? (parsed as Record<string, boolean>)
                : { conversation: true };
        }
        catch {
            return { conversation: true };
        }
    });

    const stats = useMemo(() => {
        if (!open) {
            return {
                messageCount: 0,
                calls: [] as ToolCall[],
                lastRequest: undefined as ChatMessage | undefined,
                usageKnown: false,
                usageLabel: 'Recorded tokens in / out',
                requestSize: null as number | null,
            };
        }
        const messages = Array.isArray(session?.messages) ? session.messages : [];
        const calls: ToolCall[] = [];
        let lastRequest: ChatMessage | undefined;
        let replyCount = 0;
        let allUsageKnown = true;
        let hasDemo = false;
        for (let i = 0; i < messages.length; i++) {
            const m = messages[i];
            if (!m) continue;
            if (Array.isArray(m.tools) && m.tools.length > 0) {
                for (let j = 0; j < m.tools.length; j++) calls.push(m.tools[j]);
            }
            if (m.role === 'assistant' && !m.streaming) {
                replyCount++;
                if (m.requestId) lastRequest = m;
                const src = m.usageSource ?? '';
                if (src !== 'reported' && src !== 'demo') allUsageKnown = false;
                if (src === 'demo') hasDemo = true;
            }
        }
        const usageKnown = session?.statsAvailable !== false && replyCount > 0 && allUsageKnown;
        const usageLabel = hasDemo ? 'Tokens in / out (example)' : 'Recorded tokens in / out';
        const requestSize = typeof lastRequest?.inputTokens === 'number' && Number.isFinite(lastRequest.inputTokens)
            && typeof lastRequest?.tokens === 'number' && Number.isFinite(lastRequest.tokens)
            ? lastRequest.inputTokens + lastRequest.tokens
            : null;
        return { messageCount: messages.length, calls, lastRequest, usageKnown, usageLabel, requestSize };
    }, [open, session?.messages, session?.statsAvailable]);

    const model = useMemo(
        () => (open ? library?.variants?.find(v => v.id === library.loaded) : undefined),
        [open, library?.variants, library?.loaded],
    );

    const change = useCallback((key: string, value: boolean) => {
        setExpanded(prev => {
            if (!!prev[key] === value) return prev;
            const next = { ...prev, [key]: value };
            try {
                if (typeof localStorage !== 'undefined') {
                    localStorage.setItem(INSPECTOR_SECTIONS_KEY, JSON.stringify(next));
                }
            }
            catch {
                /* ignore storage errors */
            }
            return next;
        });
    }, []);

    const { messageCount, calls, lastRequest, usageKnown, usageLabel, requestSize } = stats;
    const content = open ? <aside className="contextpanel" aria-label={tr("Conversation context")}>
    <header className="contextpanel__head st-card__head"><div><h2 className="h4">{tr("Conversation context")}</h2><p className="xs muted">{session ? sessionTitle(session) : tr('No conversation selected')}</p></div><IconBtn name="x" title={tr("Close conversation context")} onClick={onClose}/></header>
    <div className="contextpanel__body">
      <details className="disclosure" open={!!expanded.conversation} onToggle={e => change('conversation', e.currentTarget.open)}><summary>{tr("This conversation")}</summary><div>
        <dl className="summary-list"><div><dt>{tr("Messages")}</dt><dd>{messageCount}</dd></div><div><dt>{tr(usageLabel)}</dt><dd>{tr(usageKnown ? `${tokens(session?.tokensIn)} / ${tokens(session?.tokensOut)}` : 'Not available for every request')}</dd></div><div><dt>{tr("Last request size")}</dt><dd>{tr(requestSize === null ? 'Not available' : `${tokens(requestSize)}${typeof lastRequest?.contextMax === 'number' && Number.isFinite(lastRequest.contextMax) && lastRequest.contextMax > 0 ? ` / ${tokens(lastRequest.contextMax)}` : ''} tokens${lastRequest?.demo ? ' · Example' : ''}`)}</dd></div>{lastRequest?.model ? <div><dt>{tr("Answered by")}</dt><dd>{tr(lastRequest.model)}</dd></div> : null}</dl>
        <p className="xs muted">{tr("Request size is input plus output at completion. It is not a live reading of the model cache. Older messages may have no recorded usage.")}</p>
        {lastRequest?.skillsUsed?.length ? <p className="small">{tr("Instructions sent: ")}{tr(lastRequest.skillsUsed.join(', '))}.</p> : null}
      </div></details>
      <details className="disclosure" open={!!expanded.tools} onToggle={e => change('tools', e.currentTarget.open)}><summary>{tr("Tool activity \u00B7 ")}{calls.length}</summary><div>{calls.length ? calls.map((c, idx) => <div className="small" key={c.id ?? idx}>{c.name} · {tr(c.state)}</div>) : <p className="small muted">{tr("No tool calls in this conversation.")}</p>}<p className="xs muted">{agentStatus?.state === 'unavailable' ? tr(agentStatus.reason || "The coding assistant is not available in this environment.") : tr("Tools run according to the chat mode shown in the composer.")}</p></div></details>
      <details className="disclosure" open={!!expanded.engine} onToggle={e => change('engine', e.currentTarget.open)}><summary>{tr("Current engine")}</summary><div><p className="small">{tr(model?.label ?? 'No model loaded')}{tr(library?.mode === 'simulated' ? ' · Example' : '')}</p><p className="xs muted">{tr("The currently loaded model may differ from the model that answered earlier messages.")}</p><div className="row"><Btn size="sm" onClick={() => go('monitor')}>{tr("Monitor")}</Btn><Btn size="sm" onClick={() => go('tuning')}>{tr("Engine")}</Btn></div></div></details>
    </div>
  </aside> : null;
    if (inline)
        return content;
    return <Dialog open={open} title={tr("Conversation context")} onClose={onClose} sheet>{content}</Dialog>;
}
