import { Suspense, useEffect, useState } from 'react';
import { LocalRlhfCompareCard, type LocalRlhfCompareCardProps } from '../components/LocalRlhfCompareCard';
import { tr } from '../lib/i18n';
import { lazyScreen } from '../lib/lazy-screen';
import { scrollBehavior } from '../lib/responsive';
import { formatStepDuration, type WorkLogSummary } from '../lib/work-log';
import { useImeKeys } from '../lib/ime-keys';
import { branchFrom } from '../lib/store';
import { Btn, Dialog, Icon, IconBtn, type IconName } from '../components/ui';
import { ArtifactCard } from '../components/ArtifactCard';
import { ChatMedia } from '../components/ChatMedia';
import { Markdown } from '../components/Markdown';
import { ActivityLine } from '../components/Deliverables';
import type { PreviewArtifact } from '../lib/artifacts';
import type { ChatMessage, Session } from '../lib/types';
import type { Quote } from '../lib/quotes';
import type { TimeSkipRun } from '../lib/time-skip';
import { cleanQuotePreview, formatResponseStatsParts, isFinitePositive, isImeComposingEvent, type BranchRequest, type ComposerAttachment, type SelectionPopup } from './ChatHelpers';

const TimeSkipWorking = lazyScreen(() => import('../components/TimeSkipWorking'), m => m.TimeSkipWorking);

export interface SlashMenuItem {
  id: string;
  label: string;
  hint: string;
  icon: IconName;
  run: () => void;
}

export function BranchChatDialog({ id, request, onClose }: { id: string; request: BranchRequest | null; onClose: () => void }) {
  const [title, setTitle] = useState('');
  const ime = useImeKeys();
  useEffect(() => {
    if (request) setTitle(request.initialTitle ?? '');
  }, [request]);
  const commit = () => {
    if (!request || !title.trim()) return;
    branchFrom(request.messageId, title.trim());
    onClose();
  };
  return (
    <Dialog open={!!request} compact title={tr('Branch from here')} onClose={onClose} actions={<><Btn onClick={onClose}>{tr('Cancel')}</Btn><Btn variant="primary" disabled={!title.trim()} onClick={commit}>{tr('New chat')}</Btn></>}>
      <label className="input-field" htmlFor={id}>
        <span>{tr('Chat name')}</span>
        <input
          className="st-input"
          id={id}
          value={title}
          autoFocus
          onFocus={e => { try { e.currentTarget.select(); } catch { } }}
          onChange={e => setTitle(e.target.value)}
          {...ime.events}
          onKeyDown={e => {
            if (ime.owns(e) || isImeComposingEvent(e.nativeEvent) || e.nativeEvent.isComposing || e.nativeEvent.keyCode === 229 || e.keyCode === 229 || e.key === 'Process') {
              if (e.key === 'Escape' || e.key === 'Enter') e.stopPropagation();
              return;
            }
            if (e.key === 'Enter' && title.trim()) {
              e.preventDefault();
              commit();
            }
          }}
        />
      </label>
    </Dialog>
  );
}

export function QuoteSelectionButton({
  selection,
  sessionId,
  onQuote,
}: {
  selection: SelectionPopup | null;
  sessionId: string | undefined;
  onQuote: (sessionId: string, sel: SelectionPopup) => void;
}) {
  if (!selection || !sessionId || !Number.isFinite(selection.x) || !Number.isFinite(selection.y)) return null;
  return (
    <button
      type="button"
      className="quote-selection"
      style={{ left: selection.x, top: selection.y }}
      onMouseDown={e => e.preventDefault()}
      onClick={() => onQuote(sessionId, selection)}
    >
      {tr('Quote')}
    </button>
  );
}

export function SlashMenuView({
  query,
  commands,
  cursor,
  onPick,
  onHover,
}: {
  query: string;
  commands: SlashMenuItem[];
  cursor: number;
  onPick: (c: SlashMenuItem) => void;
  onHover: (i: number) => void;
}) {
  const normalizedQuery = String(query ?? '').toLowerCase();
  const matches = (commands ?? []).filter(c => String(c?.label ?? '').slice(1).toLowerCase().startsWith(normalizedQuery));
  if (!matches.length) {
    return (
      <div className="slashmenu">
        <div className="slashmenu__empty small muted">{tr('No command matches \u201C/')}{query}”</div>
      </div>
    );
  }
  return (
    <div className="slashmenu" role="listbox" aria-label={tr('Commands')}>
      <div className="slashmenu__label">{tr('Commands')}</div>
      {tr(matches.map((c, i) => (
        <button key={c.id} type="button" role="option" aria-selected={i === cursor} className="slashmenu__item" data-active={i === cursor} onMouseEnter={() => onHover(i)} onMouseDown={e => e.preventDefault()} onClick={() => onPick(c)}>
          <Icon name={c.icon} size={16} />
          <span className="slashmenu__name">{tr(c.label)}</span>
          <span className="slashmenu__hint">{tr(c.hint)}</span>
        </button>
      )))}
    </div>
  );
}

export function QuoteChips({ quotes, session, onRemove }: { quotes: readonly Quote[]; session: Session | null; onRemove: (sessionId: string, quoteId: string) => void }) {
  if (!quotes?.length) return null;
  return (
    <div className="quotes">
      {tr(quotes.map(q => (
        <div className="quote" key={q.id}>
          <button
            type="button"
            className="quote__body"
            title={tr('Go to the quoted message')}
            onClick={() => {
              if (!q.messageId) return;
              const escaped = typeof CSS !== 'undefined' && typeof CSS.escape === 'function' ? CSS.escape(q.messageId) : q.messageId.replace(/["\\]/g, '\\$&');
              try {
                document.querySelector(`[data-message-id="${escaped}"]`)?.scrollIntoView({ block: 'center', behavior: scrollBehavior() });
              } catch { }
            }}
          >
            <span className="xs muted">{tr(q.role === 'user' ? 'Quoting you' : 'Quoting the assistant')}</span>
            <span className="quote__text">{cleanQuotePreview(q.text) || q.text}</span>
          </button>
          <IconBtn name="x" size={14} title={tr('Remove this quote')} onClick={() => { if (session) onRemove(session.id, q.id); }} />
        </div>
      )))}
    </div>
  );
}

export function ParkedList({ parked, session, onTakeBack }: { parked: readonly string[]; session: Session | null; onTakeBack: (sessionId: string, index: number) => void }) {
  if (!parked?.length) return null;
  return (
    <div className="parked" role="status">
      {tr(parked.map((text, i) => (
        <div className="parked__item" key={`${i}-${text}`}>
          <span className="xs muted">{tr('Waiting to send')}</span>
          <span className="parked__text" title={text}>{text}</span>
          <IconBtn name="x" size={14} title={tr('Take back')} onClick={() => { if (session) onTakeBack(session.id, i); }} />
        </div>
      )))}
    </div>
  );
}

export function AttachmentChips({ files, onPreview, onRemove }: { files: readonly ComposerAttachment[]; onPreview: (a: PreviewArtifact) => void; onRemove: (id: string) => void }) {
  if (!files?.length) return null;
  return (
    <div className="composer-attachments">
      {tr(files.map(a => (
        <div key={a.id} className="composer-att">
          {a.content ? (
            <button type="button" className="composer-att__btn" onClick={() => onPreview({ id: a.id, kind: 'markdown', title: a.name, content: a.content! })}>
              <Icon name="file" size={14} /><span>{a.name}</span>
            </button>
          ) : (
            <span className="composer-att__btn"><Icon name="file" size={14} /><span>{a.name}</span></span>
          )}
          <IconBtn name="x" size={12} title={tr('Remove {0}', [a.name])} onClick={() => onRemove(a.id)} />
        </div>
      )))}
    </div>
  );
}

export function WorkLogBody({ workLog, streaming }: { workLog: WorkLogSummary; streaming: boolean }) {
  const steps = Array.isArray(workLog?.steps) ? workLog.steps : [];
  const showTotal = Number.isFinite(workLog?.totalDurationMs) && workLog.totalDurationMs >= 500;
  return (
    <>
      <summary className="worklog-summary" data-live={streaming || undefined}>
        <span className="worklog-summary__label">{tr('Work log')}</span>
        {tr(showTotal ? <span className="worklog-summary__time">{formatStepDuration(workLog.totalDurationMs)}</span> : null)}
        <Icon name="chevron" size={12} className="worklog-summary__chev" />
        <span className="worklog-summary__count">{tr(steps.length === 1 ? '1 step' : '{0} steps', [steps.length])}</span>
      </summary>
      <ol className="worklog-list">
        {tr(steps.map(step => (
          <li key={step.key} className="worklog-step" data-kind={step.kind} data-live={step.live || undefined}>
            <span className="worklog-step__dot" aria-hidden="true"><Icon name={step.icon} size={12} /></span>
            <span className="worklog-step__body">
              <span className="worklog-step__title">{tr(step.title)}</span>
              {tr(step.badge ? <span className="worklog-step__badge">{tr(step.badge)}</span> : null)}
            </span>
            {tr(isFinitePositive(step.durationMs) ? <span className="worklog-step__dur">{formatStepDuration(step.durationMs)}</span> : null)}
          </li>
        )))}
      </ol>
    </>
  );
}

export function AssistantGroupedBlocks({
  message,
  activeSession,
  onOpenLink,
  onPreview,
  onClosePreview,
  onOpenFile,
  onOpenFolder,
}: {
  message: ChatMessage;
  activeSession: string | null;
  onOpenLink: (url: string) => void;
  onPreview: (a: PreviewArtifact) => void;
  onClosePreview: (id: string) => void;
  onOpenFile: (filePath: string, fileName: string) => void;
  onOpenFolder: (filePath: string, dirPath: string) => void;
}) {
  const blocks = Array.isArray(message?.blocks) ? message.blocks : [];
  const rlhfCompare = (message as unknown as { localRlhfCompare?: LocalRlhfCompareCardProps | null })?.localRlhfCompare ?? null;
  return (
    <>
      {rlhfCompare ? <LocalRlhfCompareCard {...rlhfCompare} /> : null}
      {blocks.map((b, i) =>
        b.kind === 'group' ? (
          <ActivityLine key={b.id} group={b} sessionId={activeSession ?? ''} onPreview={onPreview} />
        ) : (
          <Markdown key={i} text={b.text ?? ''} onOpenLink={onOpenLink} imageSession={activeSession} previewId={`${message.id}-b${i}`} onPreview={onPreview} onClosePreview={onClosePreview} onOpenFile={onOpenFile} onOpenFolder={onOpenFolder} />
        ),
      )}
    </>
  );
}

export function TypingIndicator() {
  return <span className="typing" aria-label={tr('Generating')}><i /><i /><i /></span>;
}

export function TimeSkipMessageCard({
  timeSkipId,
  timeSkipReal,
  timeSkipDone,
  timeSkipRun,
  activeSession,
  onOpenTimeSkip,
}: {
  timeSkipId?: string;
  timeSkipReal?: boolean;
  timeSkipDone: boolean;
  timeSkipRun?: TimeSkipRun;
  activeSession: string | null;
  onOpenTimeSkip: (id: string) => void;
}) {
  if (!timeSkipId) return null;
  if (timeSkipReal && !timeSkipDone && timeSkipRun) {
    return (
      <Suspense fallback={null}>
        <TimeSkipWorking run={timeSkipRun} sessionId={activeSession ?? ''} />
      </Suspense>
    );
  }
  if (!timeSkipReal || (timeSkipRun?.job?.files?.length ?? 0) > 0) {
    return (
      <button type="button" className="timeskip-chat-card" onClick={() => onOpenTimeSkip(timeSkipId)}>
        <Icon name="branch" size={20} />
        <span><strong>{tr('Time-skip')}</strong><span>{tr(timeSkipDone ? 'Result ready · compare versions' : 'Revising · follow progress')}</span></span>
        <Icon name="chevron" size={16} className="timeskip-card-arrow" />
      </button>
    );
  }
  return null;
}

export function MessageMediaAndArtifacts({ media, artifacts, onPreview }: { media: ChatMessage['media']; artifacts: ChatMessage['artifacts']; onPreview: (a: PreviewArtifact) => void }) {
  return (
    <>
      {tr(media?.length ? <ChatMedia items={media} onPreview={onPreview} /> : null)}
      {tr(artifacts?.length ? <div className="artifact-cards">{tr(artifacts.map(a => <ArtifactCard key={a.id} artifact={a} onPreview={onPreview} />))}</div> : null)}
    </>
  );
}

export function ResponseStats({ message }: { message: ChatMessage }) {
  if (!message) return null;
  const parts = formatResponseStatsParts(message);
  if (!parts.length) return null;
  return <span className="xs muted response-stats">{parts.join(' · ')}</span>;
}
