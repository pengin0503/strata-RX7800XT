import { tr } from '../lib/i18n';
import { sessionTitle } from '../lib/session-title';
import { pauseForUpdate, resumeAfterUpdate } from '../lib/agent-pause';
import { UsageDashboard } from '../components/UsageDashboard';
import { lazyScreen } from '../lib/lazy-screen';
import { measureFrame } from '../lib/overlay-place';
import { timeSkipPrompt, timeSkipTabId } from '../lib/time-skip';
import { ChatToolbar } from '../components/ChatToolbar';
import { endPreviewDeferral, previewsDeferred } from '../lib/recovery';
import { messageArtifacts, openItem, syncArtifacts } from '../lib/preview-merge';
import { createImeGuard } from '../lib/ime-enter';
import { shouldFocusComposerOnReturn } from '../lib/composer-focus';
import { allCodePreviews, mainCodePreview } from '../lib/code-preview';
import { ArtifactPanel } from '../components/ArtifactPanel';
import { LiveBrowserPanel } from '../components/LiveBrowserPanel';
import { browserTabId, useBrowserView } from '../lib/browser-view';
import { PreviewResizeHandle } from '../components/PreviewResizeHandle';
import { previewWidth } from '../lib/preview-layout';
import { ComposerControls } from '../components/ComposerControls';
import { ChatPhotos } from '../components/ChatPhotos';
import { useChatPhotos, removeChatPhoto } from '../lib/chat-photos';
import { nativeState, useNative } from '../lib/native';
import { COMPACT_FILES_FROM, mainResult, previewOf } from '../lib/deliverables';
import { noModelNotice } from '../lib/no-model';
import { ReasoningBlock } from '../components/ReasoningBlock';
import { StageChecklist, deriveStages } from '../components/StageChecklist';
import { StatusLine } from '../components/StatusLine';
import { GoalBar } from '../components/GoalBar';
import { PlanCard, PlanPanel, QueuedMessages } from '../components/PlanCard';
import { FolderChip } from '../components/FolderChip';
import { DropZone, DROP_EVENT, pastedFiles } from '../components/DropZone';
import { DraftLines, FileCard, FilesSummary, SkillsUsed, WorkingFiles } from '../components/Deliverables';
import { queueMessage, usePlan, usePlanQuiet } from '../lib/plan';
import { plainFailureText } from '../lib/plain-errors';
import { contextRecovery } from '../lib/context-recovery';
import { useLiveStatus } from '../lib/live-status';
import { hasMeaningfulWorkSteps, summarizeWorkLog } from '../lib/work-log';
import { ApprovalDock } from '../components/ApprovalCard';
import { artifactFromUrl, type PreviewArtifact } from '../lib/artifacts';
import { openExternal } from '../lib/open-external';
import { busyPlan, isLiveFollowUp, parkedReady } from '../lib/while-busy';
import { composeNumbered, composeQuoted, parseQuoted, rememberQuoteSources, type Quote } from '../lib/quotes';
import { memo, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Markdown } from '../components/Markdown';
import { Icon, IconBtn, ErrorNotice, type IconName } from '../components/ui';
import { composerCap, scrollBehavior } from '../lib/responsive';
import { relTime, cx } from '../lib/format';
import { chosenRemote, hasModelToChat, showNoModelHint } from '../lib/composer-model';
import { addQuote, clearQuotes, removeQuote, createSubagentExample, getState, go, parkMessage, takeParked, pushToast, setPreviewTabClosed, setPreviewPanelClosed, markRead, retryLast, selectSession, rewindTo, sendMessage, steerMessage, stopStreaming, useStore } from '../lib/store';
import { CopyBtn } from '../components/CopyBtn';
import { KEYS_UP, PILL_DISTANCE, distanceFromBottom, followAfterScroll, wheelLeavesBottom } from '../lib/follow-scroll';
import { getSlashCommands } from '../lib/commands';
import { useLocation } from '../lib/router';
import { composerSends } from '../lib/shortcut-bindings';
import type { Session, ToolCall } from '../lib/types';
import { shownToolCard } from '../lib/tool-cards';
import {
  NO_PARKED, NO_QUOTES, buildSubmissionText, closePreviewTabWithCleanup, collectSessionPreviews,
  computeExtraPreviewTabs, computePromptOffset, formatMessageTimestamp, getSavedDraftRaw,
  openInlineFileForSession, openInlineFolderForSession, pruneMap, readSelectionPopup,
  restoreSessionScroll, safeRandomId, scrollElementToLastPrompt, useBlobUrls, useBrowserStepAutoOpen,
  useComposerClearance, useComposerDraft, useFocusFrame, useFocusModeNav, useJustFinished,
  useMountedRef, useSelectedPreviewSync, useSlashOutsideClick, useSplitPane, writeSavedDraft,
  type BranchRequest, type ComposerAttachment, type ComposerHandle, type ComposerProps,
  type MessageViewProps, type SelectionPopup, type SentQuotesProps,
} from './ChatHelpers';
import {
  AssistantGroupedBlocks, AttachmentChips, BranchChatDialog, MessageMediaAndArtifacts, ParkedList,
  QuoteChips, QuoteSelectionButton, ResponseStats, SlashMenuView, TimeSkipMessageCard, TypingIndicator, WorkLogBody,
} from './ChatParts';

const TimeSkipPanel = lazyScreen(() => import('../components/TimeSkipPanel'), m => m.TimeSkipPanel);
const SLASH_ONLY_RE = /^\/\S*$/;
const ANY_WHITESPACE_RE = /\s/;
const NO_SLASH_MATCHES: SlashCommand[] = [];

export function ChatScreen() {
  const location = useLocation();
  const activeId = useStore(s => s.activeSession);
  const wantedId = location.param ?? activeId;
  const session: Session | null = useStore(s => s.sessions.find(x => x.id === wantedId) ?? s.sessions[0] ?? null);
  const library = useStore(s => s.library);
  const chatMode = session?.preferences?.mode ?? useStore(s => s.chatDefaults.mode);
  const streaming = useStore(s => s.streaming);
  const whileBusy = useStore(s => s.whileBusy);
  const numberQuotes = useStore(s => s.numberQuotes);
  const setup = useStore(s => s.setup);
  const setupFlag = useStore(s => s.setupOpen);
  const setupVisible = location.route === 'setup' || setupFlag || !!setup && !setup.complete && !setup.dismissed;

  const mountedRef = useMountedRef();
  const messageCount = session?.messages?.length ?? 0;
  useEffect(() => {
    if (session && session.id === activeId && !streaming) markRead(session.id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [session?.id, messageCount, streaming]);

  const parked = useStore(s => (session ? s.parked[session.id] : undefined));
  const quotes = useStore(s => (session ? s.quotes[session.id] : undefined)) ?? NO_QUOTES;
  const [selection, setSelection] = useState<SelectionPopup | null>(null);
  const scroller = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const read = () => setSelection(readSelectionPopup(scroller.current, () => measureFrame()));
    document.addEventListener('selectionchange', read);
    return () => document.removeEventListener('selectionchange', read);
  }, [session?.id]);

  useEffect(() => {
    if (!session || !parkedReady(session.id, activeId, streaming, parked?.length ?? 0))
      return;
    const next = takeParked(session.id);
    if (next !== undefined)
      void sendMessage(next);
  }, [streaming, parked?.length, session?.id, activeId]);

  const composerRef = useRef<ComposerHandle | null>(null);
  const steering = useRef(new Set<string>());
  useEffect(() => () => { steering.current.clear(); }, []);
  useEffect(() => {
    if (session && session.id !== activeId) selectSession(session.id);
  }, [session?.id, activeId]);

  const splitRef = useRef<HTMLDivElement>(null);
  const { splitWidth, previewFraction, setPreviewFraction, expanded, setExpanded } = useSplitPane(splitRef, session?.id);
  const [previews, setPreviews] = useState<PreviewArtifact[]>([]);
  const [selectedPreview, setSelectedPreview] = useState<string | null>(null);
  const plan = usePlan(session?.id);
  const planTabId = session ? `plan:${session.id}` : '';
  const browserView = useBrowserView(session?.id);
  const liveBrowserId = session ? browserTabId(session.id) : '';
  const { allTimeSkipRuns, timeSkipRuns, planTab, browserTab, extraTabs } = useMemo(
    () => computeExtraPreviewTabs(session, plan, browserView, liveBrowserId, planTabId),
    [session, plan, browserView, liveBrowserId, planTabId],
  );
  const timeSkipById = useMemo(
    () => new Map(allTimeSkipRuns.map(r => [r.id, r])),
    [allTimeSkipRuns],
  );
  const timeSkipTabById = useMemo(
    () => new Map(timeSkipRuns.map(r => [timeSkipTabId(r.id), r])),
    [timeSkipRuns],
  );
  const planShown = planTab.length > 0 && selectedPreview === planTabId;
  const planRunId = plan?.state === 'running' ? plan.id : '';
  useEffect(() => {
    if (planRunId && planTabId && !session?.closedPreviews?.includes(planTabId)) setSelectedPreview(planTabId);
  }, [planRunId]);

  const browserShown = browserTab.length > 0 && selectedPreview === liveBrowserId;
  useBrowserStepAutoOpen(session?.id, liveBrowserId, browserView, setSelectedPreview);

  const resolvedPreview = selectedPreview && (previews.some(p => p.id === selectedPreview) || extraTabs.some(t => t.id === selectedPreview)) ? selectedPreview : null;
  const selectedRun = resolvedPreview ? timeSkipTabById.get(resolvedPreview) : undefined;
  const inlinePreview = splitWidth >= (selectedRun || planShown || browserShown ? 760 : 840);
  const paneWidth = previewWidth(splitWidth, previewFraction);
  const splitStyle = inlinePreview && resolvedPreview && !expanded ? { gridTemplateColumns: `minmax(0,1fr) ${paneWidth}px` } : undefined;
  const resizeHandle = !setupVisible && inlinePreview && resolvedPreview && !expanded
    ? <PreviewResizeHandle container={splitRef} total={splitWidth} fraction={previewFraction} onChange={setPreviewFraction} controls={selectedRun ? 'time-skip-content' : planShown ? 'plan-content' : browserShown ? 'browser-content' : 'artifact-content'} />
    : null;

  const runCount = timeSkipRuns.length;
  const previewCount = session?.messages?.reduce((n, m) => n + (m.artifacts?.length ?? 0), 0) ?? 0;
  const blobUrls = useBlobUrls();

  useEffect(() => {
    const visible = collectSessionPreviews(session).filter(a => !session?.closedPreviews?.includes(a.id));
    blobUrls.retainOnly(new Set(visible.map(a => a.url).filter((u): u is string => !!u?.startsWith('blob:'))));
    setPreviews(visible);
    setSelectedPreview(session && previewsDeferred(session.id) || session?.closedPreviews?.includes(session.previewOpen ?? '') ? null : session?.previewOpen?.startsWith('time-skip:') && !timeSkipTabById.has(session.previewOpen) ? null : session?.previewOpen ?? null);
  }, [session?.id]);

  useEffect(() => {
    const items = messageArtifacts(session?.messages);
    if (items.length) setPreviews(old => syncArtifacts(old, items, session?.closedPreviews));
  }, [previewCount]);

  useEffect(() => {
    const id = session?.previewOpen;
    if (id?.startsWith('time-skip:') && timeSkipTabById.has(id) && !session?.closedPreviews?.includes(id) && !(session && previewsDeferred(session.id)))
      setSelectedPreview(id);
  }, [session?.id, runCount]);

  function openPreview(item: PreviewArtifact) {
    endPreviewDeferral();
    const prevItem = previews.find(p => p.id === item.id);
    if (prevItem?.url?.startsWith('blob:') && prevItem.url !== item.url) blobUrls.revokeUrl(prevItem.url);
    blobUrls.trackUrl(item.url);
    setPreviewTabClosed(session?.id, item.id, false, item.id);
    setPreviews(old => openItem(old, item));
    setSelectedPreview(item.id);
  }

  const replyWasStreaming = useRef<Map<string, boolean>>(new Map());
  const lastReply = useMemo(() => {
    const msgs = session?.messages;
    if (!msgs) return undefined;
    for (let i = msgs.length - 1; i >= 0; i--) {
      if (msgs[i].role === 'assistant') return msgs[i];
    }
    return undefined;
  }, [session?.messages]);
  useEffect(() => {
    if (!session || !lastReply) return;
    const before = replyWasStreaming.current.get(lastReply.id);
    replyWasStreaming.current.set(lastReply.id, !!lastReply.streaming);
    pruneMap(replyWasStreaming.current);
    if (before !== true || lastReply.streaming || lastReply.error) return;
    const main = mainResult(lastReply.deliverables, lastReply.content);
    if (!main) {
      const page = lastReply.blocks?.some(b => b.kind === 'group') ? null : mainCodePreview(lastReply.id, lastReply.content ?? '');
      if (page) { openPreview(page); return; }
      const snippets = allCodePreviews(lastReply.id, lastReply.content ?? '');
      if (snippets.length) setPreviews(old => syncArtifacts(old, snippets, session?.closedPreviews));
      return;
    }
    const sessionId = session.id;
    void previewOf(sessionId, main).then(item => {
      if (mountedRef.current && getState().activeSession === sessionId) openPreview(item);
    }, () => { });
  }, [lastReply?.id, lastReply?.streaming]);

  useSelectedPreviewSync(resolvedPreview, setupVisible);

  const scheduleFocus = useFocusFrame();
  const textarea = useRef<HTMLTextAreaElement>(null);

  function closeTab(id: string) {
    closePreviewTabWithCleanup({
      id, sessionId: session?.id, liveBrowserId, previews, extraTabs, selectedPreview,
      revokeUrl: blobUrls.revokeUrl, setPreviews, setSelectedPreview, setExpanded,
      onEmptyFocus: () => scheduleFocus(() => textarea.current?.focus()),
    });
  }
  function closePreviewPanel() { setPreviewPanelClosed(session?.id); }
  function selectPreview(id: string) {
    endPreviewDeferral();
    setSelectedPreview(id);
    setPreviewTabClosed(session?.id, id, false, id);
  }

  const [branchRequest, setBranchRequest] = useState<BranchRequest | null>(null);
  function requestBranch(messageId: string) {
    setBranchRequest({ messageId, initialTitle: session ? `${sessionTitle(session)} (branch)` : tr('New chat') });
  }
  function openTimeSkip(id: string) { selectPreview(timeSkipTabId(id)); }
  function openLink(url: string) {
    const item = artifactFromUrl(url);
    if (!item) return;
    if (item.kind === 'website') {
      void openExternal(url);
      return;
    }
    openPreview(item);
  }
  function openInlineFile(filePath: string, fileName: string, messageText?: string) {
    openInlineFileForSession(session?.id, filePath, fileName, messageText, mountedRef, openPreview);
  }
  function openInlineFolder(filePath: string, dirPath: string) {
    openInlineFolderForSession(session?.id, filePath, dirPath);
  }

  const latestHandlers = useRef({ editPrompt, openPreview, closeTab, openTimeSkip, openLink, openInlineFile, openInlineFolder, requestBranch });
  latestHandlers.current = { editPrompt, openPreview, closeTab, openTimeSkip, openLink, openInlineFile, openInlineFolder, requestBranch };
  const messageHandlers = useMemo(() => ({
    onEditPrompt: (text: string) => latestHandlers.current.editPrompt(text),
    onPreview: (a: PreviewArtifact) => latestHandlers.current.openPreview(a),
    onClosePreview: (id: string) => latestHandlers.current.closeTab(id),
    onOpenTimeSkip: (id: string) => latestHandlers.current.openTimeSkip(id),
    onOpenLink: (url: string) => latestHandlers.current.openLink(url),
    onOpenFile: (filePath: string, fileName: string, messageText?: string) => latestHandlers.current.openInlineFile(filePath, fileName, messageText),
    onOpenFolder: (filePath: string, dirPath: string) => latestHandlers.current.openInlineFolder(filePath, dirPath),
    onRequestBranch: (messageId: string) => latestHandlers.current.requestBranch(messageId),
  }), []);

  const focusMode = useStore(s => s.focus);
  const scrollPositions = useRef<Map<string, number>>(new Map());
  const [awayFromBottom, setAwayFromBottom] = useState(false);
  const [lastPromptOff, setLastPromptOff] = useState<'up' | 'down' | null>(null);
  const justFinished = useJustFinished(streaming);
  const pinned = useRef(true);
  const readerInput = useRef(0);
  const jumpingToPrompt = useRef(false);
  const markReaderInput = () => {
    readerInput.current = Date.now();
    jumpingToPrompt.current = false;
  };
  const seenMessages = useRef(0);
  const streamingRef = useRef(streaming);
  streamingRef.current = streaming;

  const scrollToLatest = useCallback((smooth = true) => {
    const el = scroller.current;
    if (!el || !el.isConnected) return;
    jumpingToPrompt.current = false;
    pinned.current = true;
    el.scrollTo({ top: el.scrollHeight, behavior: smooth && !streamingRef.current ? scrollBehavior() : 'auto' });
    setAwayFromBottom(false);
  }, []);

  const scrollToLastPrompt = useCallback(() => {
    const el = scroller.current;
    if (!el || !el.isConnected) return;
    pinned.current = false;
    jumpingToPrompt.current = true;
    scrollElementToLastPrompt(el);
  }, []);

  const promptOffsetRaf = useRef(0);
  const schedulePromptOffset = useCallback((el: HTMLElement | null) => {
    if (!el || !el.isConnected) return;
    if (typeof requestAnimationFrame !== 'function') {
      setLastPromptOff(computePromptOffset(el));
      return;
    }
    if (promptOffsetRaf.current) return;
    promptOffsetRaf.current = requestAnimationFrame(() => {
      promptOffsetRaf.current = 0;
      const cur = scroller.current;
      if (cur && cur.isConnected) setLastPromptOff(computePromptOffset(cur));
    });
  }, []);
  useEffect(() => () => {
    if (promptOffsetRaf.current && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(promptOffsetRaf.current);
      promptOffsetRaf.current = 0;
    }
  }, []);

  useEffect(() => {
    const el = scroller.current;
    const inner = el?.querySelector('.chat__inner');
    if (!el || !inner || typeof ResizeObserver === 'undefined') return undefined;
    const ro = new ResizeObserver(() => {
      if (!el.isConnected) return;
      // Previously skipped turns can shrink as they are laid out. The transcript
      // may reach the end without a scroll event, including after a size change.
      if (!pinned.current) {
        const distance = distanceFromBottom(el);
        pinned.current = followAfterScroll(distance, false, Infinity, streamingRef.current);
        setAwayFromBottom(distance > PILL_DISTANCE);
      }
      if (pinned.current && readerHasSelection(el)) {
        // Words are selected: the view stays where they are (#3818); the way back to the newest message is offered.
        pinned.current = false;
        setAwayFromBottom(distanceFromBottom(el) > PILL_DISTANCE);
      }
      if (pinned.current)
        el.scrollTop = el.scrollHeight;
      schedulePromptOffset(el);
    });
    // A taller composer adds bottom padding without changing the transcript's
    // content box. Observe both so a reader at the end still sees the last turn.
    ro.observe(inner, { box: 'border-box' });
    ro.observe(el);
    return () => {
      ro.disconnect();
    };
  }, [session?.id, messageCount === 0, schedulePromptOffset]);

  const remote = useStore(s => s.remoteModel);
  const providers = useStore(s => s.providers);
  const apiModel = chosenRemote(providers, remote)?.model;
  const loaded = apiModel ?? library?.variants?.find(v => v.id === library.loaded) ?? null;

  useEffect(() => {
    const el = scroller.current;
    if (!el || !el.isConnected || (session?.showcase && !streaming)) return;
    const count = session?.messages?.length ?? 0;
    const sent = count > seenMessages.current && session?.messages.slice(seenMessages.current).some(message => message.role === 'user');
    seenMessages.current = count;
    if (pinned.current && !sent && readerHasSelection(el)) {
      pinned.current = false;
      setAwayFromBottom(distanceFromBottom(el) > PILL_DISTANCE);
    }
    if (pinned.current || sent) scrollToLatest();
    schedulePromptOffset(el);
  }, [session?.messages?.length, session?.messages?.at(-1)?.content, scrollToLatest, schedulePromptOffset]);

  useEffect(() => {
    const el = scroller.current;
    if (!el || !session) return;
    seenMessages.current = session.messages?.length ?? 0;
    jumpingToPrompt.current = false;
    const restored = restoreSessionScroll(el, session, scrollPositions.current.get(session.id));
    pinned.current = restored.pinned;
    setAwayFromBottom(restored.awayFromBottom);
    setLastPromptOff(restored.lastPromptOff);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [session?.id]);

  function editPrompt(text: string) {
    composerRef.current?.setDraft(text);
    scheduleFocus(() => textarea.current?.focus());
  }

  useFocusModeNav(focusMode, scroller, pinned, setAwayFromBottom);

  const nativeReady = useNative(n => !!n?.instances?.some(i => i.status === 'ready'));
  const queuedPhotos = useChatPhotos(session?.id);
  const readyForChat = !!loaded || nativeReady;
  useEffect(() => {
    if (setupVisible || !readyForChat || messageCount) return;
    if (scroller.current?.querySelector('.usage-home') && shouldFocusComposerOnReturn(document, textarea.current)) {
      textarea.current?.focus({ preventScroll: true });
    }
  }, [setupVisible, readyForChat, session?.id, messageCount]);

  const submit = useCallback((rawDraft: string, actions: { setDraft: (v: string) => void; clearAttachments: () => void; getDraft: () => string }, attachments?: ComposerAttachment[]) => {
    if (session && getState().agentAsks[session.id]?.length) {
      document.querySelector<HTMLInputElement>('.askq .askq__own:not(:disabled)')?.focus();
      return;
    }
    const text = buildSubmissionText(rawDraft, attachments);
    if (text === '/pause-for-update') { actions.setDraft(''); actions.clearAttachments(); void pauseForUpdate(); return; }
    if (text === '/resume-agents') { actions.setDraft(''); actions.clearAttachments(); void resumeAfterUpdate(); return; }
    if (!text && !queuedPhotos.length) return;
    if (streaming) {
      if (!text || !session) return;
      const plan = busyPlan(whileBusy);
      const out = quotedMessage(quotes, text, numberQuotes);
      const sid = session.id;
      if (plan === 'steer') {
        const id = sid;
        const key = `strata.chat-draft.${id}`;
        if (steering.current.has(id)) return;
        steering.current.add(id);
        const sent = Promise.resolve().then(() => (queuedPhotos.length ? false : steerMessage(id, out)));
        void sent.then(delivered => {
          if (!delivered) parkMessage(id, out);
          if (getSavedDraftRaw(key) === rawDraft || (mountedRef.current && actions.getDraft() === rawDraft)) {
            writeSavedDraft(key, '');
            if (mountedRef.current && getState().activeSession === id) { actions.setDraft(''); actions.clearAttachments(); }
          }
          if (getState().quotes[id] === quotes) clearQuotes(id);
        }, error => {
          pushToast('error', plainFailureText(error instanceof Error ? error.message : String(error)).message);
        }).finally(() => steering.current.delete(id));
        return;
      }
      actions.setDraft('');
      actions.clearAttachments();
      void queueMessage(session.id, out).then(
        ok => {
          if (ok) { clearQuotes(sid); return; }
          if (plan === 'goal') { clearQuotes(session.id); parkMessage(session.id, out); return; }
          if (mountedRef.current && getState().activeSession === sid) actions.setDraft(text);
          pushToast('info', tr('The assistant is still answering'), tr('Send your message when it has finished.'));
        },
        e => {
          if (mountedRef.current && getState().activeSession === sid) actions.setDraft(text);
          pushToast('error', tr('The message was not queued'), plainFailureText(e instanceof Error ? e.message : String(e)).message);
        },
      );
      return;
    }
    const timeSkip = timeSkipPrompt(text);
    if (timeSkip === '') { pushToast('info', 'Add a prompt after /time-skip'); return; }
    if (timeSkip === null) {
      const why = noModelNotice(nativeState(), { libraryLoaded: !!loaded });
      if (why) { pushToast('info', tr(why.title), tr(why.message)); return; }
    }
    actions.setDraft('');
    actions.clearAttachments();
    if (session) clearQuotes(session.id);
    void sendMessage(session ? quotedMessage(quotes, text, numberQuotes) : text);
  }, [session, queuedPhotos.length, streaming, whileBusy, quotes, numberQuotes, loaded]);

  const onComposerKey = useCallback((_e: React.KeyboardEvent) => { }, []);

  if (!session) {
    return (<>
      <ChatToolbar onPauseForUpdate={pauseForUpdate} onResumeAfterUpdate={resumeAfterUpdate} previewWidth={paneWidth} extraTabs={extraTabs} session={session} items={previews} onCloseTab={closeTab} selected={setupVisible ? null : resolvedPreview} onSelect={selectPreview} onClose={() => { setSelectedPreview(null); setExpanded(false); closePreviewPanel(); }} inline={inlinePreview} expanded={expanded} onExpand={() => setExpanded(v => !v)} />
      <div className="chatsplit" style={splitStyle} data-timeskip={!!selectedRun || undefined} ref={splitRef} data-preview={!!resolvedPreview && inlinePreview || undefined} data-expanded={expanded && !!resolvedPreview && inlinePreview || undefined}>
        <DropZone className="chatcol">
          <div className="main__body chat" ref={scroller}>
            {tr(awayFromBottom ? (<button type="button" className="jumplatest" data-finished={justFinished || undefined} aria-label={tr("Scroll to the latest message")} title={tr("Scroll to the latest message")} onClick={() => scrollToLatest()}><Icon name="chevron" size={18} /></button>) : null)}
            <div className="chat__inner">
              <UsageDashboard loaded={!!loaded} onPickPrompt={text => { composerRef.current?.setDraft(text); scheduleFocus(() => textarea.current?.focus()); }} />
            </div>
          </div>
          <Composer composerRef={composerRef} loaded={!!loaded} streaming={streaming} onSubmit={submit} onKey={onComposerKey} session={session} onPreview={openPreview} textareaRef={textarea} />
        </DropZone>
        <ArtifactPanel items={previews} onCloseTab={closeTab} selected={setupVisible ? null : resolvedPreview} onSelect={selectPreview} onClose={() => { setSelectedPreview(null); closePreviewPanel(); }} inline={inlinePreview} />
        {tr(resizeHandle)}
      </div>
    </>);
  }

  return (<>
    <QuoteSelectionButton selection={selection} sessionId={session.id} onQuote={(sid, sel) => { addQuote(sid, sel.text, sel.messageId, sel.role); try { window.getSelection()?.removeAllRanges(); } catch { } setSelection(null); }} />
    <ChatToolbar onPauseForUpdate={pauseForUpdate} onResumeAfterUpdate={resumeAfterUpdate} previewWidth={paneWidth} extraTabs={extraTabs} session={session} items={previews} onCloseTab={closeTab} selected={setupVisible ? null : resolvedPreview} onSelect={selectPreview} onClose={() => { setSelectedPreview(null); setExpanded(false); closePreviewPanel(); }} inline={inlinePreview} expanded={expanded} onExpand={() => setExpanded(v => !v)} />
    <div className="chatsplit" style={splitStyle} data-timeskip={!!selectedRun || undefined} ref={splitRef} data-preview={!!resolvedPreview && inlinePreview || undefined} data-expanded={expanded && !!resolvedPreview && inlinePreview || undefined}>
      <DropZone className="chatcol">
        <div
          className="main__body chat"
          ref={scroller}
          onScroll={e => {
            const el = e.currentTarget;
            if (session) { scrollPositions.current.set(session.id, el.scrollTop); pruneMap(scrollPositions.current); }
            const distance = distanceFromBottom(el);
            pinned.current = followAfterScroll(distance, pinned.current, Date.now() - readerInput.current, streamingRef.current);
            setAwayFromBottom(distance > PILL_DISTANCE);
            schedulePromptOffset(el);
          }}
          onScrollEnd={e => {
            // Off-screen turns get their real heights during a jump. Align once
            // after scrolling settles, unless the reader has taken over.
            if (!jumpingToPrompt.current) return;
            jumpingToPrompt.current = false;
            scrollElementToLastPrompt(e.currentTarget, 'instant');
          }}
          onWheel={e => {
            markReaderInput();
            if (wheelLeavesBottom(e.deltaY) && e.currentTarget.scrollTop > 0) pinned.current = false;
          }}
          onTouchMove={markReaderInput}
          onPointerDown={markReaderInput}
          onKeyDown={e => {
            if (e.nativeEvent.isComposing || e.keyCode === 229 || e.key === 'Process') return;
            markReaderInput();
            if (KEYS_UP.has(e.key) && e.target === e.currentTarget && e.currentTarget.scrollTop > 0) pinned.current = false;
          }}
        >
          <div className="chat__inner">
            {tr(messageCount === 0 ? (session.statsAvailable === false ? <p className="small muted">{tr("Editing from an earlier message. Update the prompt below.")}</p> :
              <UsageDashboard loaded={!!loaded} onPickPrompt={text => { composerRef.current?.setDraft(text); scheduleFocus(() => textarea.current?.focus()); }} />) : ((session.messages ?? []).map((m, i) => {
              const tsRun = m.timeSkipId ? timeSkipById.get(m.timeSkipId) : undefined;
              return (<Message key={m.id} message={m} isLast={i === messageCount - 1} chatMode={chatMode} onEditPrompt={messageHandlers.onEditPrompt} onPreview={messageHandlers.onPreview} onClosePreview={messageHandlers.onClosePreview} onOpenTimeSkip={messageHandlers.onOpenTimeSkip} timeSkipDone={!!tsRun?.completedAt} timeSkipReal={!!tsRun?.job} timeSkipRun={tsRun} onOpenLink={messageHandlers.onOpenLink} onOpenFile={messageHandlers.onOpenFile} onOpenFolder={messageHandlers.onOpenFolder} onRequestBranch={messageHandlers.onRequestBranch} />);
            })))}
            <QueuedMessages chatId={session.id} />
          </div>
        </div>
        <div className="jumplatest-row">{tr(lastPromptOff || awayFromBottom ? (<div className="jumplatest-group">{tr(lastPromptOff ? (<button type="button" className="jumplatest jumplatest--prompt" data-dir={lastPromptOff} aria-label={tr("Jump to your last prompt")} title={tr("Jump to your last prompt")} onClick={() => scrollToLastPrompt()}><Icon name="arrow-up" size={18} /></button>) : null)}{tr(awayFromBottom ? (<button type="button" className="jumplatest" data-finished={justFinished || undefined} aria-label={tr("Scroll to the latest message")} title={tr("Scroll to the latest message")} onClick={() => scrollToLatest()}><Icon name="chevron" size={18} /></button>) : null)}</div>) : null)}</div>
        <Composer composerRef={composerRef} loaded={!!loaded} streaming={streaming} onSubmit={submit} onKey={onComposerKey} session={session} onPreview={openPreview} textareaRef={textarea} />
      </DropZone>
      {tr(!setupVisible && selectedRun && session ? <Suspense fallback={null}><TimeSkipPanel key={selectedRun.id} run={selectedRun} sessionId={session.id} inline={inlinePreview} expanded={expanded} onCompare={setExpanded} onPreview={openPreview} onClose={() => { setSelectedPreview(null); setExpanded(false); closePreviewPanel(); }} /></Suspense> : null)}
      {tr(!setupVisible && planShown ? <PlanPanel chatId={session?.id} /> : null)}
      {tr(!setupVisible && browserShown && browserView ? <LiveBrowserPanel view={browserView} inline={inlinePreview} onOpenHtmlPreview={openPreview} onClose={() => closeTab(liveBrowserId)} /> : null)}
      <ArtifactPanel items={previews} onCloseTab={closeTab} selected={setupVisible || planShown || browserShown ? null : resolvedPreview} onSelect={selectPreview} onClose={() => { setSelectedPreview(null); closePreviewPanel(); }} inline={inlinePreview} />
      {tr(resizeHandle)}
    </div>
    <BranchChatDialog id="branch-chat-name" request={branchRequest} onClose={() => setBranchRequest(null)} />
  </>);
}

interface SlashCommand {
  id: string;
  label: string;
  hint: string;
  icon: IconName;
  run: () => void;
}

function useSlashCommands(clear: () => void, setDraft: (value: string) => void): SlashCommand[] {
  const demo = useStore(s => s.library?.mode === 'simulated');
  return useMemo(() => [
    { id: 'time-skip', label: '/time-skip', hint: 'Try a change on a copy, check it, and keep it only if it is better', icon: 'branch', run: () => setDraft('/time-skip ') },
    { id: 'goal', label: '/goal', hint: 'Set a goal and let the assistant keep working until it is done', icon: 'bolt', run: () => setDraft('/goal ') },
    { id: 'plan', label: '/plan', hint: 'Have the assistant write a plan first; nothing runs until you approve it', icon: 'check', run: () => setDraft('/plan ') },
    { id: 'research', label: '/research', hint: 'Search the web, read the pages and answer with sources', icon: 'search', run: () => setDraft('/research ') },
    { id: 'compact', label: '/compact', hint: 'Summarize the older messages so the chat is faster and has room again', icon: 'layers', run: () => { clear(); void sendMessage('/compact'); } },
    { id: 'loop', label: '/loop', hint: 'Repeat a message every few minutes while this chat is open', icon: 'refresh', run: () => setDraft('/loop 10m ') },
    { id: 'website', label: '/website', hint: 'Open a website in the preview sidebar', icon: 'link', run: () => { clear(); window.dispatchEvent(new Event('strata:open-website')); } },
    { id: 'preview', label: '/preview', hint: 'Open a local file in the preview sidebar', icon: 'file', run: () => { clear(); window.dispatchEvent(new Event('strata:open-preview')); } },
    { id: 'pause-for-update', label: '/pause-for-update', hint: 'Save progress and pause all agents for an update', icon: 'stop', run: () => { clear(); void pauseForUpdate(); } },
    { id: 'resume-agents', label: '/resume-agents', hint: 'Let the paused agents work again', icon: 'refresh', run: () => { clear(); void resumeAfterUpdate(); } },
    ...(demo ? [{ id: 'subagents', label: '/subagents', hint: 'Preview subagent statistics', icon: 'experts' as const, run: () => { clear(); createSubagentExample(); } }] : []),
    ...getSlashCommands().map(command => ({ ...command, run: () => { clear(); command.run(); } })),
  ], [clear, setDraft, demo]);
}

function SlashMenu(props: { query: string; commands: SlashCommand[]; cursor: number; onPick: (c: SlashCommand) => void; onHover: (i: number) => void }) {
  return <SlashMenuView {...props} />;
}

function readerHasSelection(scroller: HTMLElement): boolean {
  const sel = window.getSelection();
  return !!sel && !sel.isCollapsed && !!sel.anchorNode && scroller.contains(sel.anchorNode) && sel.toString().trim().length > 0;
}

function quotedMessage(quotes: readonly Quote[], text: string, numbered = false): string {
  if (!quotes.length || text.startsWith('/')) return text;
  if (!numbered) return composeQuoted(quotes.map(q => q.text), text);
  const out = composeNumbered(quotes, text);
  rememberQuoteSources(out.text, out.sources);
  return out.text;
}

function Composer({ composerRef, loaded, streaming, onSubmit, onKey, session, onPreview, textareaRef }: ComposerProps) {
  const scheduleFocus = useFocusFrame();
  const { draft, draftRef, setDraft, setDraftState, attachedFiles, attachedRef, setAttachedFiles, persistDraft, scheduleResize, actionsRef, clearDraft, clearAttachments, foldable, folded, toggleFold } = useComposerDraft(session?.id, textareaRef, composerRef, () => composerCap(window.innerHeight));
  const handleSend = useCallback(() => onSubmit(draftRef.current, { ...actionsRef.current, clearAttachments }, attachedRef.current), [onSubmit, clearAttachments, draftRef, actionsRef, attachedRef]);

  const photos = useChatPhotos(session?.id);
  const nativeReady = useNative(n => !!n?.instances?.some(i => i.status === 'ready'));
  const defaultMode = useStore(s => s.chatDefaults.mode);
  const chatMode = session?.preferences?.mode ?? defaultMode;
  const remotePick = useStore(s => s.remoteModel);
  const remoteProviders = useStore(s => s.providers);
  const canChat = hasModelToChat({ remote: chosenRemote(remoteProviders, remotePick), localLoaded: loaded, nativeReady });
  const whileBusy = useStore(s => s.whileBusy);
  const parkedList = useStore(s => (session ? s.parked[session.id] : undefined)) ?? NO_PARKED;
  const quoteList = useStore(s => (session ? s.quotes[session.id] : undefined)) ?? NO_QUOTES;
  const awaitingQuestion = useStore(s => !!(session && s.agentAsks[session.id]?.length));
  const clearSlashDraft = useCallback(() => { if (SLASH_ONLY_RE.test(draftRef.current)) clearDraft(); }, [draftRef, clearDraft]);
  const commands = useSlashCommands(clearSlashDraft, setDraft);
  const [cursor, setCursor] = useState(0);
  const [fileError, setFileError] = useState('');
  const [slashOpen, setSlashOpen] = useState(false);
  const [slashDismissed, setSlashDismissed] = useState(false);
  const slashHostRef = useRef<HTMLDivElement>(null);
  const ime = useRef(createImeGuard());
  const slashQuery = slashDismissed ? null : slashOpen ? '' : draft.startsWith('/') && !ANY_WHITESPACE_RE.test(draft) ? draft.slice(1) : null;
  const matches = useMemo(
    () => (slashQuery === null ? NO_SLASH_MATCHES : commands.filter(c => c.label.slice(1).startsWith(slashQuery.toLowerCase()))),
    [slashQuery, commands],
  );

  useEffect(() => { setSlashDismissed(false); }, [draft, session?.id]);
  const dismissSlash = useCallback(() => { setSlashOpen(false); setSlashDismissed(true); }, []);
  useSlashOutsideClick(slashQuery, slashHostRef, textareaRef, dismissSlash);
  useEffect(() => { setCursor(0); }, [slashQuery]);

  const wrapRef = useRef<HTMLDivElement>(null);
  useComposerClearance(wrapRef);

  return (
    <div className="composerwrap" ref={wrapRef}>
      <div className="composer">
        <div className="composer__inner">
          <ApprovalDock sessionId={session?.id} />
          {tr(fileError ? <ErrorNotice message={fileError} action={tr("Dismiss")} onRetry={() => setFileError('')} /> : null)}
          {tr(chatMode !== 'chat' ? <FolderChip chatId={session?.id} disabled={streaming} hasMessages={(session?.messages?.length ?? 0) > 0} /> : null)}
          <GoalBar chatId={session?.id} />
          <QuoteChips quotes={quoteList} session={session} onRemove={removeQuote} />
          <ParkedList parked={parkedList} session={session} onTakeBack={(sid, i) => { const back = takeParked(sid, i); if (back !== undefined && !draftRef.current.trim()) setDraft(back); }} />
          <div className="st-composer" data-awaiting-answer={awaitingQuestion || undefined}>
            <AttachmentChips files={attachedFiles} onPreview={onPreview} onRemove={id => setAttachedFiles(prev => prev.filter(x => x.id !== id))} />
            {tr(photos.length ? <ChatPhotos photos={photos} onRemove={id => removeChatPhoto(id, session?.id)} /> : null)}
            <textarea
              ref={textareaRef}
              rows={1}
              value={draft}
              disabled={awaitingQuestion}
              aria-label={tr("Message Strata")}
              placeholder={tr(awaitingQuestion ? 'Answer the question above to continue…' : canChat ? 'Message Strata…' : 'Load a model to start chatting…')}
              onFocus={() => setSlashDismissed(false)}
              onBlur={() => { ime.current.reset(); if (draftRef.current && !draftRef.current.trim()) setDraft(''); }}
              onCompositionStart={() => ime.current.compositionStart()}
              onCompositionEnd={(e) => ime.current.compositionEnd(e.timeStamp)}
              onPaste={e => {
                let files: File[] = [];
                try { files = pastedFiles(e.clipboardData); } catch { return; }
                if (!files.length) return;
                e.preventDefault();
                window.dispatchEvent(new CustomEvent(DROP_EVENT, { detail: files }));
              }}
              onChange={e => {
                const value = e.target.value;
                setSlashOpen(false);
                setSlashDismissed(false);
                draftRef.current = value;
                setDraftState(value);
                persistDraft(value, value === '');
                scheduleResize();
              }}
              onKeyDown={e => {
                const composing = e.nativeEvent.isComposing || e.keyCode === 229 || e.key === 'Process';
                if (ime.current.keyDown({ key: e.key, isComposing: e.nativeEvent.isComposing, keyCode: e.nativeEvent.keyCode || e.keyCode }, e.timeStamp) || composing) {
                  if (e.key === 'Escape') e.stopPropagation();
                  return;
                }
                // The command menu owns the keyboard while it is open.
                if (slashQuery !== null && e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); setSlashOpen(false); setSlashDismissed(true); return; }
                if (slashQuery !== null && matches.length) {
                  if (e.key === 'ArrowDown') { e.preventDefault(); setCursor(c => (c + 1) % matches.length); return; }
                  if (e.key === 'ArrowUp') { e.preventDefault(); setCursor(c => (c - 1 + matches.length) % matches.length); return; }
                  if (e.key === 'Enter' || e.key === 'Tab') { e.preventDefault(); setSlashOpen(false); setSlashDismissed(true); (matches[cursor] ?? matches[0])?.run(); return; }
                }
                onKey(e);
                if (composerSends(e)) { e.preventDefault(); handleSend(); }
              }}
            />
            <div className="st-composer__bar">
              {tr(foldable ? <button type="button" className="st-btn composer__fold-toggle" aria-expanded={!folded} onClick={() => { toggleFold(); scheduleFocus(() => textareaRef.current?.focus()); }}>{tr(folded ? 'Show all' : 'Show less')}</button> : null)}
              <ComposerControls
                draft={draft} onDraft={setDraft} session={session} onPreview={onPreview} streaming={streaming}
                onSlash={() => { setSlashDismissed(false); setSlashOpen(true); scheduleFocus(() => textareaRef.current?.focus()); }}
                onError={setFileError}
                onAttach={(name, text) => { setAttachedFiles(prev => [...prev, { id: safeRandomId(), name, kind: 'text', content: text }]); scheduleFocus(() => textareaRef.current?.focus()); }}
                onAttachFile={file => { setAttachedFiles(prev => [...prev, { id: safeRandomId(), ...file }]); scheduleFocus(() => textareaRef.current?.focus()); }}
              />
              {streaming ? <>
                {whileBusy !== 'wait' && (!!draft.trim() || !!attachedFiles.length) && <button type="button" className="composer-send" aria-label={tr("Send")} title={tr("Send")} onClick={handleSend}><Icon name="arrow-up" size={17} /></button>}
                <button type="button" className="composer-stop" aria-label={tr("Stop")} title={tr("Stop")} onClick={stopStreaming}><Icon name="stop" size={14} /></button>
              </> : ((!!draft.trim() && draft.trim() !== '/') || photos.length > 0 || attachedFiles.length > 0) ? <button type="button" className="composer-send" aria-label={tr("Send")} title={tr("Send")} disabled={(!canChat && timeSkipPrompt(draft) === null)} onClick={handleSend}><Icon name="arrow-up" size={17} /></button> : null}
            </div>
          </div>
          {tr(streaming && draft.trim() && whileBusy !== 'wait' ? <p className="xs muted composer__busy-hint" role="status">{tr(whileBusy === 'queue' ? "Enter sends it when the answer is done." : "Enter sends it at the next step, or after the answer if needed.")}</p> : null)}
          {tr(showNoModelHint({ streaming, canChat, hasText: !!draft.trim(), hasPhotos: photos.length > 0, bareSlash: draft.trim() === '/', isTimeSkip: timeSkipPrompt(draft) !== null }) ? <p className="xs muted composer__busy-hint" role="status">{tr("No model is loaded. Load one in Models to send this message.")} <button type="button" className="composer__hint-action" onClick={() => go('models')}>{tr("Models")}</button></p> : null)}
        </div>
      </div>
      <div id="composer-dictation-slot" className="composer-dictation-slot" />
      {tr(slashQuery !== null ? (<div className="slashmenu-host" ref={slashHostRef}>
        <SlashMenu query={slashQuery} commands={commands} cursor={cursor} onHover={setCursor} onPick={c => { setSlashOpen(false); setSlashDismissed(true); c.run(); }} />
      </div>) : null)}
    </div>
  );
}

const Message = memo(MessageView);

function MessageView({ message: m, isLast, chatMode, onEditPrompt, onPreview, onClosePreview, onOpenLink, onOpenFile, onOpenFolder, onRequestBranch, onOpenTimeSkip, timeSkipDone, timeSkipReal, timeSkipRun }: MessageViewProps) {
  useStore(s => s.language);
  const streaming = useStore(s => s.streaming);
  const activeSession = useStore(s => s.activeSession);
  const hostLive = useStore(s => s.connection !== 'offline');
  const hideFailedTools = useStore(s => s.hideFailedTools);
  const liveStatus = useLiveStatus(m.role === 'assistant' && m.streaming ? activeSession : null);
  const storedPlan = usePlanQuiet(m.planId ? activeSession : null);
  const planCard = !!m.planId && storedPlan?.id === m.planId;
  const grouped = !!m.blocks?.some(b => b.kind === 'group');
  const workLog = useMemo(() => (m.role === 'assistant' && m.activity?.length ? summarizeWorkLog(m.activity, !!m.streaming) : null), [m.role, m.activity, m.streaming]);
  const stageSummary = useMemo(() => (m.role === 'assistant' ? deriveStages(m.tools, !!m.streaming) : null), [m.role, m.tools, m.streaming]);
  const [sentTime, setSentTime] = useState(() => relTime(m.at));
  const safeContent = typeof m.content === 'string' ? m.content : '';
  const sentQuote = m.role === 'user' ? parseQuoted(m.content) : null;
  const contentRef = useRef(safeContent);
  contentRef.current = safeContent;
  const handleOpenFile = useCallback((filePath: string, fileName: string) => onOpenFile(filePath, fileName, contentRef.current), [onOpenFile]);
  const quoteSourcesHere = useStore(s => {
    if (!m.quotes?.length) return '';
    const msgs = s.sessions.find(x => x.id === activeSession)?.messages;
    if (!msgs?.length) return '0'.repeat(m.quotes.length);
    return m.quotes.map(q => (msgs.some(y => y.id === q.messageId) ? '1' : '0')).join('');
  });

  if (m.role === 'user') {
    const followUp = isLiveFollowUp(m);
    const ts = formatMessageTimestamp(m.at, followUp, sentTime);
    return (
      <div className={cx('st-msg st-msg--user', followUp && 'st-msg--follow-up')} data-message-id={m.id} onMouseEnter={() => setSentTime(relTime(m.at))} onFocus={() => setSentTime(relTime(m.at))}>
        <div className="st-bubble">{tr(m.photos?.length ? <ChatPhotos photos={m.photos} /> : null)}{sentQuote ? <><SentQuotes quotes={sentQuote.quotes} numbered={sentQuote.numbered} sources={m.quotes} exists={id => { const i = m.quotes?.findIndex(q => q.messageId === id) ?? -1; return i >= 0 && quoteSourcesHere[i] === '1'; }} /><span className="st-bubble__text">{sentQuote.reply}</span></> : m.markdown ? <Markdown text={safeContent} onOpenLink={onOpenLink} imageSession={activeSession} onOpenFile={handleOpenFile} onOpenFolder={onOpenFolder} /> : <span className="st-bubble__text">{safeContent}</span>}</div>
        <div className="st-msg__meta">
          <time dateTime={m.at} title={ts.title}>{ts.label}</time>
          <span className="st-msg__actions">
            <CopyBtn text={safeContent} label="Message" title="Copy message" />
            <IconBtn name="refresh" title={tr("Rewind to here")} disabled={streaming} onClick={() => { const prompt = rewindTo(m.id); if (prompt !== null) onEditPrompt(prompt); }} />
            <IconBtn name="quote" title={tr("Quote")} onClick={() => activeSession && addQuote(activeSession, m.content, m.id, 'user')} />
            <IconBtn name="branch" title={tr("Branch from here")} onClick={() => onRequestBranch(m.id)} />
          </span>
        </div>
      </div>
    );
  }

  const parsedAt = Date.parse(m.at);
  const startedAt = Number.isFinite(parsedAt) ? parsedAt : Date.now();
  return (
    <div className="st-msg st-msg--assistant" data-message-id={m.id} data-last={isLast || undefined} data-streaming={m.streaming || undefined} data-error={m.error ? 'true' : undefined}>
      {tr(m.reasoning ? <ReasoningBlock message={m} workSteps={workLog?.steps} totalDurationMs={workLog?.totalDurationMs} /> : null)}
      {tr(stageSummary && !planCard && !m.timeSkipId ? <StageChecklist summary={stageSummary} streaming={!!m.streaming} startedAt={startedAt} finishedDurationMs={m.durationMs ?? workLog?.totalDurationMs} /> : null)}
      {tr((m.tools ?? []).filter(t => shownToolCard(t, grouped, hideFailedTools)).map(t => (<ToolCard key={t.id} tool={t} />)))}

      {tr(!(m.timeSkipId && timeSkipReal && !timeSkipDone) && (safeContent || m.error || (!stageSummary && !m.reasoning && hasMeaningfulWorkSteps(workLog?.steps)) || !m.streaming || !liveStatus || !!m.drafts?.length) ? <div className="st-bubble">
        {tr(planCard ? <PlanCard chatId={activeSession} planId={m.planId!} /> : null)}
        {tr(m.error ? (<ErrorNotice message={m.error} detail={m.errorDetail} {...contextRecovery(m.errorCode, chatMode)}/>) : null)}
        {tr(!stageSummary && !m.reasoning && workLog && hasMeaningfulWorkSteps(workLog.steps) ? <details className="activity-history"><WorkLogBody workLog={workLog} streaming={!!m.streaming} /></details> : null)}
        {tr(grouped && !planCard && !m.timeSkipId ? <AssistantGroupedBlocks message={m} activeSession={activeSession} onOpenLink={onOpenLink} onPreview={onPreview} onClosePreview={onClosePreview} onOpenFile={handleOpenFile} onOpenFolder={onOpenFolder} /> : null)}
        {tr(safeContent && !planCard && !grouped ? (<Markdown text={m.timeSkipId && !timeSkipReal ? hostLive ? tr('This was a sample run made while the app could not reach its host.') : timeSkipDone ? tr('The result is ready. Switch between Original and Updated, or compare them side by side. This example uses sample outputs and simulated checks.') : tr('Revising the saved draft. Follow the result in the sidebar. This example uses sample outputs and simulated checks.') : safeContent} onOpenLink={onOpenLink} imageSession={activeSession} previewId={m.id} onPreview={onPreview} onClosePreview={onClosePreview} onOpenFile={handleOpenFile} onOpenFolder={onOpenFolder} />) : !m.error && m.streaming && !liveStatus ? <TypingIndicator /> : null)}
        {tr(m.streaming && m.drafts?.length && !planCard ? <DraftLines drafts={m.drafts} sessionId={activeSession ?? ''} onPreview={onPreview} /> : null)}
        {tr(m.streaming && m.content && !m.drafts?.length && (!grouped || m.blocks!.at(-1)?.kind === 'text') ? <span className="caret" aria-hidden="true" /> : null)}
      </div> : null)}

      {tr(m.streaming && m.deliverables?.length && !m.timeSkipId ? <WorkingFiles files={m.deliverables} sessionId={activeSession ?? ''} onPreview={onPreview} /> : null)}
      {tr(m.skills?.length && !m.streaming ? <SkillsUsed skills={m.skills} /> : null)}
      {tr(m.deliverables?.length && !m.streaming ? <div className="deliverables">{m.deliverables.length >= COMPACT_FILES_FROM ? <FilesSummary files={m.deliverables} answer={safeContent} sessionId={activeSession ?? ''} onPreview={onPreview} /> : m.deliverables.map(f => <FileCard key={f.path} file={f} sessionId={activeSession ?? ''} onPreview={onPreview} />)}</div> : null)}
      {tr(m.streaming && isLast && !m.timeSkipId ? <StatusLine sessionId={activeSession} startedAt={startedAt} tokens={m.tokens} tps={m.tps} stageTitle={stageSummary?.activeTitle} completedStages={stageSummary?.doneCount ?? 0} hasContent={!!safeContent.trim()} hasReasoning={!!m.reasoning} /> : null)}

      <TimeSkipMessageCard timeSkipId={m.timeSkipId} timeSkipReal={timeSkipReal} timeSkipDone={timeSkipDone} timeSkipRun={timeSkipRun} activeSession={activeSession} onOpenTimeSkip={onOpenTimeSkip} />
      <MessageMediaAndArtifacts media={m.media} artifacts={m.artifacts} onPreview={onPreview} />

      {tr(!m.streaming && !m.timeSkipId && (safeContent || m.error) ? (<div className="st-msg__meta">
        <span className="st-msg__actions">
          <CopyBtn text={safeContent} label="Response" title="Copy response" size={16} />
          <IconBtn name="refresh" title={tr("Ask again")} size={16} onClick={() => void retryLast(m.id)} />
          <IconBtn name="quote" title={tr("Quote")} size={16} onClick={() => activeSession && addQuote(activeSession, m.content, m.id, 'assistant')} />
          <IconBtn name="branch" title={tr("Branch from here")} size={16} onClick={() => onRequestBranch(m.id)} />
        </span>
        <ResponseStats message={m} />
      </div>) : null)}
    </div>
  );
}

function SentQuotes({ quotes, numbered, sources, exists }: SentQuotesProps) {
  const [open, setOpen] = useState(false);
  if (numbered) return <div className="sent-quotes" data-open={open || undefined}>{quotes.map((q, i) => {
    const n = numbered[i]?.n ?? i + 1, role = numbered[i]?.role ?? 'user', source = sources?.find(s => s.n === n);
    const label = tr(role === 'user' ? "Quote {0} · you" : "Quote {0} · the assistant", [n]);
    const canJump = !!source && !!exists?.(source.messageId);
    return <div key={i} className="sent-quote sent-quote--numbered">{canJump ? <button type="button" className="sent-quote__label" title={tr("Go to the quoted message")} onClick={() => document.querySelector(`[data-message-id="${typeof CSS !== 'undefined' && typeof CSS.escape === 'function' ? CSS.escape(source!.messageId) : source!.messageId.replace(/"/g, '\\"')}"]`)?.scrollIntoView({ block: 'center', behavior: scrollBehavior() })}>{label}</button> : <span className="sent-quote__label xs muted">{label}</span>}<button type="button" className="sent-quote__text" aria-expanded={open} title={tr("Show or hide the rest of the quote")} onClick={() => setOpen(v => !v)}>{q}</button></div>;
  })}</div>;
  return <div className="sent-quotes" data-open={open || undefined}>{quotes.map((q, i) => <button type="button" key={i} className="sent-quote" aria-expanded={open} title={tr("Show or hide the rest of the quote")} onClick={() => setOpen(v => !v)}><span className="xs muted">{tr("Quoted")}</span><span className="sent-quote__text">{q}</span></button>)}</div>;
}

const ToolCard = memo(function ToolCard({ tool: t }: { tool: ToolCall }) {
  useStore(s => s.language);
  const pending = t.state === 'proposed';
  if (pending) return <p className="approval-wait small muted" role="status"><Icon name="clock" size={14} />{tr("Waiting for your answer below")}</p>;
  const running = t.state === 'running';
  return <details className="disclosure tool-summary" data-running={running || undefined}><summary><Icon name="chevron" size={14} />{tr(t.verb ?? t.name)}{t.target ? <><span>·</span><span className="tool-summary__target" title={t.target}>{t.target}</span></> : null}<span>·</span>{running ? <span className="tool-summary__run" role="status">{tr("Running\u2026")}</span> : <><Icon name={t.state === 'denied' || t.state === 'error' ? 'x' : 'check'} size={14} />{tr(t.state === 'denied' ? 'Denied' : t.state === 'error' ? 'Failed' : t.live && t.state === 'done' && t.approved ? 'Approved' : 'Done')}</>}</summary><div><code>{t.preview}</code><p className="small muted">{tr(t.result ?? t.effect)}</p></div></details>;
});

export { cx };
