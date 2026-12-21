import { memo, useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import { Btn, Panel, PanelHead, Pill } from '../ui';

export type ZeroCliJobType =
  | 'apply_patch_gz'
  | 'rebuild_app'
  | 'super_lora_build'
  | 'lora_merge'
  | 'quick_bench';

export type ZeroCliJobStatus = 'running' | 'completed' | 'failed' | 'cancelled';

export interface ZeroCliJob {
  id: string;
  type: ZeroCliJobType | string;
  label?: string;
  status: ZeroCliJobStatus;
  startedAt?: string | null;
  createdAt?: string | null;
  finishedAt?: string | null;
  exitCode?: number | null;
  error?: string | null;
  logText: string;
  params?: Record<string, unknown> | null;
}

export interface Rx7800XtZeroCliJobsPanelProps {
  className?: string;
  jobsEndpoint?: string;
  startJobEndpoint?: string;
  pickFileEndpoint?: string;
  inspectPatchEndpoint?: string;
  pollIntervalMs?: number;
}

interface RawJobRecord {
  id?: unknown;
  type?: unknown;
  label?: unknown;
  status?: unknown;
  startedAt?: unknown;
  createdAt?: unknown;
  finishedAt?: unknown;
  endedAt?: unknown;
  exitCode?: unknown;
  error?: unknown;
  log?: unknown;
  logs?: unknown;
  logTail?: unknown;
  output?: unknown;
  params?: unknown;
}

interface PickFileResponse {
  path?: string | null;
  filePath?: string | null;
  cancelled?: boolean;
  error?: string | null;
}

interface InspectPatchResponse {
  ok?: boolean;
  valid?: boolean;
  summary?: string | null;
  fileCount?: number | null;
  files?: readonly string[] | null;
  sizeBytes?: number | null;
  sha256?: string | null;
  warning?: string | null;
  error?: string | null;
  patchPath?: string | null;
}

interface StartJobResponse {
  id?: string;
  job?: RawJobRecord;
  error?: string | null;
  message?: string | null;
}

interface JobsListEnvelope {
  jobs?: readonly RawJobRecord[];
  items?: readonly RawJobRecord[];
}

type PillTone = 'plain' | 'accent' | 'info' | 'warn' | 'danger';

const DEFAULT_JOBS_ENDPOINT = '/api/rx7800xt/jobs';
const DEFAULT_START_ENDPOINT = '/api/rx7800xt/jobs/start';
const DEFAULT_PICK_FILE_ENDPOINT = '/api/rx7800xt/gui-actions/pick-file';
const DEFAULT_INSPECT_PATCH_ENDPOINT = '/api/rx7800xt/zero-cli/inspect-patch';
const DEFAULT_POLL_INTERVAL_MS = 1500;

const JOB_TYPE_LABELS: Readonly<Record<ZeroCliJobType, string>> = {
  apply_patch_gz: 'パッチ適用 (.patch.gz)',
  rebuild_app: 'アプリ再ビルド',
  super_lora_build: 'Super-LoRA ビルド',
  lora_merge: 'LoRA マージ',
  quick_bench: 'クイック動作確認',
};

const STATUS_META: Readonly<Record<ZeroCliJobStatus, { label: string; tone: PillTone; dot: boolean }>> = {
  running: { label: '実行中', tone: 'warn', dot: true },
  completed: { label: '完了', tone: 'accent', dot: false },
  failed: { label: '失敗', tone: 'danger', dot: false },
  cancelled: { label: '中止', tone: 'plain', dot: false },
};

const ACTION_GRID_STYLE: CSSProperties = {
  display: 'flex',
  flexWrap: 'wrap',
  gap: 8,
  marginTop: 10,
};

const STATUS_NOTE_STYLE: CSSProperties = {
  margin: '10px 0 0',
  padding: '6px 10px',
  borderRadius: 'var(--st-r-sm, 8px)',
  background: 'var(--st-surface-muted, rgba(15, 23, 42, 0.05))',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.25))',
};

const ERROR_NOTE_STYLE: CSSProperties = {
  margin: '10px 0 0',
  padding: '6px 10px',
  borderRadius: 'var(--st-r-sm, 8px)',
  background: 'rgba(239, 68, 68, 0.09)',
  border: '1px solid rgba(239, 68, 68, 0.3)',
  color: '#b91c1c',
};

const JOB_LIST_STYLE: CSSProperties = {
  display: 'flex',
  flexDirection: 'column',
  gap: 8,
  marginTop: 12,
};

const JOB_CARD_STYLE: CSSProperties = {
  padding: '10px 12px',
  borderRadius: 'var(--st-r-sm, 8px)',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.28))',
  background: 'var(--st-surface-muted, rgba(15, 23, 42, 0.03))',
  display: 'flex',
  flexDirection: 'column',
  gap: 6,
};

const JOB_HEADER_STYLE: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'space-between',
  gap: 8,
  flexWrap: 'wrap',
};

const JOB_TITLE_GROUP_STYLE: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  gap: 8,
  flexWrap: 'wrap',
  minWidth: 0,
};

const JOB_ACTIONS_STYLE: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  gap: 6,
  flexWrap: 'wrap',
};

const JOB_META_STYLE: CSSProperties = {
  fontSize: 11,
  color: 'var(--st-ink-muted, #64748b)',
  display: 'flex',
  flexWrap: 'wrap',
  gap: 10,
};

const LOG_PRE_STYLE: CSSProperties = {
  margin: '4px 0 0',
  padding: '8px 10px',
  maxHeight: 240,
  overflow: 'auto',
  borderRadius: 'var(--st-r-sm, 6px)',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.25))',
  background: 'rgba(15, 23, 42, 0.92)',
  color: '#e2e8f0',
  fontSize: 11,
  lineHeight: 1.45,
  fontFamily: 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace',
  whiteSpace: 'pre-wrap',
  wordBreak: 'break-word',
};

const M0_STYLE: CSSProperties = { margin: 0 };
const MT10_STYLE: CSSProperties = { marginTop: 10 };
const HEADER_RIGHT_STYLE: CSSProperties = { display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' };

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function getBaseUrl(): string {
  const host = (globalThis as { __STRATA_HOST__?: unknown }).__STRATA_HOST__;
  return typeof host === 'string' ? host : '';
}

function extractServerError(data: unknown, fallback: string): string {
  if (isRecord(data)) {
    const err = data.error;
    if (typeof err === 'string' && err.trim()) return err.trim();
    const msg = data.message;
    if (typeof msg === 'string' && msg.trim()) return msg.trim();
  }
  return fallback;
}

async function fetchJson<T>(
  path: string,
  options?: { method?: 'GET' | 'POST'; body?: unknown; signal?: AbortSignal },
): Promise<T> {
  const method = options?.method ?? 'GET';
  const hasBody = options?.body !== undefined;
  const response = await fetch(`${getBaseUrl()}${path}`, {
    method,
    signal: options?.signal,
    headers: hasBody ? { 'content-type': 'application/json' } : undefined,
    body: hasBody ? JSON.stringify(options.body) : undefined,
  });

  const text = await response.text();
  let parsed: unknown = undefined;
  let parseFailed = false;
  if (text.trim().length > 0) {
    try {
      parsed = JSON.parse(text) as unknown;
    } catch {
      parseFailed = true;
    }
  }

  if (!response.ok) {
    const fallback = `HTTP ${response.status} ${response.statusText}`.trim();
    const message = parseFailed ? (text.trim().slice(0, 200) || fallback) : extractServerError(parsed, fallback);
    throw new Error(message);
  }

  if (parseFailed) {
    throw new Error('サーバーから無効な JSON 応答を受信しました');
  }

  return parsed as T;
}

function normalizeStatus(raw: unknown): ZeroCliJobStatus {
  const s = typeof raw === 'string' ? raw.trim().toLowerCase() : '';
  if (s === 'running' || s === 'in_progress' || s === 'pending' || s === 'queued' || s === 'starting') {
    return 'running';
  }
  if (s === 'completed' || s === 'done' || s === 'succeeded' || s === 'success' || s === 'ok') {
    return 'completed';
  }
  if (s === 'cancelled' || s === 'canceled' || s === 'aborted' || s === 'stopped') {
    return 'cancelled';
  }
  return 'failed';
}

function extractLogText(raw: RawJobRecord): string {
  const candidate = raw.log ?? raw.logTail ?? raw.output ?? raw.logs;
  if (typeof candidate === 'string') return candidate;
  if (Array.isArray(candidate)) {
    return candidate
      .map((entry) => {
        if (typeof entry === 'string') return entry;
        if (isRecord(entry) && typeof entry.message === 'string') return entry.message;
        if (isRecord(entry) && typeof entry.line === 'string') return entry.line;
        return '';
      })
      .filter((line) => line.length > 0)
      .join('\n');
  }
  return '';
}

function normalizeJob(raw: RawJobRecord, fallbackIndex: number): ZeroCliJob {
  const id =
    typeof raw.id === 'string' && raw.id.trim().length > 0
      ? raw.id.trim()
      : `job-${fallbackIndex + 1}`;
  const type = typeof raw.type === 'string' && raw.type.trim().length > 0 ? raw.type.trim() : 'unknown';
  const label = typeof raw.label === 'string' && raw.label.trim().length > 0 ? raw.label.trim() : undefined;
  const startedAt = typeof raw.startedAt === 'string' ? raw.startedAt : null;
  const createdAt = typeof raw.createdAt === 'string' ? raw.createdAt : null;
  const finishedAt =
    typeof raw.finishedAt === 'string'
      ? raw.finishedAt
      : typeof raw.endedAt === 'string'
        ? raw.endedAt
        : null;
  const exitCode = typeof raw.exitCode === 'number' && Number.isFinite(raw.exitCode) ? raw.exitCode : null;
  const error = typeof raw.error === 'string' && raw.error.trim().length > 0 ? raw.error.trim() : null;
  const params = isRecord(raw.params) ? raw.params : null;

  return {
    id,
    type,
    label,
    status: normalizeStatus(raw.status),
    startedAt,
    createdAt,
    finishedAt,
    exitCode,
    error,
    logText: extractLogText(raw),
    params,
  };
}

function extractJobsArray(payload: unknown): ZeroCliJob[] {
  if (Array.isArray(payload)) {
    return payload
      .filter((item): item is RawJobRecord => isRecord(item))
      .map((item, idx) => normalizeJob(item, idx));
  }
  if (isRecord(payload)) {
    const envelope = payload as JobsListEnvelope;
    const list = Array.isArray(envelope.jobs)
      ? envelope.jobs
      : Array.isArray(envelope.items)
        ? envelope.items
        : [];
    return list
      .filter((item): item is RawJobRecord => isRecord(item))
      .map((item, idx) => normalizeJob(item, idx));
  }
  return [];
}

function getJobDisplayName(job: ZeroCliJob): string {
  if (job.label) return job.label;
  if (Object.prototype.hasOwnProperty.call(JOB_TYPE_LABELS, job.type)) {
    return JOB_TYPE_LABELS[job.type as ZeroCliJobType];
  }
  return job.type;
}

function formatTimestamp(iso?: string | null): string | null {
  if (!iso) return null;
  const ms = Date.parse(iso);
  if (!Number.isFinite(ms)) return iso;
  try {
    return new Date(ms).toLocaleTimeString('ja-JP', {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  } catch {
    return iso;
  }
}

function formatPatchSummary(info: InspectPatchResponse, patchPath: string): string {
  if (typeof info.summary === 'string' && info.summary.trim().length > 0) {
    return info.summary.trim();
  }
  const count =
    typeof info.fileCount === 'number' && Number.isFinite(info.fileCount)
      ? info.fileCount
      : Array.isArray(info.files)
        ? info.files.length
        : null;
  const parts: string[] = [`検証OK: ${patchPath}`];
  if (count !== null) parts.push(`対象 ${count} ファイル`);
  if (typeof info.sizeBytes === 'number' && Number.isFinite(info.sizeBytes) && info.sizeBytes > 0) {
    parts.push(`${(info.sizeBytes / 1024).toFixed(1)} KiB`);
  }
  return parts.join(' / ');
}

export const Rx7800XtZeroCliJobsPanel = memo(function Rx7800XtZeroCliJobsPanel({
  className,
  jobsEndpoint = DEFAULT_JOBS_ENDPOINT,
  startJobEndpoint = DEFAULT_START_ENDPOINT,
  pickFileEndpoint = DEFAULT_PICK_FILE_ENDPOINT,
  inspectPatchEndpoint = DEFAULT_INSPECT_PATCH_ENDPOINT,
  pollIntervalMs = DEFAULT_POLL_INTERVAL_MS,
}: Rx7800XtZeroCliJobsPanelProps) {
  const mountedRef = useRef(true);
  const busyRef = useRef(false);
  const fetchTicketRef = useRef(0);

  const [jobs, setJobs] = useState<ZeroCliJob[]>([]);
  const [loading, setLoading] = useState(true);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [cancellingId, setCancellingId] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [expandedLogs, setExpandedLogs] = useState<Record<string, boolean>>({});

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const fetchJobs = useCallback(
    async (signal?: AbortSignal): Promise<ZeroCliJob[] | null> => {
      const ticket = ++fetchTicketRef.current;
      try {
        const data = await fetchJson<unknown>(jobsEndpoint, { method: 'GET', signal });
        if (!mountedRef.current || signal?.aborted || ticket !== fetchTicketRef.current) return null;
        const nextJobs = extractJobsArray(data);
        setJobs(nextJobs);
        return nextJobs;
      } catch (err) {
        if (!mountedRef.current || signal?.aborted || ticket !== fetchTicketRef.current) return null;
        const msg = err instanceof Error ? err.message : String(err);
        setError((prev) => prev ?? `ジョブ一覧の取得に失敗しました: ${msg}`);
        return null;
      } finally {
        if (mountedRef.current && !signal?.aborted && ticket === fetchTicketRef.current) {
          setLoading(false);
        }
      }
    },
    [jobsEndpoint],
  );

  // Initial load
  useEffect(() => {
    const ac = new AbortController();
    void fetchJobs(ac.signal);
    return () => ac.abort();
  }, [fetchJobs]);

  const hasRunningJob = useMemo(() => jobs.some((job) => job.status === 'running'), [jobs]);

  // Poll every 1500ms only while at least one job is running
  useEffect(() => {
    if (!hasRunningJob) return;
    let active = true;
    let timerId: ReturnType<typeof setTimeout> | null = null;
    let controller: AbortController | null = null;

    const scheduleNext = () => {
      if (!active) return;
      timerId = setTimeout(async () => {
        if (!active) return;
        controller?.abort();
        const nextController = new AbortController();
        controller = nextController;
        await fetchJobs(nextController.signal);
        if (active && controller === nextController && !nextController.signal.aborted) {
          scheduleNext();
        }
      }, pollIntervalMs);
    };

    scheduleNext();

    return () => {
      active = false;
      if (timerId !== null) clearTimeout(timerId);
      controller?.abort();
    };
  }, [hasRunningJob, pollIntervalMs, fetchJobs]);

  const startJob = useCallback(
    async (type: ZeroCliJobType, label: string, params?: Record<string, unknown>) => {
      if (busyRef.current) return;
      busyRef.current = true;
      setBusyAction(type);
      setError(null);
      setNotice(null);
      try {
        const body = params ? { type, params } : { type };
        const resp = await fetchJson<StartJobResponse>(startJobEndpoint, {
          method: 'POST',
          body,
        });
        if (!mountedRef.current) return;
        const startedId =
          typeof resp?.job?.id === 'string' && resp.job.id.trim()
            ? resp.job.id.trim()
            : typeof resp?.id === 'string' && resp.id.trim()
              ? resp.id.trim()
              : null;
        if (startedId) {
          setExpandedLogs((prev) => ({ ...prev, [startedId]: true }));
        }
        setNotice(`${label} を開始しました${startedId ? ` (ID: ${startedId})` : ''}。`);
        await fetchJobs();
      } catch (err) {
        if (!mountedRef.current) return;
        const msg = err instanceof Error ? err.message : String(err);
        setError(`${label} の開始に失敗しました: ${msg}`);
      } finally {
        busyRef.current = false;
        if (mountedRef.current) setBusyAction(null);
      }
    },
    [startJobEndpoint, fetchJobs],
  );

  const handlePickAndApplyPatch = useCallback(async () => {
    if (busyRef.current) return;
    busyRef.current = true;
    setBusyAction('apply_patch_gz');
    setError(null);
    setNotice('パッチファイルを選択しています…');
    try {
      const picked = await fetchJson<PickFileResponse>(pickFileEndpoint, {
        method: 'POST',
        body: {
          filter: '.patch.gz, .patch',
          extensions: ['.patch.gz', '.patch'],
          title: 'パッチ (.patch.gz / .patch) を選択',
        },
      });
      if (!mountedRef.current) return;
      if (picked?.cancelled) {
        setNotice('パッチの選択をキャンセルしました。');
        return;
      }
      const patchPath =
        typeof picked?.path === 'string' && picked.path.trim().length > 0
          ? picked.path.trim()
          : typeof picked?.filePath === 'string' && picked.filePath.trim().length > 0
            ? picked.filePath.trim()
            : '';
      if (!patchPath) {
        setNotice('パッチファイルが選択されませんでした。');
        return;
      }

      setNotice(`パッチを検証しています: ${patchPath}`);
      const inspected = await fetchJson<InspectPatchResponse>(inspectPatchEndpoint, {
        method: 'POST',
        body: { patchPath },
      });
      if (!mountedRef.current) return;
      if (inspected?.ok === false || inspected?.valid === false) {
        const reason =
          typeof inspected.error === 'string' && inspected.error.trim().length > 0
            ? inspected.error.trim()
            : 'パッチ形式または整合性チェックに失敗しました';
        setError(`パッチ検証に失敗しました: ${reason}`);
        setNotice(null);
        return;
      }

      const verifySummary = formatPatchSummary(inspected ?? {}, patchPath);
      const warningSuffix =
        typeof inspected?.warning === 'string' && inspected.warning.trim().length > 0
          ? `（注意: ${inspected.warning.trim()}）`
          : '';
      setNotice(`${verifySummary}${warningSuffix} — 適用ジョブを開始しています…`);

      const started = await fetchJson<StartJobResponse>(startJobEndpoint, {
        method: 'POST',
        body: {
          type: 'apply_patch_gz',
          params: { patchPath },
        },
      });
      if (!mountedRef.current) return;
      const startedId =
        typeof started?.job?.id === 'string' && started.job.id.trim()
          ? started.job.id.trim()
          : typeof started?.id === 'string' && started.id.trim()
            ? started.id.trim()
            : null;
      if (startedId) {
        setExpandedLogs((prev) => ({ ...prev, [startedId]: true }));
      }
      setNotice(`パッチ適用を開始しました: ${verifySummary}${warningSuffix}`);
      await fetchJobs();
    } catch (err) {
      if (!mountedRef.current) return;
      const msg = err instanceof Error ? err.message : String(err);
      setError(`パッチ適用処理に失敗しました: ${msg}`);
      setNotice(null);
    } finally {
      busyRef.current = false;
      if (mountedRef.current) setBusyAction(null);
    }
  }, [pickFileEndpoint, inspectPatchEndpoint, startJobEndpoint, fetchJobs]);

  const handleCancelJob = useCallback(
    async (jobId: string) => {
      if (cancellingId === jobId) return;
      setCancellingId(jobId);
      setError(null);
      try {
        await fetchJson<unknown>(`${jobsEndpoint}/${encodeURIComponent(jobId)}/cancel`, {
          method: 'POST',
          body: {},
        });
        if (!mountedRef.current) return;
        setNotice(`ジョブ (ID: ${jobId}) の中止をリクエストしました。`);
        await fetchJobs();
      } catch (err) {
        if (!mountedRef.current) return;
        const msg = err instanceof Error ? err.message : String(err);
        setError(`ジョブの中止に失敗しました (ID: ${jobId}): ${msg}`);
      } finally {
        if (mountedRef.current) setCancellingId(null);
      }
    },
    [cancellingId, jobsEndpoint, fetchJobs],
  );

  const handleManualRefresh = useCallback(() => {
    setError(null);
    setLoading(true);
    void fetchJobs();
  }, [fetchJobs]);

  const toggleLog = useCallback((jobId: string, currentlyOpen: boolean) => {
    setExpandedLogs((prev) => ({ ...prev, [jobId]: !currentlyOpen }));
  }, []);

  const isBusy = busyAction !== null;

  return (
    <section
      className={className}
      aria-label="ワンクリック操作（CLI不要）"
      data-testid="rx7800xt-zero-cli-jobs-panel"
    >
      <Panel pad>
        <PanelHead
          title="ワンクリック操作（CLI不要）"
          sub="パッチ適用・アプリ再ビルド・Super-LoRA ビルド・LoRA マージ・動作確認を GUI から直接実行できます。"
          icon="bolt"
          right={
            <div style={HEADER_RIGHT_STYLE}>
              {hasRunningJob ? (
                <Pill badge tone="warn" dot>
                  実行中あり
                </Pill>
              ) : null}
              <Btn
                size="sm"
                icon="refresh"
                disabled={loading}
                aria-busy={loading}
                onClick={handleManualRefresh}
              >
                {loading ? '更新中…' : '再読込'}
              </Btn>
            </div>
          }
        />

        <div style={ACTION_GRID_STYLE} role="group" aria-label="ワンクリック操作ボタン">
          <Btn
            variant="primary"
            size="sm"
            icon="file"
            disabled={isBusy}
            aria-busy={busyAction === 'apply_patch_gz'}
            onClick={() => void handlePickAndApplyPatch()}
          >
            パッチ (.patch.gz) を選んで適用
          </Btn>
          <Btn
            size="sm"
            icon="refresh"
            disabled={isBusy}
            aria-busy={busyAction === 'rebuild_app'}
            onClick={() => void startJob('rebuild_app', 'アプリを再ビルド')}
          >
            アプリを再ビルド
          </Btn>
          <Btn
            size="sm"
            icon="layers"
            disabled={isBusy}
            aria-busy={busyAction === 'super_lora_build'}
            onClick={() => void startJob('super_lora_build', 'Super-LoRA をビルド')}
          >
            Super-LoRA をビルド
          </Btn>
          <Btn
            size="sm"
            icon="bolt"
            disabled={isBusy}
            aria-busy={busyAction === 'lora_merge'}
            onClick={() => void startJob('lora_merge', 'LoRA マージを実行')}
          >
            LoRA マージを実行
          </Btn>
          <Btn
            size="sm"
            icon="gauge"
            disabled={isBusy}
            aria-busy={busyAction === 'quick_bench'}
            onClick={() => void startJob('quick_bench', 'クイック動作確認')}
          >
            クイック動作確認
          </Btn>
        </div>

        {notice ? (
          <p className="small" role="status" aria-live="polite" style={STATUS_NOTE_STYLE}>
            {notice}
          </p>
        ) : null}
        {error ? (
          <p className="small" role="alert" aria-live="assertive" style={ERROR_NOTE_STYLE}>
            {error}
          </p>
        ) : null}

        {jobs.length > 0 ? (
          <div style={JOB_LIST_STYLE} role="list" aria-label="実行中および最近のジョブ">
            {jobs.map((job) => {
              const statusMeta = STATUS_META[job.status];
              const isOpen = expandedLogs[job.id] ?? job.status === 'running';
              const startedLabel = formatTimestamp(job.startedAt ?? job.createdAt);
              const finishedLabel = formatTimestamp(job.finishedAt);
              const logId = `rx7800xt-job-log-${job.id}`;
              const displayLog =
                job.logText.trim().length > 0
                  ? job.logText
                  : job.status === 'running'
                    ? 'ログ出力を待機中…'
                    : '（ログ出力なし）';

              return (
                <div key={job.id} style={JOB_CARD_STYLE} role="listitem" data-testid={`zero-cli-job-${job.id}`}>
                  <div style={JOB_HEADER_STYLE}>
                    <div style={JOB_TITLE_GROUP_STYLE}>
                      <Pill badge tone={statusMeta.tone} dot={statusMeta.dot}>
                        {statusMeta.label}
                      </Pill>
                      <span className="small strong">{getJobDisplayName(job)}</span>
                      <code className="small muted">{job.id}</code>
                    </div>
                    <div style={JOB_ACTIONS_STYLE}>
                      <Btn
                        size="sm"
                        variant="ghost"
                        iconRight="chevron"
                        aria-expanded={isOpen}
                        aria-controls={logId}
                        onClick={() => toggleLog(job.id, isOpen)}
                      >
                        {isOpen ? 'ログを閉じる' : 'ログを表示'}
                      </Btn>
                      {job.status === 'running' ? (
                        <Btn
                          size="sm"
                          variant="danger"
                          icon="stop"
                          disabled={cancellingId === job.id}
                          aria-busy={cancellingId === job.id}
                          onClick={() => void handleCancelJob(job.id)}
                        >
                          {cancellingId === job.id ? '中止中…' : '中止'}
                        </Btn>
                      ) : null}
                    </div>
                  </div>

                  <div style={JOB_META_STYLE}>
                    {startedLabel ? <span>開始: {startedLabel}</span> : null}
                    {finishedLabel ? <span>終了: {finishedLabel}</span> : null}
                    {job.exitCode !== null ? <span>終了コード: {job.exitCode}</span> : null}
                  </div>

                  {job.error ? (
                    <p className="small inline-error" style={M0_STYLE}>
                      エラー: {job.error}
                    </p>
                  ) : null}

                  {isOpen ? (
                    <pre id={logId} style={LOG_PRE_STYLE} aria-label={`${getJobDisplayName(job)} のログ`}>
                      {displayLog}
                    </pre>
                  ) : null}
                </div>
              );
            })}
          </div>
        ) : (
          <p className="small muted" style={MT10_STYLE}>
            {loading ? 'ジョブ履歴を読み込み中…' : 'まだ実行されたジョブはありません。上のボタンから操作を開始できます。'}
          </p>
        )}
      </Panel>
    </section>
  );
});

export default Rx7800XtZeroCliJobsPanel;
