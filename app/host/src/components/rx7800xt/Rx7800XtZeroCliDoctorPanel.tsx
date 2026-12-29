import { memo, useCallback, useEffect, useRef, useState, type CSSProperties } from 'react';
import { Btn, Panel, Pill } from '../ui';
import { guiFailureText } from '../../lib/plain-errors';

export type DoctorOverallStatus = 'READY' | 'WARN' | 'ERROR';
export type DoctorItemStatus = 'OK' | 'READY' | 'PASS' | 'WARN' | 'WARNING' | 'ERROR' | 'FAIL' | 'UNKNOWN';
export type DoctorFixAction = 'fix_ttm' | 'auto_repair_preset' | 'add_model_dir' | string;
type PillTone = 'plain' | 'accent' | 'info' | 'warn' | 'danger';

export interface DoctorCheckItem {
  id: string;
  label?: string | null;
  title?: string | null;
  labelJa?: string | null;
  status?: DoctorItemStatus | string | null;
  ok?: boolean | null;
  severity?: string | null;
  message?: string | null;
  detail?: string | null;
  messageJa?: string | null;
  fixAction?: DoctorFixAction | null;
  fix_action?: DoctorFixAction | null;
  fixLabel?: string | null;
  fixable?: boolean | null;
}

export interface DoctorReportResponse {
  ok?: boolean | null;
  status?: DoctorOverallStatus | string | null;
  overallStatus?: DoctorOverallStatus | string | null;
  summary?: string | null;
  summaryJa?: string | null;
  checks?: readonly DoctorCheckItem[] | null;
  items?: readonly DoctorCheckItem[] | null;
  checkedAt?: string | null;
  checked_at?: string | null;
  modelDir?: string | null;
  model_dir?: string | null;
}

export interface AutostartStatusResponse {
  ok?: boolean | null;
  enabled?: boolean | null;
  autostart?: boolean | null;
  desktopFile?: string | null;
  message?: string | null;
}

export interface ActionResultResponse {
  ok?: boolean | null;
  message?: string | null;
  messageJa?: string | null;
  repaired?: number | null;
  applied?: readonly string[] | null;
  path?: string | null;
  folder?: string | null;
  dir?: string | null;
  selectedPath?: string | null;
  cancelled?: boolean | null;
  canceled?: boolean | null;
  error?: string | null;
}

export interface Rx7800XtZeroCliDoctorPanelProps {
  className?: string;
  onRepaired?: () => void;
  onReset?: () => void;
}

const API_DOCTOR_REPORT = '/api/rx7800xt/doctor/report';
const API_DOCTOR_AUTO_REPAIR = '/api/rx7800xt/doctor/auto-repair';
const API_DOCTOR_EXPORT = '/api/rx7800xt/doctor/export';
const API_GUI_FIX_TTM = '/api/rx7800xt/gui-actions/fix-ttm';
const API_GUI_PICK_FOLDER = '/api/rx7800xt/gui-actions/pick-folder';
const API_GUI_OPEN_FOLDER = '/api/rx7800xt/gui-actions/open-folder';
const API_GUI_AUTOSTART = '/api/rx7800xt/gui-actions/autostart';
const API_ZERO_CLI_MODEL_DIRS = '/api/rx7800xt/zero-cli/model-dirs';
const API_ZERO_CLI_RESET = '/api/rx7800xt/zero-cli/reset';

const DIAGNOSTICS_FILENAME = 'strata-rx7800xt-diagnostics.json';

const STACK_12: CSSProperties = { gap: 12 };
const STACK_8: CSSProperties = { gap: 8 };
const STACK_2: CSSProperties = { gap: 2, minWidth: 0, flex: 1 };
const ROW_BETWEEN_WRAP: CSSProperties = { gap: 8, flexWrap: 'wrap', alignItems: 'center' };
const ROW_WRAP_6: CSSProperties = { gap: 6, flexWrap: 'wrap', alignItems: 'center' };
const ROW_WRAP_8: CSSProperties = { gap: 8, flexWrap: 'wrap', alignItems: 'center' };
const M0: CSSProperties = { margin: 0 };

const CHECK_ROW_STYLE: CSSProperties = {
  display: 'flex',
  alignItems: 'flex-start',
  justifyContent: 'space-between',
  gap: 10,
  padding: '8px 10px',
  borderRadius: 'var(--st-r-sm, 8px)',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.24))',
  background: 'var(--st-surface-muted, rgba(15, 23, 42, 0.03))',
  flexWrap: 'wrap',
};

const AUTOSTART_BOX_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  gap: 8,
  padding: '4px 10px',
  borderRadius: 'var(--st-r-sm, 8px)',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.28))',
  fontSize: 12,
};

const CONFIRM_BOX_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  gap: 6,
  padding: '4px 8px',
  borderRadius: 'var(--st-r-sm, 8px)',
  border: '1px solid rgba(239, 68, 68, 0.45)',
  background: 'rgba(239, 68, 68, 0.08)',
  flexWrap: 'wrap',
};

const STATUS_BANNER_OK_STYLE: CSSProperties = {
  margin: 0,
  padding: '6px 10px',
  borderRadius: 'var(--st-r-sm, 8px)',
  background: 'var(--st-accent-soft, rgba(16, 185, 129, 0.12))',
  fontSize: 12,
};

const STATUS_BANNER_ERR_STYLE: CSSProperties = {
  margin: 0,
  padding: '6px 10px',
  borderRadius: 'var(--st-r-sm, 8px)',
  background: 'rgba(239, 68, 68, 0.12)',
  fontSize: 12,
};

const EMPTY_NOTE_STYLE: CSSProperties = {
  margin: 0,
  fontSize: 12,
};

const FIX_LABELS: Readonly<Record<string, string>> = {
  fix_ttm: 'メモリ上限を自動調整',
  auto_repair_preset: '設定を自動修復',
  add_model_dir: 'モデルフォルダを追加',
};

function getHostBase(): string {
  return (globalThis as { __STRATA_HOST__?: string }).__STRATA_HOST__ ?? '';
}

function extractErrorMessage(err: unknown): string {
  if (err instanceof Error && err.message.trim()) {
    return err.message.trim();
  }
  return String(err);
}

async function fetchJson<T>(
  method: 'GET' | 'POST',
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const res = await fetch(`${getHostBase()}${path}`, {
    method,
    signal,
    headers: body === undefined ? undefined : { 'content-type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await res.text();
  let parsed: unknown = undefined;
  let parseFailed = false;
  if (text) {
    try {
      parsed = JSON.parse(text) as unknown;
    } catch {
      parseFailed = true;
    }
  }
  if (!res.ok) {
    const serverMsg =
      !parseFailed && parsed && typeof parsed === 'object'
        ? (parsed as { error?: unknown; message?: unknown }).error ??
          (parsed as { message?: unknown }).message
        : undefined;
    const msg =
      typeof serverMsg === 'string' && serverMsg.trim()
        ? serverMsg.trim()
        : `HTTP ${res.status} ${res.statusText}`;
    throw new Error(msg);
  }
  if (parseFailed) {
    throw new Error(`応答データの形式が正しくありません (${res.status})`);
  }
  return parsed as T;
}

function normalizeItemStatus(item: DoctorCheckItem): 'READY' | 'WARN' | 'ERROR' {
  const raw = (item.status ?? item.severity ?? '').trim().toUpperCase();
  if (raw === 'ERROR' || raw === 'FAIL' || raw === 'FAILED' || raw === 'CRITICAL' || raw === 'RED') {
    return 'ERROR';
  }
  if (raw === 'WARN' || raw === 'WARNING' || raw === 'YELLOW' || raw === 'ORANGE') {
    return 'WARN';
  }
  if (raw === 'OK' || raw === 'READY' || raw === 'PASS' || raw === 'PASSED' || raw === 'GREEN') {
    return 'READY';
  }
  if (item.ok === false) return 'ERROR';
  if (item.ok === true) return 'READY';
  return 'WARN';
}

function normalizeOverallStatus(
  report: DoctorReportResponse | null,
  items: readonly DoctorCheckItem[],
): DoctorOverallStatus {
  const raw = (report?.status ?? report?.overallStatus ?? '').trim().toUpperCase();
  if (raw === 'ERROR' || raw === 'FAIL' || raw === 'RED') return 'ERROR';
  if (raw === 'WARN' || raw === 'WARNING' || raw === 'YELLOW') return 'WARN';
  if (raw === 'READY' || raw === 'OK' || raw === 'PASS' || raw === 'GREEN') return 'READY';
  if (report?.ok === false) return 'ERROR';
  if (items.some((item) => normalizeItemStatus(item) === 'ERROR')) return 'ERROR';
  if (items.some((item) => normalizeItemStatus(item) === 'WARN')) return 'WARN';
  return 'READY';
}

function overallTone(status: DoctorOverallStatus): PillTone {
  if (status === 'READY') return 'accent';
  if (status === 'WARN') return 'warn';
  return 'danger';
}

function overallLabelJa(status: DoctorOverallStatus): string {
  if (status === 'READY') return '正常 (READY)';
  if (status === 'WARN') return '要確認 (WARN)';
  return '要修復 (ERROR)';
}

function itemLabelJa(status: 'READY' | 'WARN' | 'ERROR'): string {
  if (status === 'READY') return '正常';
  if (status === 'WARN') return '注意';
  return '異常';
}

function resolveFixAction(item: DoctorCheckItem): string | null {
  const candidate = (item.fixAction ?? item.fix_action ?? '').trim();
  return candidate.length > 0 ? candidate : null;
}

function resolveFixLabel(item: DoctorCheckItem, action: string): string {
  if (typeof item.fixLabel === 'string' && item.fixLabel.trim()) {
    return item.fixLabel.trim();
  }
  return FIX_LABELS[action] ?? '修復する';
}

function extractPickedPath(resp: ActionResultResponse | null): string | null {
  if (!resp || resp.cancelled === true || resp.canceled === true) return null;
  const candidate = resp.path ?? resp.folder ?? resp.dir ?? resp.selectedPath;
  if (typeof candidate === 'string' && candidate.trim().length > 0) {
    return candidate.trim();
  }
  return null;
}

function extractActionMessage(resp: ActionResultResponse | null, fallback: string): string {
  if (!resp) return fallback;
  const candidate = resp.messageJa ?? resp.message;
  if (typeof candidate === 'string' && candidate.trim().length > 0) {
    return candidate.trim();
  }
  return fallback;
}

function triggerJsonDownload(content: string, filename: string): void {
  const blob = new Blob([content], { type: 'application/json;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => {
    URL.revokeObjectURL(url);
  }, 1000);
}

export const Rx7800XtZeroCliDoctorPanel = memo(function Rx7800XtZeroCliDoctorPanel({
  className,
  onRepaired,
  onReset,
}: Rx7800XtZeroCliDoctorPanelProps) {
  const mountedRef = useRef(true);
  const busyRef = useRef(false);
  const abortRef = useRef<AbortController | null>(null);

  const [report, setReport] = useState<DoctorReportResponse | null>(null);
  const [autostartEnabled, setAutostartEnabled] = useState(false);
  const [loading, setLoading] = useState(true);
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [resetConfirming, setResetConfirming] = useState(false);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [errorDetail, setErrorDetail] = useState('');

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      abortRef.current?.abort();
      abortRef.current = null;
    };
  }, []);

  const loadAll = useCallback(async (showSpinner: boolean) => {
    abortRef.current?.abort();
    const ac = new AbortController();
    abortRef.current = ac;
    if (showSpinner && mountedRef.current) setLoading(true);

    const fetchReport = fetchJson<DoctorReportResponse>('GET', API_DOCTOR_REPORT, undefined, ac.signal)
      .then((data) => (data && typeof data === 'object' ? data : null))
      .catch((err: unknown) => {
        if (!ac.signal.aborted && mountedRef.current) {
          const raw = extractErrorMessage(err);
          const plain = guiFailureText(raw, '接続を確認して再試行してください。');
          setError(`診断情報の取得に失敗しました。${plain}`);
          setErrorDetail(plain !== raw ? raw : '');
        }
        return null;
      });

    const fetchAutostart = fetchJson<AutostartStatusResponse>('GET', API_GUI_AUTOSTART, undefined, ac.signal)
      .then((data) => (data && typeof data === 'object' ? data : null))
      .catch(() => null);

    try {
      const [nextReport, nextAutostart] = await Promise.all([fetchReport, fetchAutostart]);
      if (!mountedRef.current || ac.signal.aborted) return;
      if (nextReport !== null) setReport(nextReport);
      if (nextAutostart !== null) {
        const enabled = nextAutostart.enabled ?? nextAutostart.autostart ?? false;
        setAutostartEnabled(Boolean(enabled));
      }
    } finally {
      if (mountedRef.current && !ac.signal.aborted) {
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadAll(true);
  }, [loadAll]);

  const runAction = useCallback(async (key: string, task: () => Promise<string | void>) => {
    if (busyRef.current) return;
    busyRef.current = true;
    setBusyKey(key);
    setNotice('');
    setError('');
    setErrorDetail('');
    try {
      const msg = await task();
      if (mountedRef.current && typeof msg === 'string' && msg.trim()) {
        setNotice(msg.trim());
      }
    } catch (err: unknown) {
      if (mountedRef.current) {
        const raw = extractErrorMessage(err);
        const plain = guiFailureText(raw, '接続を確認して再試行してください。');
        setError(plain);
        setErrorDetail(plain !== raw ? raw : '');
      }
    } finally {
      busyRef.current = false;
      if (mountedRef.current) setBusyKey(null);
    }
  }, []);

  const handleRefresh = useCallback(() => {
    if (busyRef.current) return;
    setNotice('');
    setError('');
    setErrorDetail('');
    setResetConfirming(false);
    void loadAll(true);
  }, [loadAll]);

  const handleAutoRepair = useCallback(() => {
    void runAction('auto-repair', async () => {
      const resp = await fetchJson<ActionResultResponse>('POST', API_DOCTOR_AUTO_REPAIR, {});
      await loadAll(false);
      onRepaired?.();
      return extractActionMessage(resp, 'おまかせ自動修復が完了しました。');
    });
  }, [loadAll, onRepaired, runAction]);

  const handleExportDiagnostics = useCallback(() => {
    void runAction('export', async () => {
      const res = await fetch(`${getHostBase()}${API_DOCTOR_EXPORT}`, { method: 'GET' });
      const rawText = await res.text();
      if (!res.ok) {
        throw new Error(`診断レポートの取得に失敗しました (HTTP ${res.status})`);
      }
      let outputText = rawText;
      if (rawText.trim()) {
        try {
          const parsed: unknown = JSON.parse(rawText);
          outputText = JSON.stringify(parsed, null, 2);
        } catch {
          outputText = rawText;
        }
      } else {
        outputText = JSON.stringify({ exportedAt: new Date().toISOString(), report }, null, 2);
      }
      triggerJsonDownload(outputText, DIAGNOSTICS_FILENAME);
      return `診断レポート (${DIAGNOSTICS_FILENAME}) を保存しました。`;
    });
  }, [report, runAction]);

  const handleOpenFolder = useCallback(() => {
    void runAction('open-folder', async () => {
      const modelDir = report?.modelDir ?? report?.model_dir ?? undefined;
      const resp = await fetchJson<ActionResultResponse>(
        'POST',
        API_GUI_OPEN_FOLDER,
        modelDir ? { path: modelDir } : {},
      );
      return extractActionMessage(resp, 'モデルフォルダを開きました。');
    });
  }, [report, runAction]);

  const handleToggleAutostart = useCallback(() => {
    const nextEnabled = !autostartEnabled;
    void runAction('autostart', async () => {
      const resp = await fetchJson<AutostartStatusResponse>('POST', API_GUI_AUTOSTART, {
        enabled: nextEnabled,
      });
      const resolved = resp?.enabled ?? resp?.autostart ?? nextEnabled;
      if (mountedRef.current) setAutostartEnabled(Boolean(resolved));
      return resolved
        ? 'PC起動時の自動起動を有効にしました。'
        : 'PC起動時の自動起動を無効にしました。';
    });
  }, [autostartEnabled, runAction]);

  const handleConfirmReset = useCallback(() => {
    void runAction('reset', async () => {
      const resp = await fetchJson<ActionResultResponse>('POST', API_ZERO_CLI_RESET, {
        confirm: true,
      });
      if (mountedRef.current) setResetConfirming(false);
      await loadAll(false);
      onReset?.();
      return extractActionMessage(resp, '安全な初期設定に戻しました。');
    });
  }, [loadAll, onReset, runAction]);

  const handleItemFix = useCallback(
    (itemId: string, action: string) => {
      void runAction(`fix:${itemId}`, async () => {
        if (action === 'fix_ttm') {
          const resp = await fetchJson<ActionResultResponse>('POST', API_GUI_FIX_TTM, {});
          await loadAll(false);
          onRepaired?.();
          return extractActionMessage(resp, 'メモリ上限 (TTM) の修復を実行しました。');
        }
        if (action === 'auto_repair_preset') {
          const resp = await fetchJson<ActionResultResponse>('POST', API_DOCTOR_AUTO_REPAIR, {
            checkId: itemId,
          });
          await loadAll(false);
          onRepaired?.();
          return extractActionMessage(resp, 'プリセット設定を自動修復しました。');
        }
        if (action === 'add_model_dir') {
          const picked = await fetchJson<ActionResultResponse>('POST', API_GUI_PICK_FOLDER, {});
          const selectedPath = extractPickedPath(picked);
          if (!selectedPath) {
            return 'フォルダの選択がキャンセルされました。';
          }
          const added = await fetchJson<ActionResultResponse>('POST', API_ZERO_CLI_MODEL_DIRS, {
            path: selectedPath,
            action: 'add',
          });
          await loadAll(false);
          onRepaired?.();
          return extractActionMessage(added, `モデルフォルダを追加しました: ${selectedPath}`);
        }
        const resp = await fetchJson<ActionResultResponse>('POST', API_DOCTOR_AUTO_REPAIR, {
          checkId: itemId,
          action,
        });
        await loadAll(false);
        onRepaired?.();
        return extractActionMessage(resp, '修復を実行しました。');
      });
    },
    [loadAll, onRepaired, runAction],
  );

  const items: readonly DoctorCheckItem[] = Array.isArray(report?.checks)
    ? report.checks
    : Array.isArray(report?.items)
      ? report.items
      : [];
  const overallStatus = normalizeOverallStatus(report, items);
  const isBusy = busyKey !== null;
  const summaryText = report?.summaryJa ?? report?.summary ?? '';
  const checkedAt = report?.checkedAt ?? report?.checked_at ?? null;

  return (
    <section
      className={className}
      aria-label="かんたん診断・自動修復"
      data-testid="rx7800xt-zero-cli-doctor-panel"
    >
      <Panel pad>
        <div className="stack" style={STACK_12}>
          <div className="row row--between" style={ROW_BETWEEN_WRAP}>
            <div className="stack" style={STACK_2}>
              <div className="row" style={ROW_WRAP_8}>
                <h3 className="h4" style={M0}>かんたん診断・自動修復</h3>
                <Pill tone={overallTone(overallStatus)} dot>
                  {loading && !report ? '診断中…' : overallLabelJa(overallStatus)}
                </Pill>
              </div>
              <p className="small muted" style={M0}>
                {summaryText
                  ? summaryText
                  : 'Ubuntu 24.04 / ROCm / RX 7800 XT の動作状態を点検し、ボタン操作だけで修復できます。'}
              </p>
            </div>
            <Btn
              size="sm"
              icon="refresh"
              disabled={loading || isBusy}
              aria-busy={loading}
              aria-label="再診断"
              onClick={handleRefresh}
            >
              {loading ? '診断中…' : '再診断'}
            </Btn>
          </div>

          <div className="row" style={ROW_WRAP_8} role="toolbar" aria-label="システム操作">
            <Btn
              size="sm"
              variant="primary"
              icon="bolt"
              disabled={isBusy}
              aria-busy={busyKey === 'auto-repair'}
              onClick={handleAutoRepair}
            >
              {busyKey === 'auto-repair' ? '修復中…' : 'おまかせ自動修復'}
            </Btn>

            <Btn
              size="sm"
              icon="download"
              disabled={isBusy}
              aria-busy={busyKey === 'export'}
              onClick={handleExportDiagnostics}
            >
              {busyKey === 'export' ? '保存中…' : '診断レポートを保存'}
            </Btn>

            <Btn
              size="sm"
              icon="folder"
              disabled={isBusy}
              aria-busy={busyKey === 'open-folder'}
              onClick={handleOpenFolder}
            >
              モデルフォルダを開く
            </Btn>

            <div style={AUTOSTART_BOX_STYLE}>
              <span>PC起動時に自動起動</span>
              <button
                type="button"
                role="switch"
                aria-checked={autostartEnabled}
                aria-label="PC起動時に自動起動"
                className="st-toggle"
                disabled={isBusy}
                onClick={handleToggleAutostart}
              />
              <span className="small muted">{autostartEnabled ? 'オン' : 'オフ'}</span>
            </div>

            {resetConfirming ? (
              <div style={CONFIRM_BOX_STYLE} role="group" aria-label="初期設定リセットの確認">
                <span className="small strong">初期設定に戻しますか？</span>
                <Btn
                  size="sm"
                  variant="danger"
                  disabled={isBusy}
                  aria-busy={busyKey === 'reset'}
                  onClick={handleConfirmReset}
                >
                  {busyKey === 'reset' ? 'リセット中…' : 'もう一度押して確定'}
                </Btn>
                <Btn
                  size="sm"
                  variant="ghost"
                  disabled={isBusy}
                  onClick={() => setResetConfirming(false)}
                >
                  キャンセル
                </Btn>
              </div>
            ) : (
              <Btn
                size="sm"
                variant="danger"
                icon="refresh"
                disabled={isBusy}
                onClick={() => setResetConfirming(true)}
              >
                安全な初期設定に戻す
              </Btn>
            )}
          </div>

          {notice ? (
            <p role="status" aria-live="polite" style={STATUS_BANNER_OK_STYLE}>
              {notice}
            </p>
          ) : null}

          {error ? (
            <p role="alert" aria-live="assertive" style={STATUS_BANNER_ERR_STYLE}>
              {error}
            </p>
          ) : null}
          {errorDetail ? (
            <details className="error-detail"><summary className="small">詳細</summary><pre className="small muted">{errorDetail}</pre></details>
          ) : null}

          <div className="stack" style={STACK_8} role="list" aria-label="診断チェック項目">
            {items.length > 0 ? (
              items.map((item, idx) => {
                const status = normalizeItemStatus(item);
                const key = item.id || `check-${idx}`;
                const title = item.labelJa ?? item.label ?? item.title ?? key;
                const detail = item.messageJa ?? item.message ?? item.detail ?? '';
                const fixAction = resolveFixAction(item);
                const showFixButton = fixAction !== null && status !== 'READY';
                const itemBusy = busyKey === `fix:${key}`;

                return (
                  <div key={key} role="listitem" style={CHECK_ROW_STYLE}>
                    <div className="stack" style={STACK_2}>
                      <div className="row" style={ROW_WRAP_6}>
                        <Pill badge tone={overallTone(status)}>
                          {itemLabelJa(status)}
                        </Pill>
                        <span className="small strong">{title}</span>
                      </div>
                      {detail ? (
                        <p className="small muted" style={M0}>
                          {detail}
                        </p>
                      ) : null}
                    </div>
                    {showFixButton && fixAction ? (
                      <Btn
                        size="sm"
                        variant={status === 'ERROR' ? 'primary' : 'secondary'}
                        disabled={isBusy}
                        aria-busy={itemBusy}
                        onClick={() => handleItemFix(key, fixAction)}
                      >
                        {itemBusy ? '実行中…' : resolveFixLabel(item, fixAction)}
                      </Btn>
                    ) : null}
                  </div>
                );
              })
            ) : loading ? (
              <p className="small muted" style={EMPTY_NOTE_STYLE}>
                システムを診断しています…
              </p>
            ) : (
              <p className="small muted" style={EMPTY_NOTE_STYLE}>
                診断項目はまだ取得されていません。「再診断」を押して最新状態を確認してください。
              </p>
            )}
          </div>

          {checkedAt ? (
            <p className="small muted" style={M0}>
              最終診断: {checkedAt}
            </p>
          ) : null}
        </div>
      </Panel>
    </section>
  );
});

export default Rx7800XtZeroCliDoctorPanel;
