import { useEffect, useRef, useState, type CSSProperties } from 'react';
import { tr } from '../lib/i18n';
import { api } from '../lib/client';
import { nativeAction, useNative, type NativeJob } from '../lib/native';
import { resumeAfterUpdate } from '../lib/agent-pause';
import { fetchUpdateCheck, publishUpdateCheck, useInstalledVersions, useLastUpdateCheck, useStrataUpdateWaiting } from '../lib/update-check';
import { flushSessions, getState, pushToast } from '../lib/store';
import { plainFailureText } from '../lib/plain-errors';
import { saveUiResumeSnapshot } from '../lib/ui-resume';
import { Icon } from './ui';

/**
 * Minimal one-click update button in the left sidebar footer.
 *
 * Shows a clean icon + text button when an update is waiting (`Update available`). Clicking starts
 * downloading in the background while the loaded model and open chat continue normally; once ready,
 * the host snapshots the loaded model configuration, pauses agents, unloads the model, installs the
 * update, restarts Strata, and restores the exact model configuration and open chat/window.
 */
export function SidebarUpdateCard({ collapsed }: { collapsed: boolean }) {
  const [paused, setPaused] = useState(false);
  const [pausing, setPausing] = useState(false);
  const [starting, setStarting] = useState(false);
  const mountedRef = useRef(true);
  const watchedJobId = useRef<string | null>(null);
  const updateWaiting = useStrataUpdateWaiting();
  const installedVersions = useInstalledVersions();
  const lastCheck = useLastUpdateCheck(installedVersions);
  const hasRelevantJobs = useNative(n => !!n?.jobs?.some(j => j.kind === 'update-strata' || j.id === watchedJobId.current));
  const appUpdateOffer = useNative(n => n?.engine?.updateAvailable?.app ?? '');
  const jobs = useNative(n => (hasRelevantJobs ? (n?.jobs ?? null) : null));

  useEffect(() => {
    mountedRef.current = true;
    const controller = new AbortController();
    api.get<{ paused?: boolean }>('/api/agent/status', controller.signal).then(
      s => { if (mountedRef.current && !controller.signal.aborted) setPaused(s?.paused === true); },
      () => { /* keep default */ },
    );
    const changed = (e: Event) => setPaused((e as CustomEvent<boolean>).detail === true);
    window.addEventListener('strata:agents-paused', changed);
    return () => {
      mountedRef.current = false;
      controller.abort();
      window.removeEventListener('strata:agents-paused', changed);
    };
  }, []);

  const runningJob = jobs?.find(j => j.kind === 'update-strata' && j.state === 'running') ?? null;

  useEffect(() => {
    const id = watchedJobId.current;
    if (!id || !jobs) return;
    const job = jobs.find(j => j.id === id);
    if (!job || job.state === 'running') return;
    watchedJobId.current = null;
    if (job.state === 'done') {
      void fetchUpdateCheck().then(res => publishUpdateCheck(res, installedVersions)).catch(() => undefined);
      if (job.result?.reloadWindow === true) {
        window.location.reload();
        return;
      }
      if (job.summary) pushToast('success', job.summary);
    } else if (job.state === 'error' && job.error) {
      pushToast('error', plainFailureText(job.error).message);
    }
  }, [jobs, installedVersions]);

  // Local RX 7800 XT build: hide official release update button (keep Resume agents when paused).
  if (!paused && !runningJob && !starting) return null;

  const busy = starting || !!runningJob;
  const rawPct = runningJob?.result?.install?.download?.percent;
  const pct = typeof rawPct === 'number' && Number.isFinite(rawPct)
    ? Math.max(0, Math.min(100, Math.round(rawPct)))
    : null;
  const applying = runningJob?.step === 'applying' || /pausing|applying|reloading|restart/i.test(runningJob?.summary ?? '');

  const startUpdate = async () => {
    if (busy) return;
    setStarting(true);
    try {
      const snap = getState();
      const active = snap.sessions.find(s => s.id === snap.activeSession);
      saveUiResumeSnapshot({
        activeSession: snap.activeSession,
        remoteModel: snap.remoteModel,
        previewOpen: active?.previewOpen ?? null,
        fromUpdate: true,
      });
      await flushSessions().catch(() => undefined);
      const job = await nativeAction<NativeJob>('operations', { kind: 'update-strata', args: { seamless: true } });
      if (mountedRef.current && job?.id) watchedJobId.current = job.id;
    } catch (err) {
      if (mountedRef.current) {
        pushToast('error', plainFailureText(err instanceof Error ? err.message : String(err)).message);
      }
    } finally {
      if (mountedRef.current) setStarting(false);
    }
  };

  const handleResume = async () => {
    if (pausing || busy) return;
    setPausing(true);
    try {
      if (paused) { if (await resumeAfterUpdate()) setPaused(false); }
    } finally {
      if (mountedRef.current) setPausing(false);
    }
  };

  const isResumeOnly = paused && !busy && !updateWaiting;
  const rawNextVersion = !isResumeOnly
    ? (lastCheck?.strata?.status === 'available' ? lastCheck.strata.latestVersion : null) ?? (appUpdateOffer || null)
    : null;
  const versionBadge = rawNextVersion ? `v${String(rawNextVersion).replace(/^v/i, '')}` : null;
  const label = busy
    ? (applying ? tr('Applying update…') : tr('Downloading…'))
    : tr(isResumeOnly ? 'Resume agents' : 'Update available');
  const title = isResumeOnly
    ? tr('Let the paused agents work again')
    : (busy && pct !== null ? `${label} ${pct}%` : versionBadge ? `${label} (${versionBadge})` : label);
  const progressStyle = busy && pct !== null ? ({ '--update-scale': (pct / 100).toFixed(3) } as CSSProperties) : undefined;

  return (
    <button
      type="button"
      className={collapsed ? 'navitem nav-update-btn nav-update-btn--rail' : 'navitem nav-update-btn'}
      data-loading={busy || undefined}
      data-paused={isResumeOnly || undefined}
      style={progressStyle}
      disabled={busy || pausing}
      aria-busy={busy || pausing || undefined}
      title={title}
      aria-label={collapsed ? title : undefined}
      onClick={isResumeOnly ? () => void handleResume() : () => void startUpdate()}
    >
      <span className="nav-update-btn__icon" aria-hidden="true">
        <Icon name={busy || isResumeOnly ? 'refresh' : 'download'} size={collapsed ? 17 : 14} className={busy ? 'nav-update-btn__spin' : 'nav-update-btn__glyph'}/>
        {collapsed && !busy ? <span className="nav-update-btn__dot"/> : null}
      </span>
      {collapsed ? null : <span className="nav-update-btn__label">{label}</span>}
      {!collapsed && busy && pct !== null && !applying ? (
        <span className="nav-update-btn__pct">{pct}%</span>
      ) : !collapsed && !busy ? (
        <span className="nav-update-btn__meta" aria-hidden="true">
          {versionBadge ? <span className="nav-update-btn__ver">{versionBadge}</span> : null}
          <Icon name="chevron" size={12} className="nav-update-btn__arrow"/>
        </span>
      ) : null}
    </button>
  );
}
