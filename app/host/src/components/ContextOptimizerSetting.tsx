import { useEffect, useRef, useState, type KeyboardEvent } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import { useImeKeys } from '../lib/ime-keys';
import { Btn } from './ui';
import { guiFailureText } from '../lib/plain-errors';

const SETTINGS_FAILURE_FALLBACK = 'The operation could not finish. Check the engine connection and try again.';
const settingFailureText = (raw: unknown) => guiFailureText(raw, tr(SETTINGS_FAILURE_FALLBACK));

type OptimizerSettings = { enabled: boolean; baseUrl: string; model: string; timeoutMs: number };
const path = '/api/agent/context-optimizer';

export function ContextOptimizerSetting() {
  const [draft, setDraft] = useState<OptimizerSettings | null>(null);
  const [enabled, setEnabled] = useState(false);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const aliveRef = useRef(true);
  const submitSeqRef = useRef(0);
  const ime = useImeKeys();

  useEffect(() => {
    aliveRef.current = true;
    const controller = new AbortController();
    api.get<OptimizerSettings>(path, controller.signal).then(settings => {
      if (!aliveRef.current) return;
      setDraft(settings);
      setEnabled(settings.enabled);
    }).catch(() => {
      if (aliveRef.current && !controller.signal.aborted) setError(tr('Context Optimizer settings are unavailable.'));
    });
    return () => {
      aliveRef.current = false;
      controller.abort();
    };
  }, []);

  if (!draft) return <span className={error ? 'xs' : 'xs muted'} role={error ? 'alert' : 'status'}>{error || tr('Loading…')}</span>;
  const edit = (patch: Partial<OptimizerSettings>) => {
    setDraft(prev => (prev ? { ...prev, ...patch } : prev));
    setNotice('');
    setError('');
  };
  const guardImeKey = (e: KeyboardEvent<HTMLInputElement>) => {
    if (ime.owns(e) || e.nativeEvent.isComposing || e.nativeEvent.keyCode === 229 || e.keyCode === 229 || e.key === 'Process') {
      if (e.key === 'Escape' || e.key === 'Enter') e.preventDefault();
      e.stopPropagation();
    }
  };
  const submit = async (test: boolean) => {
    const seq = ++submitSeqRef.current;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      if (test) {
        const result = await api.post<{ ok: boolean; durationMs: number }>(path + '/test', draft);
        if (!aliveRef.current || seq !== submitSeqRef.current) return;
        if (result.ok) {
          const ms = Number.isFinite(result.durationMs) && result.durationMs >= 0 ? Math.round(result.durationMs) : 0;
          setNotice(tr('Model test passed ({0} ms).', [ms]));
        } else setError(tr('The local model did not return a usable selection. Check the server, model ID and timeout.'));
      } else {
        const saved = await api.post<OptimizerSettings>(path, draft);
        if (!aliveRef.current || seq !== submitSeqRef.current) return;
        setDraft(saved);
        setEnabled(saved.enabled);
        setNotice(tr('Saved. The next assistant request applies this after active chats finish.'));
      }
    } catch (e) {
      if (aliveRef.current && seq === submitSeqRef.current) setError(settingFailureText(e instanceof Error ? e.message : tr('Context Optimizer settings are unavailable.')));
    } finally {
      if (aliveRef.current && seq === submitSeqRef.current) setBusy(false);
    }
  };

  const timeoutSecValue = Number.isFinite(draft.timeoutMs) && draft.timeoutMs > 0 ? draft.timeoutMs / 1000 : '';

  return <details>
    <summary>{tr('Configure local model')} · {tr(enabled ? 'On' : 'Off')}</summary>
    <fieldset className="stack" disabled={busy}>
      <label className="row">
        <input type="checkbox" checked={draft.enabled} onChange={e => edit({ enabled: e.target.checked })}/>
        {tr('Enable Context Optimizer')}
      </label>
      <label className="input-field"><span>{tr('Base URL')}</span>
        <input className="st-input" type="url" value={draft.baseUrl} placeholder="http://127.0.0.1:8080/v1" spellCheck={false}
          {...ime.events}
          onKeyDown={guardImeKey}
          onChange={e => edit({ baseUrl: e.target.value.trim() })}/>
      </label>
      <label className="input-field"><span>{tr('Model ID')}</span>
        <input className="st-input" value={draft.model} spellCheck={false}
          {...ime.events}
          onKeyDown={guardImeKey}
          onChange={e => edit({ model: e.target.value.trim() })}/>
      </label>
      <label className="input-field"><span>{tr('Timeout in seconds')}</span>
        <input className="st-input" type="number" min={1} max={60} step={1} value={timeoutSecValue}
          {...ime.events}
          onKeyDown={guardImeKey}
          onChange={e => {
            if (e.target.value === '') { edit({ timeoutMs: 0 }); return; }
            const sec = Number(e.target.value);
            if (Number.isFinite(sec)) edit({ timeoutMs: Math.max(0, Math.min(60, Math.round(sec))) * 1000 });
          }}/>
      </label>
      <span className="row">
        <Btn size="sm" disabled={!draft.baseUrl || !draft.model} onClick={() => void submit(true)}>{tr('Test model')}</Btn>
        <Btn size="sm" onClick={() => void submit(false)}>{tr('Save')}</Btn>
      </span>
      {notice && <span className="xs muted" role="status">{notice}</span>}
      {error && <span className="xs" role="alert">{error}</span>}
    </fieldset>
  </details>;
}
