import { tr } from '../lib/i18n';
/** Default-OFF entry point for integrating existing media backends (no in-Strata DiT/VAE/vocoder). */
import { useCallback, useEffect, useState } from 'react';
import { Btn, ErrorNotice, Select } from '../components/ui';
import { Screen } from '../components/layout';
import { api } from '../lib/client';
import { useImeKeys } from '../lib/ime-keys';

type Modality = 'image' | 'tts' | 'video';
type MediaDownload = {
    state: string; path: string; bytes: number; progress: number | null;
    updatedAt: number | null; note: string;
};
type MediaFit = {
    ok: boolean; peakMib: number; requiredDiskMib: number; diskFreeMib: number | null;
    fitsRx: boolean; fitsRtx: boolean; swapGuard: boolean; zeroSwapGuard: boolean;
    reason: string; warnings: string[];
};
type MediaBackend = {
    id: string; title: string; envVar: string;
    binary: { ok: boolean; path?: string; reason: string };
};
type MediaModel = {
    id: string; title: string; modality: Modality; backend: string; primary: boolean;
    license: string; caps: string[]; quants: Record<string, number | null>;
    hfId?: string; defaultQuant?: string; verification: string; note: string;
    download?: MediaDownload; fit?: MediaFit;
};
type MediaConfig = {
    enabled: boolean; runnerAvailable: boolean; runnerMode: string;
    backends: MediaBackend[]; models: MediaModel[];
    rxCapMib?: number; rtxCapMib?: number; ramMib?: number;
    diskFreeMib: number | null; swapBytes: number;
    swapGuard: boolean; zeroSwapGuard: boolean; downloadEnabled: boolean;
    verifiedAt?: string; verificationNote: string;
};
type MediaJob = {
    id: string; modality: Modality; task: string; model: string; backend: string;
    quant: string; gpuPolicy: string; warnings: string[]; state: string;
    progress: number; error: string; result: unknown;
};
type MediaJobs = { enabled: boolean; activeId: string | null; runnerAvailable: boolean; jobs: MediaJob[] };
type StartResult = { ok: boolean; reason?: string; job?: MediaJob; warnings?: string[] };

const TASKS: Record<Modality, { value: string; label: string }[]> = {
    image: [{ value: 'image-t2i', label: 'Text to image' }, { value: 'image-i2i', label: 'Image to image' }, { value: 'image-inpaint', label: 'Inpainting' }, { value: 'image-edit', label: 'Instruction edit' }],
    tts: [{ value: 'tts', label: 'Speech' }, { value: 'tts-ja', label: 'Japanese speech' }, { value: 'tts-voice-clone', label: 'Voice clone' }],
    video: [{ value: 'video-t2v', label: 'Text to video' }, { value: 'video-i2v', label: 'Image to video' }],
};

export function MediaStudioScreen() {
    const [config, setConfig] = useState<MediaConfig | null>(null);
    const [jobs, setJobs] = useState<MediaJobs | null>(null);
    const [modality, setModality] = useState<Modality>('image');
    const [task, setTask] = useState('image-t2i');
    const [modelId, setModelId] = useState('qwen-image-2512');
    const [quant, setQuant] = useState('int4');
    const [prompt, setPrompt] = useState('');
    const [refAudio, setRefAudio] = useState('');
    const [imagePath, setImagePath] = useState('');
    const [maskPath, setMaskPath] = useState('');
    const [error, setError] = useState('');
    const [pending, setPending] = useState(false);
    const [fitResult, setFitResult] = useState<MediaFit | null>(null);
    const ime = useImeKeys();
    const load = useCallback(async () => {
        try {
            const [cfg, state] = await Promise.all([
                api.get<MediaConfig>('/api/media/config'),
                api.get<MediaJobs>('/api/media/jobs'),
            ]);
            setConfig(cfg); setJobs(state);
        } catch (reason) { setError(reason instanceof Error ? reason.message : String(reason)); }
    }, []);
    useEffect(() => { void load(); const timer = setInterval(() => void load(), 1000); return () => clearInterval(timer); }, [load]);
    const models = (config?.models ?? []).filter(m => m.modality === modality && m.caps.includes(task));
    const model = models.find(m => m.id === modelId) ?? models[0] ?? null;
    const quants = model ? Object.keys(model.quants).filter(q => model.quants[q] !== null) : [];
    const active = !!jobs?.activeId;
    async function operation(action: () => Promise<void>) {
        setPending(true); setError('');
        try { await action(); }
        catch (reason) { setError(reason instanceof Error ? reason.message : String(reason)); }
        finally { setPending(false); }
    }
    async function start() {
        await operation(async () => {
            const res = await api.post<StartResult>('/api/media/start', {
                modality, task, modelId: model?.id ?? '', quant,
                prompt: prompt.trim() || undefined,
                imagePath: imagePath.trim() || undefined,
                maskPath: maskPath.trim() || undefined,
                refAudio: refAudio.trim() || undefined,
            });
            if (!res.ok) setError(res.reason ?? 'Media job was refused.');
            await load();
        });
    }
    return <Screen width="normal" title={tr("Media")} titleDetail={tr("Existing backend integration · default off")} actions={<Btn size="sm" disabled={pending} onClick={() => void load()}>{tr("Refresh")}</Btn>}>
      <div className="stack" style={{ gap: 16 }}>
        <p className="small muted">{tr("Medias run through external backends (stable-diffusion.cpp / qwentts.cpp); Strata schedules jobs, selects models and enforces VRAM exclusion. No media binary is bundled, and no GPU measurement has been run here.")}</p>
        {config && !config.enabled ? <ErrorNotice message={tr("Media integration is off. Set STRATA_MEDIA_STUDIO=1 and provide a backend runner to enable it.")}/> : null}
        {config && !config.runnerAvailable ? <ErrorNotice message={tr("No media backend binary configured; jobs cannot start until a runner is attached.")}/> : null}
        {config && config.swapGuard === false ? <ErrorNotice message={tr(`OS swap is active (${config.swapBytes} bytes); the zero-swap invariant blocks media jobs.`)}/> : null}
        <section className="stack" style={{ gap: 8 }}>
          <h2 className="h3">{tr("Models and backends")}</h2>
          <p className="small muted">{tr(`Budgets: RX 7800 XT ${config?.rxCapMib ?? 15872} MiB · RTX 3060 ${config?.rtxCapMib ?? 12288} MiB · RAM ${config?.ramMib ?? 32768} MiB · disk free ${config?.diskFreeMib === null || config?.diskFreeMib === undefined ? 'unknown' : `${config.diskFreeMib} MiB`} · swap ${config?.swapBytes ?? 0} B (0 B required)`)}</p>
          <p className="xs muted">{tr("Downloads are not automated in this offline build: place SHA-pinned GGUF packs in the media-models folder, then refresh to see download state. Verified tags come from HF API metadata (2026-12-30); MiB sizes are estimates, not hardware measurements.")}</p>
          {(config?.backends ?? []).map(b => <p key={b.id} className="small muted">
            {tr(`${b.title}: `)}{b.binary.ok
              ? tr(`found ${b.binary.path}`)
              : tr(`not configured — set ${b.envVar}`)}
          </p>)}
          <div className="stack" style={{ gap: 6 }}>
            {(config?.models ?? []).map(m => {
              const dl = m.download;
              const fit = m.fit;
              return <div key={m.id} className="card">
                <div className="row" style={{ gap: 8, justifyContent: 'space-between', flexWrap: 'wrap' }}>
                  <strong>{tr(m.title)}{m.primary ? ' ★' : ''}</strong>
                  <span className="xs muted">{tr(dl?.state ?? 'not-downloaded')}</span>
                </div>
                <p className="xs muted">{tr(`${m.hfId ?? 'HF id unverified'} · ${m.license} · ${m.verification}`)}</p>
                <p className="xs muted">{tr(`Caps: ${m.caps.join(', ')} · download: ${dl?.state ?? 'not-downloaded'}${fit ? ` · peak ${fit.peakMib} MiB · disk need ${fit.requiredDiskMib} MiB · RX ${fit.fitsRx ? 'fits' : 'no'} / RTX ${fit.fitsRtx ? 'fits' : 'no'} · swap guard ${fit.swapGuard ? '0 B' : 'FAILED'}` : ''}`)}</p>
                {fit && !fit.ok ? <p className="xs muted">{tr(fit.reason)}</p> : null}
                <div className="row" style={{ gap: 8 }}>
                  <Btn size="sm" disabled={!fit?.ok || !config?.enabled} onClick={() => void operation(async () => {
                    const result = await api.post<MediaFit>('/api/media/models/check-fit', { modelId: m.id, quant: m.defaultQuant });
                    setFitResult(result);
                  })}>{tr("Check fit")}</Btn>
                  <Btn size="sm" disabled={!fit?.ok} onClick={() => {
                    setModality(m.modality);
                    setTask(m.caps[0] ?? TASKS[m.modality][0].value);
                    setModelId(m.id);
                    setQuant(m.defaultQuant ?? 'int4');
                    setFitResult(fit ?? null);
                    setError('');
                  }}>{tr("Use model")}</Btn>
                </div>
              </div>;
            })}
          </div>
          {fitResult ? <p className="small muted">{tr(fitResult.reason)}{fitResult.warnings.length ? ` · ${tr(fitResult.warnings.join(' · '))}` : ''}</p> : null}
        </section>
        <div className="row" style={{ gap: 8, flexWrap: 'wrap' }}>
          <Select ariaLabel={tr("Media type")} value={modality} options={[{ value: 'image', label: 'Image' }, { value: 'tts', label: 'TTS' }, { value: 'video', label: 'Video' }]} onChange={v => {
            setModality(v as Modality); setTask(TASKS[v as Modality][0].value); setModelId(''); setError('');
          }}/>
          <Select ariaLabel={tr("Task")} value={task} options={TASKS[modality]} onChange={v => { setTask(v); setError(''); }}/>
          <Select ariaLabel={tr("Model")} value={model?.id ?? ''} options={models.map(m => ({ value: m.id, label: `${m.title}${m.primary ? ' ★' : ''}` }))} onChange={v => { setModelId(v); setQuant('int4'); }}/>
          <Select ariaLabel={tr("Quantization")} value={quant} options={quants.map(q => ({ value: q, label: q }))} onChange={setQuant}/>
        </div>
        {model ? <p className="small muted">{tr(model.note)}{tr(" ")}{tr(`Verification: ${model.verification} · ${model.license}`)}</p> : <p className="small muted">{tr("No model matches this task.")}</p>}
        <label className="input-field"><span>{tr("Prompt / text")}</span><textarea className="st-input" rows={3} value={prompt} {...ime.events} onChange={e => setPrompt(e.target.value)} placeholder={tr("Describe the image, video or speech text…")}/></label>
        {(modality === 'image' && task !== 'image-t2i') || task === 'video-i2v' ? <label className="input-field"><span>{tr("Input image path")}</span><input className="st-input" value={imagePath} {...ime.events} onChange={e => setImagePath(e.target.value)}/></label> : null}
        {task === 'image-inpaint' ? <label className="input-field"><span>{tr("Mask path")}</span><input className="st-input" value={maskPath} {...ime.events} onChange={e => setMaskPath(e.target.value)}/></label> : null}
        {task === 'tts-voice-clone' ? <label className="input-field"><span>{tr("Reference voice audio path")}</span><input className="st-input" value={refAudio} {...ime.events} onChange={e => setRefAudio(e.target.value)}/></label> : null}
        <div className="row" style={{ gap: 8 }}>
          <Btn variant="primary" disabled={pending || active || !model || !config?.enabled || !config?.runnerAvailable} onClick={() => void start()}>{tr("Start job")}</Btn>
          {active && jobs?.activeId ? <Btn disabled={pending} onClick={() => void operation(async () => { await api.post(`/api/media/${jobs.activeId}/cancel`, {}); await load(); })}>{tr("Cancel")}</Btn> : null}
        </div>
        {error ? <ErrorNotice message={error}/> : null}
        <section className="stack" style={{ gap: 8 }}>
          <h2 className="h3">{tr("Jobs")}</h2>
          {!jobs?.jobs.length ? <p className="small muted">{tr("No media jobs yet.")}</p> : [...jobs.jobs].reverse().map(job => <div key={job.id} className="card">
            <div className="row" style={{ gap: 8, justifyContent: 'space-between' }}><strong>{tr(`${job.modality} · ${job.task}`)}</strong><span className="small muted">{tr(job.state)}</span></div>
            <p className="small muted">{tr(`${job.model} · ${job.quant} · ${job.backend} · VRAM policy: ${job.gpuPolicy}`)}</p>
            <progress max={100} value={job.progress}/>
            {job.error ? <ErrorNotice message={job.error}/> : null}
            {job.warnings.length ? <p className="xs muted">{tr(job.warnings.join(' · '))}</p> : null}
          </div>)}
        </section>
      </div>
    </Screen>;
}
