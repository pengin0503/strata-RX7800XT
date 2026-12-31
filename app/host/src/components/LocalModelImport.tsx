import { localeTag, tr } from '../lib/i18n';
import { useEffect, useRef, useState } from 'react';
import { Btn, Dialog, ErrorNotice, Icon } from './ui';
import { api } from '../lib/client';
import { addLocalModel } from '../lib/store';
import { sizeGb } from '../lib/format';
import { useImeKeys } from '../lib/ime-keys';
import type { LocalModelFolder, LocalModelPreview } from '../lib/types';
import { guiFailureText } from '../lib/plain-errors';

const IMPORT_FAILURE_FALLBACK = 'The operation could not finish. Check the engine connection and try again.';
const importFailureText = (raw: unknown) => guiFailureText(raw, tr(IMPORT_FAILURE_FALLBACK));

const fileSize = (bytes: number) => {
    const safe = Number.isFinite(bytes) && bytes >= 0 ? bytes : 0;
    return safe < 1024 ** 2 ? `${Math.max(1, Math.round(safe / 1024))} KB` : safe < 1024 ** 3 ? `${Math.round(safe / 1024 ** 2)} MB` : sizeGb(safe / 1024 ** 3);
};

export function LocalModelImport({ open, directory, onClose, onChoose }: {
    open: boolean;
    directory: string;
    onClose: () => void;
    onChoose: (id: string) => void;
}) {
    const [folder, setFolder] = useState<LocalModelFolder | null>(null), [path, setPath] = useState(''), [preview, setPreview] = useState<LocalModelPreview | null>(null);
    const [name, setName] = useState(''), [pending, setPending] = useState(false), [error, setError] = useState('');
    const [query,setQuery]=useState('');
    const ime = useImeKeys();
    const mountedRef = useRef(true);
    const browseAbortRef = useRef<AbortController | null>(null);
    const reqSeqRef = useRef(0);

    useEffect(() => {
        mountedRef.current = true;
        return () => {
            mountedRef.current = false;
            browseAbortRef.current?.abort();
            browseAbortRef.current = null;
        };
    }, []);

    useEffect(() => {
        if (open) {
            setPreview(null);
            setError('');
            void browse(directory);
        } else {
            browseAbortRef.current?.abort();
            browseAbortRef.current = null;
        }
    }, [open, directory]);

    async function browse(input: string, offset=0, filter='') {
        browseAbortRef.current?.abort();
        const controller = new AbortController();
        browseAbortRef.current = controller;
        const seq = ++reqSeqRef.current;
        setPending(true);
        setError('');
        try {
            const next = await api.get<LocalModelFolder>(`/api/local-models/browse?directory=${encodeURIComponent(input)}&offset=${offset}&query=${encodeURIComponent(filter)}`, controller.signal);
            if (!mountedRef.current || reqSeqRef.current !== seq) return;
            setFolder(next);
            setQuery(filter);
            setPath(next.directory);
            setPreview(null);
        }
        catch (e) {
            if (!mountedRef.current || reqSeqRef.current !== seq || (e instanceof DOMException && e.name === 'AbortError')) return;
            setPath(input);
            setError(e instanceof Error ? e.message : String(e));
        }
        finally {
            if (mountedRef.current && reqSeqRef.current === seq)
                setPending(false);
        }
    }
    async function inspect(file: string) {
        browseAbortRef.current?.abort();
        const controller=new AbortController();
        browseAbortRef.current=controller;
        const seq = ++reqSeqRef.current;
        setPending(true);
        setError('');
        try {
            const next = await api.post<LocalModelPreview>('/api/local-models/inspect', { path: file }, controller.signal);
            if (!mountedRef.current || reqSeqRef.current !== seq) return;
            setPreview(next);
            setName(next.variant.name);
        }
        catch (e) {
            if (!mountedRef.current || reqSeqRef.current !== seq || controller.signal.aborted) return;
            setError(e instanceof Error ? e.message : String(e));
        }
        finally {
            if (mountedRef.current && reqSeqRef.current === seq)
                setPending(false);
        }
    }
    async function useModel() {
        if (!preview || pending)
            return;
        setPending(true);
        setError('');
        try {
            const id = await addLocalModel(preview.variant.local!.path, name);
            if (!mountedRef.current) return;
            onChoose(id);
            onClose();
        }
        catch (e) {
            if (!mountedRef.current) return;
            setError(e instanceof Error ? e.message : String(e));
        }
        finally {
            if (mountedRef.current)
                setPending(false);
        }
    }
    const close = () => {
        if (!pending) onClose();
    };
    const totalPreviewBytes = preview ? preview.variant.local!.files.reduce((n, f) => n + (Number.isFinite(f.bytes) && f.bytes >= 0 ? f.bytes : 0), 0) : 0;
    const rawContextLength = preview?.variant.local?.contextLength ?? 0;
    const knownContext=preview?.variant.local?.contextDeclared!==false&&Number.isFinite(rawContextLength)&&rawContextLength>0;
    const contextLabel=!knownContext?tr('Not declared'):rawContextLength%1024===0?((rawContextLength/1024).toLocaleString(localeTag())+'K '+tr('tokens')):(rawContextLength.toLocaleString(localeTag())+' '+tr('tokens'));
    const plainError = error ? importFailureText(error) : '';

    return <Dialog open={open} title={tr("Use a local model")} className="local-model-dialog" onClose={close} actions={<><Btn disabled={pending} onClick={preview ? () => { setPreview(null); setError(''); } : close}>{tr(preview ? 'Choose another file' : 'Cancel')}</Btn>{preview ? <Btn variant="primary" icon="models" disabled={pending || !name.trim()} onClick={() => void useModel()}>{tr(pending ? 'Adding…' : 'Use this model')}</Btn> : null}</>}>
  {preview ? <div className="local-model-review">
   <div className="local-model-review__identity"><Icon name="model-file" size={25}/><div><strong>{preview.variant.name}</strong><small>{tr("Local model file \u00B7 ")}{tr(preview.variant.local!.shards === 1 ? 'One file' : `${preview.variant.local!.shards} files found`)}</small></div></div>
   <dl className="local-model-facts"><div><dt>{tr("Architecture")}</dt><dd>{preview.variant.local!.architecture}</dd></div><div><dt>{tr("Quantization")}</dt><dd>{preview.variant.quant}</dd></div><div><dt>{tr("Size")}</dt><dd>{fileSize(totalPreviewBytes)}</dd></div><div><dt>{tr("Context limit")}</dt><dd>{contextLabel}</dd></div></dl>
   <label className="local-model-name">{tr("Display name")}<input className="st-input" value={name} maxLength={160} onChange={e => setName(e.target.value)} disabled={pending} {...ime.events} onKeyDown={e => { if (ime.owns(e) || e.nativeEvent.isComposing || e.keyCode === 229 || e.key === 'Process') { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); } if (e.key === 'Enter') e.preventDefault(); return; } if (e.key === 'Enter' && !pending && name.trim()) { e.preventDefault(); void useModel(); } }}/></label>
   <details className="local-model-files"><summary>{tr(preview.variant.local!.shards === 1 ? 'File location' : 'Model files')}</summary><code>{preview.variant.local!.path}</code>{preview.files.length > 1 ? <ul>{preview.files.map(file => <li key={file}>{file}</li>)}</ul> : null}</details>
   <p className="small muted">{tr("Strata uses these files in place. You can load the model after adding it.")}</p>
   <p className="local-model-compatibility small"><Icon name="info" size={16}/><span>{tr("Custom model \u00B7 engine compatibility is checked when loading. Memory estimates use the file\u2019s metadata.")}</span></p>
   {!preview.variant.local!.hasChatTemplate ? <p className="small muted">{tr("No chat template is declared; response formatting depends on the engine.")}</p> : null}
  </div> : <div className="local-model-browser">
   <p className="small muted">{tr("Choose the model’s .strata or .gguf file. For a split .gguf model, choose any shard; Strata finds the first and checks the full set.")}</p>
   <form className="local-model-browser__path" onSubmit={e => {
                e.preventDefault();
                if (!pending)
                    void (/\.(gguf|strata|mix1?)$/i.test(path.trim()) ? inspect(path) : browse(path));
            }}><input className="st-input" aria-label={tr("Model file or folder path")} placeholder={tr("Model file or folder path")} value={path} disabled={pending} onChange={e => setPath(e.target.value)} {...ime.events} onKeyDown={e => { if (ime.owns(e) || e.nativeEvent.isComposing || e.keyCode === 229 || e.key === 'Process') { if (e.key === 'Enter') e.preventDefault(); if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); } return; } }}/><Btn type="submit" disabled={pending || !path.trim()}>{tr("Go")}</Btn></form>
   <div className="local-model-browser__navigation"><div>{folder?.shortcuts.map(shortcut => <Btn key={shortcut.path} size="sm" icon="folder" disabled={pending} onClick={() => void browse(shortcut.path)}>{tr(shortcut.name)}</Btn>)}</div><Btn size="sm" disabled={pending || !folder?.parent} onClick={() => folder?.parent && void browse(folder.parent)}>{tr("Up a folder")}</Btn></div>
   <div className="local-model-browser__list" aria-label={tr("Local model files")} aria-busy={pending}>{pending ? <p className="small muted" role="status">{tr("Reading files\u2026")}</p> : folder?.entries.length ? folder.entries.map(entry => <button key={entry.path} className="local-model-file" aria-label={tr("{0} {1}", [entry.kind === 'folder' ? tr('Open folder') : tr('Choose file'), entry.name])} onClick={() => void (entry.kind === 'folder' ? browse(entry.path) : inspect(entry.path))}><Icon name={entry.kind === 'folder' ? 'folder' : 'model-file'} size={19}/><span title={entry.name}>{entry.name}</span>{entry.kind === 'folder' ? <Icon name="chevron" size={15}/> : <small>{fileSize(entry.bytes ?? 0)}</small>}</button>) : <div className="local-model-browser__empty"><Icon name="folder" size={26}/><strong>{tr("No model files here")}</strong><p className="small muted">{tr("Open another folder or enter a model\u2019s full path above.")}</p></div>}</div>
   {folder ? <div className="local-model-browser__navigation"><form onSubmit={e=>{e.preventDefault();void browse(folder.directory,0,query);}}><input className="st-input" aria-label={tr("Filter model files")} value={query} onChange={e=>setQuery(e.target.value)}/><Btn size="sm" type="submit" disabled={pending}>{tr("Search")}</Btn></form><div><Btn size="sm" disabled={pending||!((folder.offset??0)>0)} onClick={()=>void browse(folder.directory,Math.max(0,(folder.offset??0)-1000),folder.query??'')}>{tr("Previous")}</Btn><Btn size="sm" disabled={pending||folder.nextOffset==null} onClick={()=>void browse(folder.directory,folder.nextOffset??0,folder.query??'')}>{tr("Next")}</Btn></div></div> : null}
   <p className="xs muted">{tr("Only folders and .strata or .gguf files are shown. LoRA adapters and image projectors need separate support.")}</p>
  </div>}
  {error ? <ErrorNotice message={plainError} detail={plainError !== error ? error : undefined} next={tr("Choose a complete text model file (.strata or .gguf).")}/> : null}
 </Dialog>;
}
