import { tr } from '../lib/i18n';
import { useEffect, useRef, useState } from 'react';
import { Screen } from './layout';
import { Btn, ErrorNotice, Icon, Select } from './ui';
import { api } from '../lib/client';
import { useImeKeys } from '../lib/ime-keys';
import { parseLocation } from '../lib/router';
import { nativeAction, useNative, type NativeJob } from '../lib/native';
import { useStore } from '../lib/store';
import { nativeCatalogModels, catalogVersionLabel } from '../lib/native-catalog';
import { sizeGb } from '../lib/format';
import { NativeProgress } from './NativeModels';
import { ownFilesVision } from '../lib/own-files-vision';
import { GlimmerLocalCard } from './GlimmerLocalCard';

import { cleanDisplayName, customTarget, suggestedDisplayName } from '../lib/custom-models';

/** `custom`: the files are not a build Strata publishes (a fine-tune, a merge, another maker's quantization) but have the layout of a model its engines run: they are used in place under a name the person chooses. */
interface Preview { path: string; preview: { model_dir?: string; file_kind?: 'gguf' | 'strata' | 'mix'; plain_issues?: string[]; already_set_up?: { data_dir?: string | null; pack?: string | null } | null; file_count: number; total_bytes: number; file_set_status: string; issues: string[]; messages?: string[]; projectors?: { name: string; status: string; pinned: boolean; plain: string }[]; reads_pictures?: boolean; candidate_selection: { family: string; model: string; custom?: boolean; launch_only?: boolean; suggested_label?: string; family_title?: string; base_family?: string; base_model?: string } | null } }

interface DiscoveredItem {
    kind: 'model' | 'ple' | 'drafter' | 'lora';
    family: string;
    name: string;
    path: string;
    sizeBytes?: number;
    sizeGib?: number | null;
    recommendedPresetId?: string | null;
}

interface LinuxModelsPayload {
    ok: boolean;
    models?: DiscoveredItem[];
    items?: DiscoveredItem[];
}

interface OptimizedPresetItem {
    id: string;
    labelJa?: string;
    labelEn?: string;
    family?: string;
    badgeJa?: string;
    kvFormat?: string;
    maxContext?: number;
    pleIo?: string;
    drafter?: string;
    visionMode?: string;
    descriptionJa?: string;
}

interface OptimizedPresetsPayload {
    ok: boolean;
    presets?: Record<string, OptimizedPresetItem>;
    activePresetId?: string | null;
    osProfile?: string | null;
    paths?: Record<string, string>;
}

const CONTEXT_OPTIONS = [
    { value: '8192', label: '8K (8,192)' },
    { value: '32768', label: '32K (32,768)' },
    { value: '65536', label: '64K (65,536)' },
    { value: '131072', label: '128K (131,072)' },
    { value: '262144', label: '256K (262,144 · 推奨)' },
    { value: '524288', label: '512K (524,288 · 単一ストリーム)' },
];

const DRAFTER_OPTIONS = [
    { value: 'auto', label: '自動 (auto)' },
    { value: 'hybrid-dmtp', label: 'Hybrid DMTP (Qwen4 推奨)' },
    { value: 'dflash2', label: 'DFlash-2 (Muse Glimmer / 高速投機)' },
    { value: 'off', label: 'オフ (投機デコードなし)' },
];

const PLE_IO_OPTIONS = [
    { value: 'direct', label: 'NVMe ダイレクト (direct · 推奨)' },
    { value: 'auto', label: '自動 (auto)' },
    { value: 'none', label: 'なし / RAM (none)' },
];

const VISION_OPTIONS = [
    { value: 'cpu', label: 'CPU Vision (0 GiB VRAM · 推奨)' },
    { value: 'auto', label: '自動 (モデル付属プロジェクター使用)' },
    { value: 'no', label: 'オフ (テキストのみ)' },
];

const OS_PROFILE_OPTIONS = [
    { value: 'ubuntu_2404_headless', label: 'Ubuntu Headless (15,872 MiB · iGPU出力)' },
    { value: 'ubuntu_2404_display', label: 'Ubuntu Display (15,360 MiB · dGPU出力)' },
];

/** Supported local model file formats and families for Strata's local loader. */
export const SUPPORTED_FAMILIES_TEXT = 'Choose a complete local .gguf, .strata, or .mix model file (or a folder containing one complete model, such as Qwen3.8-Flash-Next, Qwen3.6-35B-A3B, HY-4 Flash, Inkling-2-Mini, or other local GGUF/Strata/Mix builds).';

/** The words for why a folder of model files cannot be used: a sentence and what to do, the checker's own codes under Details. */
export function problem(issues: string[]): { message: string; next: string } {
    const safeIssues = Array.isArray(issues) ? issues : [];
    const has = (re: RegExp) => safeIssues.some(i => re.test(i));
    if (has(/multiple_model_groups/))
        return { message: 'This folder holds more than one model.', next: 'Type the full path of the .gguf, .strata, or .mix file of the one you want, or choose a folder containing only that model.' };
    if (has(/incomplete_or_invalid_shard_set/))
        return { message: 'Some parts of this model are missing.', next: 'Put every part of one model (all the -0000N-of-0000M shard files) in one folder, then check again.' };
    return { message: 'These files could not be checked.', next: 'Check that the path points to a readable, complete .gguf, .strata, or .mix file (or a folder with one complete model), then try again. The file named under Details says what is wrong with it.' };
}

/** "Use local model files": choose the folder of a model you already have, or one .gguf, .strata, or .mix file, Strata checks it, and prepares and loads it without copying
 *  or downloading the model files. The same page layout and cards as the optimized models page. */
export function NativeLocalModel({ onBack }: { onBack: () => void }) {
    const native = useNative(), ime = useImeKeys();
    const hostHardware = useStore(s => s.hardware);
    const [typed, setTyped] = useState(''), [checked, setChecked] = useState<Preview | null>(null), [pending, setPending] = useState(false), [error, setError] = useState(''), [jobId, setJobId] = useState('');
    const mountedRef = useRef(true);
    const checkSeqRef = useRef(0);
    useEffect(() => {
        mountedRef.current = true;
        return () => { mountedRef.current = false; };
    }, []);
    const job = native?.jobs?.find(j => j.id === jobId);
    const active = native?.jobs?.find(j => j.state === 'running');
    const [label, setLabel] = useState('');

    // Model loading & RX 7800 XT optimization options
    const [discoveredItems, setDiscoveredItems] = useState<DiscoveredItem[]>([]);
    const [discovering, setDiscovering] = useState(false);
    const [presets, setPresets] = useState<Record<string, OptimizedPresetItem>>({});
    const [selectedPresetId, setSelectedPresetId] = useState<string>('qwen4_35b_k5v4_262k');
    const [activePresetId, setActivePresetId] = useState<string | null>(null);
    const [presetBusy, setPresetBusy] = useState(false);
    const [presetNotice, setPresetNotice] = useState('');

    const [contextLen, setContextLen] = useState<number>(262144);
    const [kvFormat, setKvFormat] = useState<string>('k5v4');
    const [drafting, setDrafting] = useState<string>('hybrid-dmtp');
    const [pleIo, setPleIo] = useState<string>('direct');
    const [visionChoice, setVisionChoice] = useState<string>('cpu');
    const [osProfile, setOsProfile] = useState<string>('ubuntu_2404_headless');
    const [plePath, setPlePath] = useState<string>('');
    const [drafterPath, setDrafterPath] = useState<string>('');
    const [loadAfter, setLoadAfter] = useState<boolean>(true);

    const discoveredModels = discoveredItems
        .filter(i => i.kind === 'model' && !/^(?:mmproj|dense\.bin|experts\.bin|expert-profile|draft_vocab|ref_base)/i.test(i.name))
        .sort((a, b) => {
            const rank = (f: string) => (f === 'qwen4' ? 0 : f === 'glimmer' ? 1 : f === 'nemochonk' ? 2 : 3);
            const r = rank(a.family) - rank(b.family);
            return r !== 0 ? r : a.name.localeCompare(b.name);
        });
    const discoveredPles = discoveredItems.filter(i => i.kind === 'ple');
    const discoveredDrafters = discoveredItems.filter(i => i.kind === 'drafter');

    async function refreshDiscoveryAndPresets() {
        setDiscovering(true);
        try {
            const [modelsRes, presetsRes] = await Promise.all([
                api.get<LinuxModelsPayload>('/api/rx7800xt/linux-models').catch(() => null),
                api.get<OptimizedPresetsPayload>('/api/rx7800xt/optimized-presets').catch(() => null),
            ]);
            if (!mountedRef.current) return;
            if (modelsRes?.ok && Array.isArray(modelsRes.items)) {
                setDiscoveredItems(modelsRes.items);
                const firstPle = modelsRes.items.find(i => i.kind === 'ple' && /q8_0/i.test(i.name))
                    ?? modelsRes.items.find(i => i.kind === 'ple');
                const firstDrafter = modelsRes.items.find(i => i.kind === 'drafter' && /dflash2/i.test(i.name))
                    ?? modelsRes.items.find(i => i.kind === 'drafter');
                if (firstPle && !plePath) setPlePath(firstPle.path);
                if (firstDrafter && !drafterPath) setDrafterPath(firstDrafter.path);
            }
            if (presetsRes?.ok && presetsRes.presets) {
                setPresets(presetsRes.presets);
                if (presetsRes.activePresetId) {
                    setActivePresetId(presetsRes.activePresetId);
                    setSelectedPresetId(presetsRes.activePresetId);
                }
                if (presetsRes.osProfile) {
                    setOsProfile(presetsRes.osProfile);
                }
            }
        } finally {
            if (mountedRef.current) setDiscovering(false);
        }
    }

    useEffect(() => {
        void refreshDiscoveryAndPresets();
    }, []);

    function selectPresetLocal(id: string) {
        setSelectedPresetId(id);
        const p = presets[id];
        if (!p) return;
        if (typeof p.maxContext === 'number' && p.maxContext > 0) setContextLen(p.maxContext);
        if (p.kvFormat) setKvFormat(p.kvFormat);
        if (p.drafter) setDrafting(p.drafter);
        if (p.pleIo) setPleIo(p.pleIo);
        if (p.visionMode) setVisionChoice(p.visionMode);
    }

    async function applyOptimizationPreset() {
        setPresetBusy(true);
        setPresetNotice('');
        setError('');
        try {
            const res = await api.post<{ ok: boolean; activePresetId?: string }>('/api/rx7800xt/optimized-presets/apply', {
                presetId: selectedPresetId,
                osProfile,
                paths: {
                    ...(typed.trim() ? { model: typed.trim() } : {}),
                    ...(plePath ? { ple: plePath } : {}),
                    ...(drafterPath ? { drafter: drafterPath } : {}),
                },
                currentConfig: {
                    kvFormat,
                    maxContext: contextLen,
                    pleIo,
                    drafter: drafting,
                    visionMode: visionChoice,
                    osProfile,
                },
            });
            if (!mountedRef.current) return;
            if (res?.activePresetId) setActivePresetId(res.activePresetId);
            setPresetNotice(`RX 7800 XT 最適化設定を保存しました (${kvFormat} / ${Math.round(contextLen / 1024)}K / ${drafting} / ${osProfile})`);
        } catch (e) {
            if (mountedRef.current) setError(e instanceof Error ? e.message : String(e));
        } finally {
            if (mountedRef.current) setPresetBusy(false);
        }
    }

    const selection = checked?.preview?.candidate_selection;
    const isCustom = selection?.custom === true;
    const launchOnly = selection?.launch_only === true;
    const previewIssues = Array.isArray(checked?.preview?.issues) ? checked.preview.issues : [];
    const hasStructuralFileError = previewIssues.some(i => /multiple_model_groups|incomplete_or_invalid_shard_set/.test(i));
    const usable = !!checked?.preview && !!selection && !hasStructuralFileError;
    const version = selection ? nativeCatalogModels(native?.catalog?.families ?? []).flatMap(f => f.sizes).find(s => s.sourceFamily === selection.family && s.model === selection.model) : undefined;
    const family = selection ? nativeCatalogModels(native?.catalog?.families ?? []).find(f => f.sizes.some(s => s.sourceFamily === selection.family && s.model === selection.model)) : undefined;
    async function check(path: string) {
        const seq = ++checkSeqRef.current;
        setPending(true);
        setError('');
        setChecked(null);
        try {
            const result = await api.post<Preview & { cancelled?: boolean }>('/api/native/local/preview', { path });
            if (!mountedRef.current || seq !== checkSeqRef.current)
                return;
            if (!result?.cancelled) {
                setChecked(result);
                setTyped(result.path);
                setLabel(suggestedDisplayName(result.preview?.candidate_selection?.suggested_label, result.path));
            }
        }
        catch (e) {
            if (mountedRef.current && seq === checkSeqRef.current)
                setError(e instanceof Error ? e.message : String(e));
        }
        finally {
            if (mountedRef.current && seq === checkSeqRef.current)
                setPending(false);
        }
    }
    /* The first-run page hands over the folder the person chose (#3507): it is checked at once, as if they had pressed Check files. */
    useEffect(() => { const path = parseLocation(window.location.hash).query.get('path'); if (path) { setTyped(path); void check(path); } }, []);
    /* Files that sit in a Strata data folder (<data>/models/<tag>) with their prepared model data beside them: that folder is used as the data
     * folder, so the prepared data is not made a second time. A folder the installer would not accept as a data folder is not passed. */
    const ownDataFolder = (() => { const d = checked?.preview?.already_set_up?.pack ? checked.preview.already_set_up.data_dir : null; return d && /strata/i.test(d.split(/[\\/]/).filter(Boolean).pop() ?? '') ? d : null; })();
    async function prepare() {
        if (!usable || !selection || !checked || launchOnly)
            return;
        setPending(true);
        setError('');
        try {
            const isInkling = selection.family === 'inkling-2-mini';
            // A custom build is used from the very file that was picked (the folder can hold the official files too); it is saved under the name the person chose, never over the official build of the same size.
            const localTarget = isCustom ? customTarget(checked.path, checked.preview.model_dir, true) : (isInkling || /\.mix1?$/i.test(checked.path)) && /\.(gguf|strata|mix1?)$/i.test(checked.path) ? checked.path : (checked.preview.model_dir ?? checked.path);
            const customName = isCustom ? cleanDisplayName(label) : '';
            if (isCustom && !customName)
                throw new Error('Give this model a name.');
            const resolvedDrafting = drafting === 'hybrid-dmtp' ? 'auto' : drafting;
            const result = await nativeAction<NativeJob>('operations', {
                kind: 'install',
                args: {
                    family: selection.family,
                    model: selection.model,
                    gguf_dir: localTarget,
                    ...(isCustom ? { custom_label: customName } : {}),
                    ...(ownDataFolder && !isCustom ? { data_dir: ownDataFolder } : {}),
                    context: isInkling ? Math.min(contextLen, 32768) : contextLen,
                    vision: visionChoice === 'auto'
                        ? ownFilesVision(checked.preview.projectors, native?.visionReader, native?.installed?.models, selection.family)
                        : visionChoice,
                    kv: kvFormat,
                    drafting: resolvedDrafting,
                    ...(pleIo && pleIo !== 'none' ? { ple_io: pleIo } : {}),
                    ...(plePath ? { ple_path: plePath } : {}),
                    ...(drafterPath && drafting !== 'off' ? { drafter_path: drafterPath } : {}),
                    loadAfter,
                },
            });
            if (!mountedRef.current)
                return;
            setJobId(result.id);
        }
        catch (e) {
            if (mountedRef.current)
                setError(e instanceof Error ? e.message : String(e));
        }
        finally {
            if (mountedRef.current)
                setPending(false);
        }
    }
    const found = checked ? problem(checked.preview?.issues ?? []) : null;
    const totalBytes = typeof checked?.preview?.total_bytes === 'number' && Number.isFinite(checked.preview.total_bytes) && checked.preview.total_bytes >= 0 ? checked.preview.total_bytes : 0;
    const fileCount = typeof checked?.preview?.file_count === 'number' && Number.isFinite(checked.preview.file_count) && checked.preview.file_count >= 0 ? checked.preview.file_count : 0;
    const ramGb = typeof native?.hardware?.ram_gb === 'number' && Number.isFinite(native.hardware.ram_gb) && native.hardware.ram_gb > 0
        ? native.hardware.ram_gb
        : (typeof hostHardware?.memory?.totalGb === 'number' && Number.isFinite(hostHardware.memory.totalGb) && hostHardware.memory.totalGb > 0 ? hostHardware.memory.totalGb : '—');
    const nativeGpus = native?.hardware?.gpus ?? [];
    const hostGpus = hostHardware?.gpus ?? [];
    const gpus = (() => {
        const merged = nativeGpus.map(g => ({ index: g.index, name: g.name, vram_gb: g.vram_gb }));
        const normName = (n: string) => n.toLowerCase().replace(/[^a-z0-9]/g, '');
        const hasCard = (name: string, vramGb: number) => merged.some(m => {
            const a = normName(m.name), b = normName(name);
            return (a && b && (a.includes(b) || b.includes(a))) || (Math.abs((m.vram_gb ?? 0) - vramGb) < 0.25 && ((/7800|navi32|gfx1101/.test(a) && /7800|navi32|gfx1101/.test(b)) || (/3060|ga106|sm86/.test(a) && /3060|ga106|sm86/.test(b))));
        });
        for (const hg of hostGpus) {
            if (!hg || hg.unified || hasCard(hg.name, hg.vramGb)) continue;
            merged.push({ index: merged.length + 100 + hg.index, name: hg.arch ? `${hg.name} (${hg.arch})` : hg.name, vram_gb: hg.vramGb });
        }
        return merged;
    })();
    const combinedVramGb = hostHardware?.accelerator?.heterogeneousMultiGpu && typeof hostHardware.accelerator.combinedVramGb === 'number' && hostHardware.accelerator.combinedVramGb > 0
        ? hostHardware.accelerator.combinedVramGb
        : null;
    const presetList = Object.values(presets);
    return <Screen plainHeader title={tr("Models")} actions={<Btn onClick={onBack}>{tr("Back")}</Btn>}>
  <div className="native-model-layout">
   <div className="stack stack--lg">
    <section className="st-card native-choice"><h2 className="h3">{tr("Use local model files (.gguf, .strata, or .mix)…")}</h2>
     <p className="small muted">{tr("Already have a local model on this computer, such as a fine-tune, merge, or quantization? Choose the folder that holds its files, or one of its .gguf, .strata, or .mix files. Strata checks them, prepares the model and loads it. Nothing is copied or downloaded, and your files are never changed.")}</p>
     <label className="input-field"><span>{tr("Folder with the model files, or one .gguf, .strata, or .mix file")}</span><input className="st-input" value={typed} placeholder={tr("Full path to the folder or the file")} spellCheck={false} onChange={e => setTyped(e.target.value)} {...ime.events} onKeyDown={e => {
         if (ime.owns(e) || e.nativeEvent.isComposing || e.nativeEvent.keyCode === 229 || e.keyCode === 229 || e.key === 'Process') {
             if (e.key === 'Enter' || e.key === 'Escape') {
                 e.preventDefault();
                 e.stopPropagation();
             }
             return;
         }
         if (e.key === 'Enter' && typed.trim()) void check(typed);
     }}/></label>
     <div className="native-settings-actions"><Btn icon="folder" disabled={pending || !!active} onClick={() => void check('')}>{tr("Choose folder")}</Btn><Btn disabled={pending || !typed.trim() || !!active} onClick={() => void check(typed)}>{tr(pending && !jobId ? 'Checking…' : 'Check files')}</Btn></div>
    </section>

    <section className="st-card native-choice" aria-label="検出済みローカルモデル">
     <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px', flexWrap: 'wrap' }}>
      <h2 className="h4" style={{ margin: 0 }}>このPCで検出されたローカルモデル</h2>
      <Btn size="sm" variant="secondary" disabled={discovering} onClick={() => void refreshDiscoveryAndPresets()}>
       {discovering ? 'スキャン中…' : '再スキャン'}
      </Btn>
     </div>
     {discoveredModels.length > 0 ? (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
       {discoveredModels.map(m => {
         const gib = typeof m.sizeBytes === 'number' && m.sizeBytes > 0 ? `${(m.sizeBytes / (1024 ** 3)).toFixed(2)} GiB` : '';
         const isSelected = typed === m.path;
         return (
          <div key={m.path} style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '10px', padding: '8px 10px', borderRadius: '8px', border: isSelected ? '1px solid var(--st-accent, #5b8cff)' : '1px solid var(--st-border, rgba(255,255,255,0.12))', background: isSelected ? 'rgba(91,140,255,0.08)' : 'transparent' }}>
           <div style={{ minWidth: 0, flex: 1 }}>
            <div className="small" style={{ fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{m.name}</div>
            <div className="xs muted" style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{m.family.toUpperCase()}{gib ? ` · ${gib}` : ''} · {m.path}</div>
           </div>
           <Btn size="sm" variant={isSelected ? 'primary' : 'secondary'} disabled={pending || !!active} onClick={() => {
             setTyped(m.path);
             if (m.recommendedPresetId && presets[m.recommendedPresetId]) {
               selectPresetLocal(m.recommendedPresetId);
             }
             void check(m.path);
           }}>選択して確認</Btn>
          </div>
         );
       })}
      </div>
     ) : (
      <p className="xs muted" style={{ margin: 0 }}>
       ~/models や ~/muse-glimmer-1.5 配下の .gguf / .strata / .mix ファイルを自動検出します。
      </p>
     )}
    </section>

    <section className="st-card native-choice" aria-label="モデル読み込み・RX 7800 XT 最適化オプション">
     <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px', flexWrap: 'wrap' }}>
      <h2 className="h4" style={{ margin: 0 }}>読み込み設定・RX 7800 XT 最適化オプション</h2>
      {activePresetId ? <span className="xs muted">適用中: {activePresetId}</span> : null}
     </div>

     {presetList.length > 0 ? (
      <label className="input-field">
       <span>1-Click 最適化プリセット</span>
       <Select
        ariaLabel="1-Click 最適化プリセット"
        value={selectedPresetId}
        options={presetList.map(p => ({ value: p.id, label: `${p.labelJa ?? p.labelEn ?? p.id}${p.badgeJa ? ` (${p.badgeJa})` : ''}` }))}
        onChange={selectPresetLocal}
       />
       {presets[selectedPresetId]?.descriptionJa ? <small className="muted">{presets[selectedPresetId].descriptionJa}</small> : null}
      </label>
     ) : null}

     <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '10px' }}>
      <label className="input-field">
       <span>コンテキスト長</span>
       <Select ariaLabel="コンテキスト長" value={String(contextLen)} options={CONTEXT_OPTIONS} onChange={v => setContextLen(Number(v))} />
      </label>
      <label className="input-field">
       <span>投機デコード (ドラフター)</span>
       <Select ariaLabel="投機デコード" value={drafting} options={DRAFTER_OPTIONS} onChange={setDrafting} />
      </label>
      <label className="input-field">
       <span>PLE I/O モード</span>
       <Select ariaLabel="PLE I/O モード" value={pleIo} options={PLE_IO_OPTIONS} onChange={setPleIo} />
      </label>
      <label className="input-field">
       <span>Vision 読み込みモード</span>
       <Select ariaLabel="Vision 読み込みモード" value={visionChoice} options={VISION_OPTIONS} onChange={setVisionChoice} />
      </label>
      <label className="input-field">
       <span>GPU VRAM 上限プロファイル</span>
       <Select ariaLabel="GPU VRAM 上限プロファイル" value={osProfile} options={OS_PROFILE_OPTIONS} onChange={setOsProfile} />
      </label>
     </div>

     {discoveredPles.length > 0 || discoveredDrafters.length > 0 ? (
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '10px' }}>
       {discoveredPles.length > 0 ? (
        <label className="input-field">
         <span>PLE ファイル (任意)</span>
         <Select
          ariaLabel="PLE ファイル"
          value={plePath}
          options={[{ value: '', label: '自動 / 指定なし' }, ...discoveredPles.map(p => ({ value: p.path, label: p.name }))]}
          onChange={setPlePath}
         />
        </label>
       ) : null}
       {discoveredDrafters.length > 0 ? (
        <label className="input-field">
         <span>ドラフターファイル (任意)</span>
         <Select
          ariaLabel="ドラフターファイル"
          value={drafterPath}
          options={[{ value: '', label: '自動 / 指定なし' }, ...discoveredDrafters.map(d => ({ value: d.path, label: d.name }))]}
          onChange={setDrafterPath}
         />
        </label>
       ) : null}
      </div>
     ) : null}

     <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '12px', flexWrap: 'wrap' }}>
      <label className="small" style={{ display: 'flex', alignItems: 'center', gap: '8px', cursor: 'pointer' }}>
       <input type="checkbox" checked={loadAfter} onChange={e => setLoadAfter(e.target.checked)} />
       <span>準備完了後に自動でモデルを読み込む</span>
      </label>
      <Btn size="sm" variant="secondary" disabled={presetBusy} onClick={() => void applyOptimizationPreset()}>
       {presetBusy ? '保存中…' : 'RX 7800 XT 最適化設定を保存'}
      </Btn>
     </div>
     {presetNotice ? <p className="xs" style={{ margin: 0, color: 'var(--st-ok, #34c759)' }}>{presetNotice}</p> : null}
    </section>

    <GlimmerLocalCard />

    {tr(checked ? <section className="st-card native-choice">{tr(usable ? <>
      <h2 className="h3">{tr(selection?.family_title ?? family?.title ?? 'Model found')}{tr(isCustom ? <> <span className="version-tag">{tr("Custom")}</span></> : null)}</h2>
      <p><strong>{tr(isCustom ? 'Custom build' : version ? catalogVersionLabel(version) : selection?.model ?? '')}</strong> · {tr(isCustom ? (version ? `${tr('Closest build:')} ${catalogVersionLabel(version)}` : selection?.model ?? '') : selection?.model ?? '')}</p>
      {tr(isCustom ? <label className="input-field local-model-name"><span>{tr("Display name")}</span><input className="st-input" aria-label={tr("Display name")} value={label} maxLength={80} spellCheck={false} disabled={pending || !!active} onChange={e => setLabel(e.target.value)} {...ime.events} onKeyDown={e => {
          if (ime.owns(e) || e.nativeEvent.isComposing || e.nativeEvent.keyCode === 229 || e.keyCode === 229 || e.key === 'Process') {
              if (e.key === 'Enter' || e.key === 'Escape') {
                  e.preventDefault();
                  e.stopPropagation();
              }
              return;
          }
          if (e.key === 'Enter' && !launchOnly && !pending && !active && cleanDisplayName(label)) {
              e.preventDefault();
              void prepare();
          }
      }}/><small className="muted">{tr("This is how the model is listed in Strata. Your files stay where they are.")}</small></label> : null)}
      <p className="small muted">{tr("{0} files · {1}", [fileCount, sizeGb(totalBytes / 1024 ** 3)])} · {Math.round(contextLen / 1024)}K · KV: {kvFormat} · ドラフター: {drafting}</p>
      {tr(checked.preview?.messages?.map(m => <p className="small muted" key={m}>{tr(m)}</p>))}
      {launchOnly ? null : <div className="native-model-actions"><Btn variant="primary" icon="models" disabled={pending || !!active || (isCustom && !cleanDisplayName(label))} onClick={() => void prepare()}>{tr(pending ? 'Checking…' : 'Prepare and load')}</Btn></div>}
     </> : <>
      <h2 className="h3">{tr(found!.message)}</h2>
      <p className="small muted">{tr(found!.next)}</p>
      {tr(checked.preview?.plain_issues?.map(m => <p className="small muted" key={m}>{tr(m)}</p>))}
      {tr(checked.preview?.messages?.map(m => <p className="small muted" key={m}>{tr(m)}</p>))}
      {tr((checked.preview?.issues ?? []).length ? <details><summary className="small">{tr("Details")}</summary><pre className="small muted error-detail-text">{(checked.preview?.issues ?? []).join(String.fromCharCode(10))}</pre></details> : null)}
     </>)}</section> : null)}
    {tr(active ? <NativeProgress job={active}/> : job?.state === 'error' ? <ErrorNotice message={job.error ?? job.summary} detail={job.details}/> : job?.state === 'done' ? <p className="small" role="status"><Icon name="check" size={15}/> {tr(job.summary)}</p> : null)}
    {tr(error ? <ErrorNotice message={error}/> : null)}
   </div>
   <aside className="stack stack--lg"><section className="st-card"><h2 className="h4">{tr("This computer")}</h2><p>{tr(ramGb)}{tr(" GB RAM")}</p>{combinedVramGb ? <p className="small"><strong>異種 2GPU 合計 VRAM: {combinedVramGb} GB</strong></p> : null}{tr(gpus.length ? gpus.map(g => <p className="small" key={g.index}>{tr(g.name)} · {tr(typeof g.vram_gb === 'number' && Number.isFinite(g.vram_gb) ? g.vram_gb : '—')}{tr(" GB")}</p>) : null)}</section></aside>
  </div>
 </Screen>;
}
