import { tr } from '../lib/i18n';
import { useEffect, useMemo, useRef, useState, type DragEvent } from 'react';
import { Screen } from './layout';
import { VersionPicker, versionName } from './VersionPicker';
import { FamilySwitch } from './FamilySwitch';
import { PcComputer } from './PcComputer';
import { cardRoomGb, contextCacheGb, fitOn, memoryNeeded, versionFit } from '../lib/native-fit';
import { contextIsTight, defaultContext, DEFAULT_CONTEXT, openingContext } from '../lib/default-context';
import { GpuRoles } from './GpuRoles';
import { fromLegacy, normalize as normalizeRoles, order as roleOrder, recommend as recommendRoles, rows as roleRows, sameRoles, savedSelection, vramOn, type RoleCard, type Roles } from '../lib/gpu-roles';
import { Btn, Dialog, ErrorNotice, Icon, Select, Slider } from './ui';
import { installProgress, installStage, stageText, useDownloadEta } from '../lib/download-eta';
import { useKept } from '../lib/kept-state';
import { DownloadParts } from './DownloadParts';
import { EngineWarning } from './EngineWarning';
import { EngineUpdateCard } from './EngineUpdateCard';
import { EngineUpdateDialog } from './EngineUpdateDialog';
import { sizeGb } from '../lib/format';
import { NativeDeleteDialog } from './NativeDelete';
import { guiFailureText, plainFailureText } from '../lib/plain-errors';
import { dataFolderOfflineNotice } from '../lib/data-folder-offline';
import { api } from '../lib/client';
import { go, setSettingsSection, selectRemoteModel, pushToast } from '../lib/store';
import { installedListPending, nativeAction, useNative, type NativeJob } from '../lib/native';
import { saveLastLoadedModel, loadLastLoadedModel, clearLastLoadedModel, type RememberedModelRecord } from '../lib/mixServeDesktopBridge.mjs';
import { tuneEffective } from '../lib/native-tune';
import { tunedFields } from '../lib/tune-values';
import { shownVision, steadyNoReader } from '../lib/pictures-choice';
import { draftingChoices as draftingOptions, resolveDrafter } from '../lib/drafting';
import { NativeSettings } from './NativeSettings';
import { NativeSettingsFile } from './NativeSettingsFile';
import { RunImageModel } from './RunImageModel';
import { IMAGE_GENERATION_VISIBLE } from '../lib/features';
import { useStore } from '../lib/store';
import { useImeKeys } from '../lib/ime-keys';
import { NativePresets } from './NativePresets';
import { NativeTune } from './NativeTune';
import { NativeTuneBadge } from './NativeTuneBadge';
import { loadsAsIs } from '../lib/load-decision';
import { commitWarning } from '../lib/commit-warning';
import { nativeCatalogModels, catalogVersionLabel, fetchesPictures, hasKvChoice, HY4_FAMILY, INKLING_FAMILY } from '../lib/native-catalog';

const LOAD_FAILURE_FALLBACK = 'The operation could not finish. Check the engine connection and try again.';
/** Plain sentence for model load/unload alerts; raw technical text stays under ErrorNotice Details. */
const loadFailureText = (raw: unknown) => guiFailureText(raw, LOAD_FAILURE_FALLBACK);

const LOCAL_MODEL_FILE_RE = /\.(gguf|strata|mix1?)$/i;
function isLocalModelFilePath(value: string): boolean {
    const trimmed = value.trim();
    if (!trimmed || trimmed.includes('\0')) return false;
    return /^(?:\/|[A-Za-z]:[\\/])/.test(trimmed) && LOCAL_MODEL_FILE_RE.test(trimmed);
}
function decodeDroppedModelUri(line: string): string | null {
    const raw = line.trim();
    if (!raw || raw.startsWith('#')) return null;
    if (/^file:\/\//i.test(raw)) {
        let pathPart = raw.replace(/^file:\/\/(?:localhost)?/i, '');
        try { pathPart = decodeURIComponent(pathPart); } catch { /* keep raw */ }
        pathPart = pathPart.replace(/^\/([A-Za-z]:[\\/])/, '$1');
        return isLocalModelFilePath(pathPart) ? pathPart : null;
    }
    return isLocalModelFilePath(raw) ? raw : null;
}
function extractDroppedLocalModel(dt: DataTransfer | null): { path: string | null; strippedName: string | null; sawFiles: boolean } {
    if (!dt) return { path: null, strippedName: null, sawFiles: false };
    const files = Array.from(dt.files ?? []);
    let strippedName: string | null = null;
    for (const f of files) {
        const candidatePath = typeof (f as File & { path?: unknown }).path === 'string' ? (f as File & { path?: string }).path!.trim() : '';
        if (candidatePath && isLocalModelFilePath(candidatePath)) {
            return { path: candidatePath, strippedName: null, sawFiles: true };
        }
        if (!strippedName && typeof f.name === 'string' && LOCAL_MODEL_FILE_RE.test(f.name)) {
            strippedName = f.name;
        }
    }
    for (const mime of ['text/uri-list', 'text/plain']) {
        const raw = dt.getData(mime);
        if (!raw) continue;
        for (const line of raw.split(/\r?\n/)) {
            const parsed = decodeDroppedModelUri(line);
            if (parsed) return { path: parsed, strippedName: null, sawFiles: true };
        }
    }
    return { path: null, strippedName, sawFiles: files.length > 0 };
}
export function NativeModels({ onOtherModels, onReady, onImport, onConnectEngine }: {
    onOtherModels: () => void;
    onImport?: () => void;
    onConnectEngine?: () => void;
    onReady?: () => void;
}) {
    const ime = useImeKeys();
    const native = useNative(), imageLibrary = useStore(s => s.imageModels), hardware = useStore(s => s.hardware);
    // The choices are kept while the page is closed (Models -> Monitor -> Models used to start them over and a person lost track of what was downloading).
    const [family, setFamily] = useKept('models.family', ''), [size, setSize] = useKept('models.size', ''), [context, setContext] = useKept('models.context', DEFAULT_CONTEXT), [contextPicked, setContextPicked] = useKept('models.contextPicked', false), [vision, setVision] = useKept('models.vision', 'yes');
    const manual = useStore(s => s.setup?.choices?.onboarding?.manual ?? false);
    const [expert, setExpert] = useKept('models.expert', manual), [multiple, setMultiple] = useKept('models.multiple', false), [roles, setRoles] = useKept<Roles | null>('models.roles', null), [kv, setKv] = useKept('models.kv', 'int8'), [lowRam, setLowRam] = useKept('models.lowRam', 'auto'), [split, setSplit] = useKept('models.split', 'auto');
    const [resourceProfile, setResourceProfile] = useKept<'work' | 'performance'>('models.profile', 'work');
    // The applied signature survives navigation; keep its Drafting choice with it.
    const [drafting, setDrafting] = useKept('models.drafting', 'auto');
    const [pending, setPending] = useState(false), [error, setError] = useState(''), [plan, setPlan] = useState<Record<string, any> | null>(null), [drafterGb, setDrafterGb] = useState<number | null>(null), [loadedError, setLoadedError] = useState(''), [tuneOpen, setTuneOpen] = useState(false), [jobId, setJobId] = useKept('models.job', ''), [manage, setManage] = useState(false);
    const [toastedJob, setToastedJob] = useKept('models.toasted', ''), [appliedSig, setAppliedSig] = useKept('models.applied', '');
    const mounted = useRef(true); useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);
    const presetPending = useRef(false), visionPicks = useRef(new Map<string, string>());   // Read pictures per version: what the person set, or what the version opened with; later reports of the host never overwrite it
    const [deleting, setDeleting] = useState<string | null>(null);
    const [remembered, setRemembered] = useState<RememberedModelRecord | null>(() => {
        try { return loadLastLoadedModel(); } catch { return null; }
    });
    const [resumeDismissed, setResumeDismissed] = useState(false);
    const [dragOver, setDragOver] = useState(false);
    const [dropHint, setDropHint] = useState('');
    const dragDepth = useRef(0);
    const families = nativeCatalogModels(native?.catalog?.families ?? [], native?.installed?.models);
    const selectedFamily = families.find(f => f.family === family || f.sizes.some(size => size.sourceFamily === family)) ?? families[0], selectedSize = selectedFamily?.sizes.find(s => s.id === size) ?? selectedFamily?.sizes[0];
    const isHy4Selected = selectedFamily?.family === HY4_FAMILY || selectedFamily?.family === INKLING_FAMILY;
    const installed = (native?.installed?.models ?? []).find(m => m.model === selectedSize?.id), listPending = installedListPending(native);
    // The sizes this model offers for the conversation context; it opens at 128K (or its largest size when that is smaller).
    const contextList = native?.catalog?.contexts ?? [8192, 32768, 65536, 131072, 262144];
    // The model that is running is shown as running, with Unload: not offered for loading again.
    const downloaded = native?.installed?.models ?? [], allSizes = families.flatMap(f => f.sizes);
    // A DeepSeek model of an earlier Strata (Control: no longer run): one line with where its files are, nothing to load or delete here.
    const retiredModels = downloaded.filter(m => m.retired);
    // This computer for the fit figures: the biggest usable graphics card, or the ones chosen under Expert settings.
    const engineVendor = native?.hardware?.engine_vendor ?? null, roleCards: RoleCard[] = roleRows(native?.hardware?.gpus as RoleCard[] | undefined, engineVendor);
    const pcGpus = (native?.hardware?.gpus ?? []).filter(g => g && g.usable !== false), pcGpu = [...pcGpus].sort((x, y) => (Number.isFinite(y.vram_gb) ? y.vram_gb : 0) - (Number.isFinite(x.vram_gb) ? x.vram_gb : 0))[0] ?? null;
    const pcRam = (Number.isFinite(native?.hardware?.ram_gb) && native!.hardware!.ram_gb! > 0 ? native!.hardware!.ram_gb! : null) || (Number.isFinite(hardware?.memory?.totalGb) && hardware!.memory!.totalGb > 0 ? hardware!.memory!.totalGb : null), pcVram = Number.isFinite(pcGpu?.vram_gb) && pcGpu!.vram_gb > 0 ? pcGpu!.vram_gb : 0;
    // What the models that stay loaded (Run multiple models) already take: the fit figures are for what is left.
    const sizeOf = (id: string) => allSizes.find(s => s.id === id);
    const keptModels = expert && multiple ? (native?.instances ?? []).filter(i => i.status !== 'error' && i.model !== selectedSize?.id) : [];
    const keptUse = keptModels.map(i => { const ig = Array.isArray(i.gpus) ? i.gpus : []; const s = sizeOf(i.model); const card = pcGpus.find(g => g.index === ig[0]); const f = s && pcRam ? fitOn(s, { ram_gb: pcRam, vram_gb: Number.isFinite(card?.vram_gb) ? card!.vram_gb : pcVram }) : null; return { gpus: ig, ram: Number.isFinite(f?.ramUseGb) ? f!.ramUseGb : 0, vram: Number.isFinite(f?.vramUseGb) ? f!.vramUseGb : 0 }; });
    const keptRam = keptUse.reduce((n, u) => n + (Number.isFinite(u.ram) ? u.ram : 0), 0);
    const keptVramOn = (cards: number[]) => keptUse.filter(u => u.gpus.some(g => cards.includes(g))).reduce((n, u) => n + (Number.isFinite(u.vram) ? u.vram : 0), 0);
    // The models that are loaded now, with what each takes of graphics memory, RAM and SSD (the app's estimate from the same rule the fit uses: the engine does not report this split).
    const loadedModels = (native?.instances ?? []).filter(i => i.status === 'ready' || i.status === 'loading').flatMap(i => { const s = sizeOf(i.model); if (!s || !pcRam) return []; const ig = Array.isArray(i.gpus) ? i.gpus : []; const card = pcGpus.find(g => g.index === ig[0]); const baseLabel = i.label ?? ''; const label = baseLabel.toLowerCase().includes(s.model.toLowerCase()) ? baseLabel : `${baseLabel} · ${s.model}`; return [{ id: i.model, label, fit: fitOn(s, { ram_gb: pcRam, vram_gb: cardRoomGb([card ?? pcGpu].filter(c => !!c)) }, true, { context: i.context ?? context, kv }) }]; });
    // The versions that are really on this computer: a config whose files are all there (every part of a model in parts).
    const readyIds = useMemo(() => new Set(downloaded.filter(m => m.ready).map(m => m.model)), [downloaded]);
    // What a running job works on, by its name in the list: "Qwen3.8-Flash-Next · Gyro · Smallest".
    const jobLabel = (j: NativeJob) => { const v = allSizes.find(s => s.id === j.model || (s.model === j.model && (!j.family || s.sourceFamily === j.family))); const f = v && families.find(x => x.sizes.includes(v)); return v ? [f?.title, catalogVersionLabel(v)].filter(Boolean).join(' · ') : ''; };
    const loadedSelected = (native?.instances ?? []).find(i => i.model === selectedSize?.id && i.status === 'ready');
    const loadedCommit = commitWarning(loadedSelected?.metrics?.engine);   // #1607: the engine says the Windows commit limit is close
    // What the running model was really started with is what the page shows: after Load the highlight must still be the profile that was applied.
    useEffect(() => { if (loadedSelected?.resourceProfile)
        setResourceProfile(loadedSelected.resourceProfile); }, [loadedSelected?.id, loadedSelected?.resourceProfile]);
    useEffect(() => {
        if (!loadedSelected) return;
        try {
            const saved = saveLastLoadedModel({
                path: loadedSelected.model,
                name: loadedSelected.label,
                plePath: null,
                format: 'native',
                loadedAt: new Date().toISOString(),
            });
            if (saved) setRemembered(saved);
        } catch { /* ignore storage errors */ }
    }, [loadedSelected?.id, loadedSelected?.model, loadedSelected?.label]);
    // After a tuning, Expert mode shows the values the tuning set (the active preset's), not the ones the model was prepared with.
    const [tunedNow, setTunedNow] = useState<{ name: string; fields: ReturnType<typeof tunedFields> } | null>(null);
    useEffect(() => {
        if (!selectedSize || !installed?.ready || isHy4Selected) { setTunedNow(null); return; }
        let alive = true;
        tuneEffective(selectedSize.id, resourceProfile, selectedSize.images ? vision : 'no').then(t => { if (alive) setTunedNow(t.applied && t.preset ? { name: t.preset.name, fields: tunedFields(t.changed) } : null); }).catch(() => { if (alive) setTunedNow(null); });
        return () => { alive = false; };
    }, [selectedSize?.id, installed?.ready, resourceProfile, vision, (native?.jobs ?? []).filter(j => j.state === 'done').length]);
    useEffect(() => { if (tunedNow?.fields.kv) setKv(tunedNow.fields.kv as typeof kv); if (tunedNow?.fields.lowRam) setLowRam(tunedNow.fields.lowRam as typeof lowRam); }, [tunedNow]);
    const active = native?.jobs.find(j => j.state === 'running');
    // Catalog groups share quantization names. A remembered job must still belong
    // to the selected version; another family's failure stays in diagnostics.
    const selectedJob = (j: NativeJob) => !!selectedSize && (j.model === selectedSize.id ||
        (j.model === selectedSize.model && j.family === selectedSize.sourceFamily));
    const job = native?.jobs.find(j => j.id === jobId && selectedJob(j)) ??
        native?.jobs.filter(j => ['load', 'install'].includes(j.kind) && selectedJob(j)).at(-1);
    // This model can read pictures but the installed engine has no picture reader: pictures run off for now, nothing is saved, and the row says nothing wordy.
    // While a job runs the host is busy and its picture-reader probe can drop out for a moment: the checkbox then keeps what it showed, so the person's choice never flickers.
    const noReaderNow = !!selectedSize?.imagesCapable && !selectedSize.images, noReaderSeen = useRef({ id: '', value: false });
    noReaderSeen.current = steadyNoReader(noReaderNow, !!active, noReaderSeen.current, selectedSize?.id ?? '');
    const noReader = noReaderSeen.current.value;
    // Graphics cards (strata_control/gpu_fit.py: the one rule of the app, the Terminal and setup): the recommended option is pre-selected, the person may pick another
    // A card a loaded model already uses (a second model on it usually does not fit): said on its row, and not the pre-selected one while another is free.
    const usedBy = (cards: number[]) => (native?.instances ?? []).filter(i => i.status !== 'error' && i.model !== selectedSize?.id && (i.gpus ?? []).some(g => cards.includes(g))).map(i => i.label);
    // Main / Helper / Off per card (src/lib/gpu-roles.ts, strata_control/gpu_roles.py): the recommendation until the person changes a role; a loaded model shows what it was started with.
    // With Run multiple models, a card another loaded model already uses starts Off for this one (while a free card exists).
    const busy = (i: number) => expert && multiple && usedBy([i]).length > 0, freeCards = roleCards.filter(c => !busy(c.index));
    const selectedMemoryGb = selectedSize ? memoryNeeded(selectedSize) || null : null;
    const recOpts = { modelMemoryGb: selectedMemoryGb };
    const recommended = freeCards.length && freeCards.length < roleCards.length ? { ...recommendRoles(freeCards, engineVendor, recOpts), roles: { ...Object.fromEntries(roleCards.map(c => [c.index, 'off'])), ...recommendRoles(freeCards, engineVendor, recOpts).roles } as Roles } : recommendRoles(roleCards, engineVendor, recOpts);
    const loadedRoles = loadedSelected && roleCards.length > 1 ? fromLegacy(loadedSelected.gpus, roleCards, 'as_given') : null;
    // #6117: the cards the model was last started with (its run config's gpu_roles) are what a Load keeps while the page asks for the recommendation, so the box shows
    // them: it said "Recommended" and the Load ran on one card. Back to recommended, and a pick equal to the recommendation, are then sent as a choice that replaces them.
    const saved = savedSelection(installed?.gpuRoles, roleCards, installed?.gpu, installed?.gpuOrder, installed?.gpuNone);
    const savedRoles = saved?.roles;
    const savedConflict = !!saved?.conflict && !roles && (!loadedRoles || sameRoles(loadedRoles, saved.roles));
    const savedDiffers = !!saved?.conflict || (!!savedRoles && !sameRoles(savedRoles, recommended.roles));
    const effectiveRoles: Roles = roleCards.length > 1 ? (roles ? normalizeRoles(roles, roleCards) : loadedRoles ?? savedRoles ?? recommended.roles) : recommended.roles;
    const customRoles = !sameRoles(effectiveRoles, recommended.roles);
    const changeRoles = (next: Roles) => setRoles(sameRoles(next, recommended.roles) && !savedDiffers ? null : next);
    const backToRecommended = () => setRoles(savedDiffers ? recommended.roles : null);
    const cardsGpus: number[] = roleCards.length > 1 ? roleOrder(effectiveRoles, roleCards) : [];
    const chosenCards = cardsGpus;
    const roleVram = roleCards.length > 1 ? vramOn(effectiveRoles, roleCards) : pcVram;
    const fitHardware = { ram_gb: pcRam ? Math.max(0, pcRam - keptRam) : pcRam, vram_gb: Math.max(0, (Number.isFinite(roleVram) ? roleVram : 0) - keptVramOn(chosenCards)) };
    // The fit label's own figures (strata_control/fit_label.py): a unified-memory chip counts only its carve-out beside the RAM (lib/native-fit.ts cardRoomGb).
    const labelHardware = { ram_gb: fitHardware.ram_gb, vram_gb: roleCards.length > 1 ? fitHardware.vram_gb : Math.max(0, cardRoomGb(pcGpu ? [pcGpu] : []) - keptVramOn(chosenCards)) };
    // How the chosen version sits on this computer (the same rule as the version list): the page says a word only for "may run slower".
    const fitState = selectedSize ? versionFit(selectedSize, labelHardware, { context, kv }) : 'unknown';
    // A layer split written for another number of cards no longer fits: back to automatic.
    useEffect(() => { if (cardsGpus.length <= 1 && split !== 'auto') setSplit('auto'); }, [cardsGpus.length]);
    // Drafting (which drafter guesses ahead): a choice exists only for Qwen3.8-Flash-Next (the qwen and gyro families) on a computer whose engine can run DFlash2; every other model has no dropdown.
    const draftingChoices = selectedSize ? draftingOptions(selectedSize.sourceFamily ?? selectedFamily?.family, native?.capabilities?.dflash2) : null;
    // Control's plan says the all-cards split engine takes an Auto start on this computer (it runs the MTP draft layer); it needs two or more cards, so one card chosen in the roles is not it.
    const splitCards = native?.capabilities?.dflash2Split === true && cardsGpus.length !== 1;
    // The drafter this run loads (one per run): the fit and the plan use its graphics memory (DFlash2 0.89 GB, MTP 1.08 GB).
    const nowDrafter = draftingChoices ? resolveDrafter(drafting, selectedSize?.sourceFamily ?? selectedFamily?.family, native?.capabilities?.dflash2, splitCards) : 'mtp';
    // DFlash2 with the converted pack (the selector as Q4_0 rows) takes 175 MiB less graphics memory: the fit says the true number (Control's `selq4`, strata_control/drafting.py vram_gb).
    const fitDrafter = nowDrafter === 'dflash2' && native?.capabilities?.dflash2Selq4 === true ? 'dflash2_selq4' : nowDrafter;
    const draftingWords: Record<string, string> = { auto: 'Auto (recommended)', mtp: 'MTP', dflash2: 'DFlash2', off: 'Off' };
    const values = useMemo(() => ({ family: selectedSize?.sourceFamily, model: selectedSize?.model, context, vision: selectedSize?.images ? vision : 'no', kv, low_ram: lowRam, resourceProfile, ...(cardsGpus.length > 1 ? { gpus: cardsGpus.join(',') } : cardsGpus.length === 1 ? { gpu: cardsGpus[0] } : {}), ...(roleCards.length > 1 && roles && (customRoles || savedDiffers) ? { gpuRoles: effectiveRoles } : {}), loadAfter: true, multiple: expert && multiple }), [selectedSize?.sourceFamily, selectedSize?.model, context, vision, kv, lowRam, resourceProfile, cardsGpus.join(','), roles, customRoles, savedDiffers, expert, multiple]);
    const downloadValues = { ...values, ...(draftingChoices ? { drafting } : {}), vision: selectedSize?.images && vision !== 'no' ? 'yes' : 'no', loadVision: selectedSize?.images ? vision : 'no', ...(noReader ? { visionUnavailable: true } : {}), ...(contextPicked ? { contextChosen: true } : {}) };
    useEffect(() => { if (!native?.catalog || family)
        return; const current = native.instances.find(i => i.id === native.defaultId); const rec = native.catalog.recommendation ?? { family: null, model: null }; const loadedFamily = families.find(f => f.sizes.some(s => s.id === current?.model)); const have = new Set((native.installed?.models ?? []).filter(m => m.ready).map(m => m.model)); const installedFamily = families.find(f => f.sizes.some(s => have.has(s.id))); const diskFamily = families.find(f => f.sizes.some(s => s.files_on_disk)); const f = loadedFamily ?? installedFamily ?? diskFamily ?? families.find(f => f.family === rec.family || f.sizes.some(s => s.sourceFamily === rec.family)) ?? families[0]; if (f) {
        setFamily(f.family);
        const first = f.sizes.find(s => s.id === current?.model) ?? f.sizes.find(s => have.has(s.id)) ?? f.sizes.find(s => s.files_on_disk) ?? f.sizes.find(s => s.model === rec.model) ?? f.sizes[0];
        setSize(first?.id ?? '');
        // 128K for every configuration (the engine's own recommendation is not what the app opens with).
        setContext(defaultContext(native.catalog.contexts));
    } }, [native?.catalog]);
    // The version that is selected: a model already on this PC shows the settings it was prepared with (so loading it never asks to download);
    // a model that is not yet downloaded starts with Read pictures ON (owner rule: pictures on by default). This runs when the SELECTION or the
    // installed settings change, not when the page opens again: coming back from another tab keeps what was chosen.
    useEffect(() => {
        if (presetPending.current) {
            presetPending.current = false;
            return;
        }
        if (!selectedSize)
            return;
        const sig = installed ? ['have', installed.model, installed.ready, installed.context, installed.contextChosen, installed.kv, installed.lowRamMode, installed.drafting, installed.resourceProfile].join('|') : `new|${selectedSize.id}`;
        if (sig === appliedSig)
            return;
        setAppliedSig(sig);
        if (installed) {
            // The context it was prepared with when someone chose it; a model that holds the old default (32K) without the marker opens at the new default.
            if (installed.context)
                setContext(openingContext(installed.context, contextList, installed.contextChosen === true));
            // Off only when the person turned it off (a saved choice on a model that has the picture files); a model prepared without them (images 'off', or an old "off" saved while the engine had no reader) starts with it ON.
            // The first time this version is seen as installed it opens from its saved settings; from then on that value is the person's (a host report that changes while a job runs never changes it).
            const known = visionPicks.current.get(selectedSize.id), value = shownVision(known, installed);
            if (known === undefined)
                visionPicks.current.set(selectedSize.id, value);
            setVision(value);
            setKv(installed.kv ?? 'int8');
            setLowRam(installed.lowRamMode ?? 'auto');
            setDrafting(installed.drafting ?? 'auto');
            // A model never tuned has no saved choice: keep the page's own (Leave room for my work) rather than flipping to Full performance.
            if (installed.resourceProfile && !loadedSelected?.resourceProfile)
                setResourceProfile(installed.resourceProfile);
        }
        else {
            setDrafting('auto');    // a model that is not installed has no saved choice: Auto (the page never carries the last model's Drafting over to another one)
            setVision(shownVision(visionPicks.current.get(selectedSize.id), undefined));
            if (!contextPicked)    // a context the person picked stays; otherwise 128K
                setContext(defaultContext(contextList));
        }
    }, [selectedSize?.id, installed?.model, installed?.ready, installed?.context, installed?.contextChosen, installed?.kv, installed?.lowRamMode, installed?.drafting, installed?.resourceProfile]);    // drafting too: the saved choice that arrives after the page opened (an app restart) is the one shown, not Auto (0.2.15 release test)
    const pickVision = (next: string) => { if (selectedSize) visionPicks.current.set(selectedSize.id, next); setVision(next); };
    useEffect(() => { if (jobId && job?.state === 'done' && job.id !== toastedJob && (job.kind === 'load' || job.kind === 'install')) {
        setToastedJob(job.id);
        selectRemoteModel(null);
        pushToast('success', 'Model ready', 'Start a new chat when you’re ready.');
    } }, [job?.state]);
    // The picture files came without a load: a model that is loaded right now still runs without pictures until it is loaded again.
    useEffect(() => { if (jobId && job?.state === 'done' && job.id !== toastedJob && job.kind === 'pictures') {
        setToastedJob(job.id);
        pushToast('success', 'Picture files ready', loadedSelected && !loadedSelected.vision ? 'Load the model again to read pictures.' : 'Picture reading is ready.');
    } }, [job?.state]);
    async function perform(action: () => Promise<unknown>) { setPending(true); setError(''); try {
        await action();
    }
    catch (e) {
        if (mounted.current) setError(loadFailureText(e));
    }
    finally {
        if (mounted.current) setPending(false);
    } }
    /* Load model: no pop-up. The press itself is the yes. The plan is read first (Control checks the free disk space); a disk that is too small is said
       here, in the page, and nothing starts. Otherwise the download or the apply-and-load starts at once, with its size and notes in the page. */
    // The model is on this computer and only its picture files are missing: the Load fetches those files itself (about 0.9 GB, once) and goes on; it does not run the installer again.
    const picturesByLoad = fetchesPictures(selectedSize, native?.packaged);
    async function load() { if (!selectedSize)
        return; setPlan(null); setDrafterGb(null); await perform(async () => { if (installed && loadsAsIs(installed, { context, vision, kv, lowRam, imagesOffered: !!selectedSize?.images, picturesByLoad, tunedKv: tunedNow?.fields.kv, tunedLowRam: tunedNow?.fields.lowRam })) {
        const result = await nativeAction<NativeJob>('operations', { kind: 'load', args: { model: selectedSize.id, resourceProfile, vision: selectedSize?.images ? vision : 'no', ...(noReader ? { visionUnavailable: true } : {}), ...(contextPicked && !installed.contextChosen ? { contextChosen: true } : {}), multiple: expert && multiple, ...(draftingChoices ? { values: { drafting } } : {}), ...(roleCards.length > 1 ? (roles && (customRoles || savedDiffers) ? { gpuRoles: effectiveRoles, ...(!isHy4Selected ? { layerSplit: expert && cardsGpus.length > 1 ? split : 'auto' } : {}) } : cardsGpus.length ? { gpus: cardsGpus, gpusFromRecommendation: true, ...(!isHy4Selected ? { layerSplit: expert && cardsGpus.length > 1 ? split : 'auto' } : {}) } : {}) : {}) } });
        if (mounted.current && result?.id) setJobId(result.id);
    }
    else {
        const planned = await api.post<Record<string, any>>('/api/native/plan', downloadValues);
        if (!mounted.current) return;
        if (planned?.plan?.disk_short) {
            setPlan(planned);
            return;
        }
        const dGb = Number(planned?.drafting?.gb);
        setDrafterGb(planned?.drafting?.needed && Number.isFinite(dGb) && dGb > 0 ? dGb : null);
        const result = await nativeAction<NativeJob>('operations', { kind: 'install', args: downloadValues });
        if (mounted.current && result?.id) setJobId(result.id);
    } }); }
    /* Unload / Use in chat: a refusal (a chat is still using the model) is said here, beside the button, not far below the page. */
    async function loadedAction(path: string) { setLoadedError(''); setPending(true); try {
        await nativeAction(path);
    }
    catch (e) {
        if (mounted.current) setLoadedError(loadFailureText(e));
    }
    finally {
        if (mounted.current) setPending(false);
    } }
    // The drafter note belongs to the download that is running; the not-enough-disk message belongs to the version it was said for.
    useEffect(() => { if (!active) setDrafterGb(null); }, [!!active]);
    useEffect(() => { setPlan(null); }, [selectedSize?.id]);
    const isRememberedLoaded = !!remembered && (native?.instances ?? []).some(
        i => (i.status === 'ready' || i.status === 'loading') && (i.model === remembered.path || (!!remembered.name && i.label === remembered.name))
    );
    const showResumeBanner = !!remembered && !resumeDismissed && !isRememberedLoaded;
    function openLocalModelPath(modelPath: string) {
        const clean = modelPath.trim();
        if (!clean) return;
        window.location.hash = `#/models/local?path=${encodeURIComponent(clean)}`;
        (onImport ?? onOtherModels)();
    }
    async function resumeLastModel() {
        if (!remembered) return;
        const exactInstalled = downloaded.find(m => m.ready && !m.retired && (m.model === remembered.path || m.config === remembered.path))
            ?? (remembered.name ? downloaded.find(m => m.ready && !m.retired && (m.display_name === remembered.name || m.model_name === remembered.name)) : undefined);
        if (exactInstalled) {
            const v = allSizes.find(x => x.id === exactInstalled.model);
            const fam = v ? families.find(x => x.sizes.includes(v)) : undefined;
            if (fam) setFamily(fam.family);
            if (v) setSize(v.id);
            setError('');
            setLoadedError('');
            await perform(async () => {
                const result = await nativeAction<NativeJob>('operations', {
                    kind: 'load',
                    args: {
                        model: exactInstalled.model,
                        resourceProfile: exactInstalled.resourceProfile ?? resourceProfile,
                        vision: exactInstalled.visionEnabled ? (exactInstalled.visionDevice ?? 'yes') : 'no',
                        multiple: expert && multiple,
                    },
                });
                if (mounted.current && result?.id) setJobId(result.id);
            });
            return;
        }
        if (isLocalModelFilePath(remembered.path)) {
            openLocalModelPath(remembered.path);
            return;
        }
        const catalogMatch = allSizes.find(x => x.id === remembered.path || x.model === remembered.path);
        if (catalogMatch) {
            const fam = families.find(x => x.sizes.includes(catalogMatch));
            if (fam) setFamily(fam.family);
            setSize(catalogMatch.id);
            return;
        }
        (onImport ?? onOtherModels)();
    }
    function dismissRemembered() {
        setResumeDismissed(true);
        setRemembered(null);
        try { clearLastLoadedModel(); } catch { /* ignore storage errors */ }
    }
    const hasDragFiles = (e: DragEvent<HTMLDivElement>) => Array.from(e.dataTransfer?.types ?? []).some(t => t === 'Files' || t === 'text/uri-list');
    function handleDragEnter(e: DragEvent<HTMLDivElement>) {
        if (!hasDragFiles(e)) return;
        e.preventDefault();
        dragDepth.current += 1;
        setDragOver(true);
    }
    function handleDragOver(e: DragEvent<HTMLDivElement>) {
        if (!hasDragFiles(e)) return;
        e.preventDefault();
        e.dataTransfer.dropEffect = 'copy';
        if (!dragOver) setDragOver(true);
    }
    function handleDragLeave(e: DragEvent<HTMLDivElement>) {
        if (!hasDragFiles(e)) return;
        dragDepth.current = Math.max(0, dragDepth.current - 1);
        if (dragDepth.current === 0) setDragOver(false);
    }
    function handleDrop(e: DragEvent<HTMLDivElement>) {
        if (!hasDragFiles(e)) return;
        e.preventDefault();
        e.stopPropagation();
        dragDepth.current = 0;
        setDragOver(false);
        const dropped = extractDroppedLocalModel(e.dataTransfer);
        if (dropped.path) {
            setDropHint('');
            openLocalModelPath(dropped.path);
        } else if (dropped.strippedName) {
            setDropHint(tr('Your browser hid the full path for "{0}". Use Browse local file to load it.', [dropped.strippedName]));
        } else if (dropped.sawFiles) {
            setDropHint(tr('Drop a local .gguf, .strata, or .mix model file, or use Browse local file.'));
        }
    }
    return <Screen plainHeader title={tr("Models")} actions={<Btn icon="sliders" aria-pressed={expert} aria-expanded={expert} aria-controls="native-expert-settings" onClick={() => { setExpert(v => !v); setMultiple(false); }}>{tr(expert ? 'Close expert mode' : 'Expert mode')}</Btn>}>
  <div className="native-model-layout native-model-layout--fit" style={{ position: 'relative' }} data-dropping={dragOver || undefined} onDragEnter={handleDragEnter} onDragOver={handleDragOver} onDragLeave={handleDragLeave} onDrop={handleDrop}>
   <div className="stack">
    {showResumeBanner && remembered ? <section className="st-card native-resume-banner" role="region" aria-label={tr("Resume last model")} style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap', padding: '10px 14px' }}>
     <span style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
      <Icon name="clock" size={16}/>
      <span style={{ minWidth: 0 }}>
       <strong className="small">{tr("Resume last model")}</strong>{' '}
       <span className="small muted">{remembered.name || remembered.path}</span>
      </span>
     </span>
     <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
      <Btn size="sm" variant="primary" icon="play" disabled={pending || listPending || !!active || (!native?.available && !isLocalModelFilePath(remembered.path))} onClick={() => void resumeLastModel()}>{tr("Resume")}</Btn>
      <Btn size="sm" variant="ghost" onClick={dismissRemembered}>{tr("Dismiss")}</Btn>
     </span>
    </section> : null}
    {dropHint ? <section className="st-card native-drop-hint" role="status" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap', padding: '8px 14px' }}>
     <span className="small muted" style={{ display: 'flex', alignItems: 'center', gap: 8 }}><Icon name="info" size={15}/>{dropHint}</span>
     <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
      <Btn size="sm" variant="secondary" icon="folder" onClick={() => { setDropHint(''); (onImport ?? onOtherModels)(); }}>{tr("Browse local file")}</Btn>
      <Btn size="sm" variant="ghost" onClick={() => setDropHint('')}>{tr("Dismiss")}</Btn>
     </span>
    </section> : null}
    {tr(retiredModels.length ? <section className="st-card native-retired" role="status">{retiredModels.map(m => <p key={m.model} className="small"><strong>{m.model_name ?? m.model}</strong> <span className="muted">{m.retired?.line}</span></p>)}</section> : null)}
    {tr(native && native.instances.length > 0 && expert ? <section className="st-card native-running"><h2 className="h4">{tr(native.instances.length === 1 ? 'Loaded model' : 'Loaded models')}</h2>{tr(native.instances.map(i => <div key={i.id}><span><strong>{tr(i.label)}</strong><small>{tr((i.gpus ?? []).length ? i.gpus.map((g, n) => `GPU ${g + 1}${i.gpus.length > 1 && n === i.gpus.length - 1 ? ' (Main)' : ''}`).join(' + ') : 'Automatic GPU')} · {tr(i.status === 'ready' ? i.phase : i.status)}{tr(native.defaultId === i.id ? ' · Chat default' : '')}</small>{tr(i.error ? <small className="inline-error" role="alert">{tr(plainFailureText(i.error).message)}</small> : null)}</span>{tr(expert && multiple && native.defaultId !== i.id ? <Btn size="sm" variant="ghost" onClick={() => void loadedAction(`instances/${i.id}/default`)}>{tr("Use in chat")}</Btn> : null)}<Btn size="sm" disabled={pending || !!active} onClick={() => void loadedAction(`instances/${i.id}/unload`)}>{tr("Unload")}</Btn></div>))}{tr(loadedError ? <ErrorNotice message={loadedError} next={tr("Stop or answer the chat that is still using this model, then try again.")} onDismiss={() => setLoadedError('')}/> : null)}</section> : null)}
    <section className="st-card native-choice">{tr(families.length ? <div className="native-family-block"><div className="native-choice__head"><span className="native-choice__label">{tr("Model")}</span></div><FamilySwitch families={families} selected={selectedFamily?.family} onPick={f => { setFamily(f.family); setSize((f.sizes.find(s => native?.installed?.models.some(m => m.model === s.id && m.ready)) ?? f.sizes.find(s => s.files_on_disk) ?? f.sizes[0])?.id ?? ''); setVision('yes'); setError(''); setLoadedError(''); }}/></div> : null)}{tr(selectedFamily && (!selectedSize || selectedSize.needsNewerEngine) ? <><h2 className="h3">{tr("This model needs a newer engine.")}</h2><p className="small muted">{tr("Update your engine or import a local GGUF for this model.")}</p><Btn onClick={() => { setSettingsSection('About'); go('settings'); }}>{tr("Update engine")}</Btn><Btn variant="ghost" onClick={onImport ?? onOtherModels}>{tr("Use a local GGUF\u2026")}</Btn></> : null)}{tr(!selectedFamily && !listPending ? <><h2 className="h3">{tr("Set up Strata")}</h2><p className="small muted">{tr("Connect your local installation to choose an optimized model.")}</p><Btn variant="primary" onClick={onConnectEngine ?? (() => { setSettingsSection('About'); go('settings'); })}>{tr("Connect engine")}</Btn>{tr(native?.error ? <p className="small inline-error" role="alert">{tr(plainFailureText(native.error).message)}</p> : null)}<Btn variant="ghost" onClick={onOtherModels}>{tr("Other local models")}</Btn></> : null)}
     {tr(selectedSize ? <>
      <div className="native-choice__head"><span className="native-choice__label">{tr("Version")}</span><span className="native-choice__tools">{expert ? <NativePresets values={values} onApply={v => { const f = families.find(f => f.family === v.family || f.sizes.some(s => s.sourceFamily === v.family)); if (!f)
        return; presetPending.current = true; setFamily(f.family); setSize(f.sizes.find(s => s.model === v.model && (s.sourceFamily === v.family || f.family === v.family))?.id ?? ''); setContext(v.context ?? 32768); setVision(v.vision ?? 'no'); setKv(v.kv ?? 'int8'); setLowRam(v.low_ram ?? 'auto'); }}/> : null}<Btn icon="models" size="sm" variant="ghost" onClick={() => setManage(true)}>{tr("Manage models")}</Btn></span></div>
      <div className="native-version"><VersionPicker pick={native?.catalog?.recommendation} versions={selectedFamily?.sizes ?? []} details={expert} selectedId={selectedSize.id} hardware={labelHardware} cache={{ context, kv, drafter: fitDrafter }} downloaded={readyIds} onSelect={id => { const f = families.find(f => f.sizes.some(s => s.id === id)); if (f) { setFamily(f.family); setSize(id); setError(''); setLoadedError(''); } }} onOwnGguf={() => (onImport ?? onOtherModels)()}/></div>
      {tr(fitState === 'ssd' ? <p className="small muted native-spill-note"><Icon name="disk" size={16}/>{tr("may run slower")}</p> : null)}
      <div className="native-choice__row">
       <div className="native-choice__col"><span className="native-choice__label">{tr("Conversation context")}</span><Slider value={context} steps={contextChoices(contextList, context)} formatValue={n => n % 1024 === 0 ? `${n / 1024}K` : `${n.toLocaleString()} tokens`} ariaLabel="Conversation context" onChange={n => { if (Number.isFinite(n) && n > 0) { setContextPicked(true); setContext(n); } }}/></div>
       {tr(draftingChoices ? <div className="native-choice__col"><span className="native-choice__label">{tr("Drafting")}</span><Select ariaLabel={tr("Drafting")} value={drafting} disabled={!!active} options={draftingChoices.map(v => ({ value: v, label: tr(draftingWords[v]) }))} onChange={v => setDrafting(String(v))}/></div> : null)}
       {tr(!isHy4Selected ? <div className="native-choice__col"><span className="native-choice__label">{tr("Computer use")}</span><div className="native-resource-choice"><button aria-pressed={resourceProfile === 'work'} data-selected={resourceProfile === 'work'} onClick={() => setResourceProfile('work')}><Icon name="computer" size={20}/><span><strong>{tr("Leave room for my work")}</strong><small>{tr("Keeps 5-8 GB of memory free for other programs.")}</small></span>{tr(resourceProfile === 'work' ? <Icon name="check" size={15}/> : null)}</button><button aria-pressed={resourceProfile === 'performance'} data-selected={resourceProfile === 'performance'} onClick={() => setResourceProfile('performance')}><Icon name="bolt" size={20}/><span><strong>{tr("Full performance")}</strong><small>{tr("Give Strata priority")}</small></span>{tr(resourceProfile === 'performance' ? <Icon name="check" size={15}/> : null)}</button></div></div> : null)}
      </div>
      {tr(contextIsTight(fitHardware.vram_gb, context, kv, selectedSize?.context_fit) ? <p className="small muted native-spill-note"><Icon name="warning" size={16}/>{tr("This much context takes about {0} GB of graphics memory and leaves little room for the model on this card. Strata will try it; if it does not start, choose a shorter context.", [(() => { const g = contextCacheGb(context, kv, selectedSize?.context_fit); return (Number.isFinite(g) ? g : 0).toFixed(1); })()])}</p> : null)}
      {tr(loadedSelected?.metrics?.engine?.drafting_note ? <p className="small muted native-spill-note">{tr(String(loadedSelected.metrics.engine.drafting_note))}</p> : null)}
      {tr(loadedCommit ? <div className="native-commit-note" role="status"><p className="small"><Icon name="warning" size={16}/>{tr("Windows is close to its memory limit (memory plus page file). Strata may stop without a message. Make the Windows page file larger, or choose a shorter context.")}</p><p className="small muted">{tr("{0} GB of {1} GB are left.", [loadedCommit.left, loadedCommit.limit])}</p></div> : null)}
      {roleCards.length > 1 ? <GpuRoles cards={roleCards} roles={effectiveRoles} custom={customRoles} savedConflict={savedConflict} recommendedRoles={recommended.roles} vendor={engineVendor} disabled={!!active} onChange={changeRoles} onBack={backToRecommended} memoryGb={selectedSize ? memoryNeeded(selectedSize) || null : null} ramGb={pcRam} spillGb={selectedSize ? fitOn(selectedSize, fitHardware).spillGb : 0} usedBy={i => usedBy([i])}/> : null}
      {tr(roleCards.length > 1 && (native?.hardware?.gpus ?? []).length > roleCards.length ? <p className="small muted native-cards__note">{tr('Not used: {0} (another make of graphics card than this engine drives).', [(native?.hardware?.gpus ?? []).filter(g => !roleCards.some(r => r.index === g.index && r.vendor === g.vendor)).map(g => g?.name || 'GPU').join(', ')])}</p> : null)}
      {tr(selectedSize?.images || noReader ? <><div className="native-image-reading"><label title={noReader ? tr("Needs an engine update") : undefined}><input type="checkbox" checked={!noReader && vision !== 'no'} disabled={noReader || !!active} onChange={e => pickVision(e.target.checked ? 'yes' : 'no')}/><span><strong>{tr("Read pictures")}</strong></span></label>{tr(expert && !isHy4Selected && vision !== 'no' ? <Select ariaLabel={tr("Image encoder device")} value={vision === 'yes' ? 'yes' : vision} options={[{ value: 'yes', label: 'Automatic' }, { value: 'gpu', label: 'GPU' }, { value: 'cpu', label: 'CPU' }]} onChange={pickVision}/> : null)}</div>{tr(vision !== 'no' && !noReader && !active && loadedSelected?.picturesNote ? <p className="small muted native-vision-note" role="status">{tr(loadedSelected.picturesNote)}</p> : null)}</> : null)}
     </> : null)}
     <EngineWarning native={native} family={selectedFamily?.family} onSetup={() => go('setup')}/>
     <EngineUpdateCard native={native} busy={!!active}/>
     <EngineUpdateDialog open={false} onClose={() => {}}/>
     {tr(active ? <NativeProgress job={active} label={jobLabel(active)}/> : null)}
     {tr(active && drafterGb ? <p className="small muted native-spill-note"><Icon name="info" size={16}/>{tr(nowDrafter === 'mtp' ? (splitCards && drafting === 'auto' ? "Auto uses the all-cards split engine with the MTP draft layer: about {0} GB to download, once." : "Choosing MTP downloads its drafter: about {0} GB, once.") : "Choosing DFlash2 downloads its drafter: about {0} GB, once.", [drafterGb])}</p> : null)}
     {tr(job?.state === 'error' ? <ErrorNotice message={loadFailureText(job.error ?? job.summary ?? '')} detail={[loadFailureText(job.error ?? job.summary ?? '') !== (job.error ?? job.summary ?? '') ? (job.error ?? job.summary ?? '') : '', job.details ?? ''].filter(Boolean).join('\n') || undefined} action={tr("Retry")} onRetry={() => void load()}/> : null)}
     {tr(plan?.plan?.disk_short ? <ErrorNotice message={plan.plan.disk_short}/> : null)}
     {tr(error ? <ErrorNotice message={error} onDismiss={() => setError('')}/> : null)}
     {selectedSize && installed?.ready && !isHy4Selected ? <NativeTuneBadge model={selectedSize.id} resourceProfile={resourceProfile} vision={selectedSize.images ? vision : 'no'}/> : null}
     <div className="native-model-actions">{tr(!loadedSelected && !listPending && !installed?.ready && selectedSize?.files_on_disk && !active ? <span className="native-download-size small muted">{(selectedSize.remaining_download_gb ?? 0) > 0 ? tr("Model files on disk · {0} extra download", [sizeGb(selectedSize.remaining_download_gb!)]) : tr("Model files on disk")}</span> : !loadedSelected && !listPending && !installed?.ready && selectedSize?.download_gb && !active ? <span className="native-download-size small muted">{tr("{0} download", [sizeGb(selectedSize.download_gb)])}</span> : null)}{tr(loadedSelected ? <>{tr(!expert ? <Btn disabled={pending || !!active} onClick={() => void perform(() => nativeAction(`instances/${loadedSelected.id}/unload`))}>{tr("Unload")}</Btn> : null)}{tr(onReady ? <Btn variant="primary" onClick={onReady}>{tr("Start chatting")}</Btn> : <span className="native-ready">{tr("Ready")}</span>)}</> : onReady && native?.instances.some(i => i.status === 'ready') ? <Btn variant="primary" onClick={onReady}>{tr("Start chatting")}</Btn> : <>{tr(!isHy4Selected ? <Btn icon="gauge" disabled={listPending || !installed?.ready || !native?.available || !!active || !selectedSize || selectedSize.needsNewerEngine} onClick={() => setTuneOpen(true)}>{tr("Tune model")}</Btn> : null)}<Btn variant="primary" icon="models" disabled={pending || listPending || !native?.available || !!active || !selectedSize || !!selectedSize.needsNewerEngine} onClick={() => void load()}>{selectedSize?.files_on_disk && !installed?.ready && !pending && !listPending ? tr('Set up & load') : tr(pending || listPending ? 'Checking…' : installed?.ready ? 'Load model' : 'Download & load')}</Btn></>)}</div>
    </section>
    {tr(expert && IMAGE_GENERATION_VISIBLE ? <><details className="native-generation"><summary>{tr("Image generation ")}<span className="muted">{tr("Optional")}</span></summary><RunImageModel library={imageLibrary} disabled={pending || !!active} onChange={() => { }}/></details></> : null)}
    {tr(expert ? <section id="native-expert-settings" className="st-card native-execution"><h2 className="h4">{tr("Expert settings")}</h2>{tr(tunedNow ? <p className="small muted native-tuned-note">{tr("Showing the values of your tuning '{0}'.", [tunedNow.name])}</p> : null)}<label className="native-toggle"><span><strong>{tr("Run multiple models")}</strong><small>{tr("Loading another model keeps the others loaded.")}</small></span><button className="st-toggle" role="switch" aria-label={tr("Run multiple models")} aria-checked={multiple} onClick={() => setMultiple(v => !v)}/></label>{tr(cardsGpus.length > 1 && !isHy4Selected ? <label className="native-setting-row"><span><strong>{tr("Layer split")}</strong></span><input className="st-input" value={split} placeholder={tr("auto or 16,32")} {...ime.events} onKeyDown={e => { if (ime.owns(e) || e.nativeEvent.isComposing || e.keyCode === 229 || e.key === 'Process') { if (e.key === 'Enter' || e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); } return; } }} onChange={e => setSplit(e.target.value)}/></label> : null)}{tr(hasKvChoice(selectedFamily?.family) || !isHy4Selected ? <div className="native-field-grid" data-single={!hasKvChoice(selectedFamily?.family) || isHy4Selected || undefined}>{tr(hasKvChoice(selectedFamily?.family) ? <label className="input-field"><span>{tr("Context memory")}</span><Select ariaLabel={tr("Native KV format")} value={kv} options={KV_CHOICES.map(c => ({ value: c.value, label: c.label, title: c.hint }))} onChange={setKv}/>{tr(KV_CHOICES.find(c => c.value === kv)?.hint ? <small className="muted native-kv-hint">{tr(KV_CHOICES.find(c => c.value === kv)!.hint)}</small> : null)}</label> : null)}{tr(!isHy4Selected ? <label className="input-field"><span>{tr("Low-RAM mode")}</span><Select ariaLabel={tr("Native low RAM mode")} value={lowRam} options={['auto', 'resident', 'mmap'].map(v => ({ value: v, label: v === 'auto' ? 'Automatic' : v === 'resident' ? 'Keep experts in RAM' : 'Read experts from disk' }))} onChange={setLowRam}/></label> : null)}</div> : null)}{tr(installed ? <><NativeSettingsFile model={installed.model}/><NativeSettings model={installed.model}/></> : <p className="small muted native-unprepared-note">{tr("More engine parameters become available after preparing this version.")}</p>)}</section> : null)}
   </div>
   <aside className="stack stack--lg"><PcComputer gpuName={pcGpu?.name} ramGb={pcRam} vramGb={pcVram} vramAllGb={pcGpus.reduce((n, g) => n + (Number.isFinite(g.vram_gb) && g.vram_gb > 0 ? g.vram_gb : 0), 0) || undefined} loaded={loadedModels} selectedLoaded={!!selectedSize && loadedModels.some(m => m.id === selectedSize.id)} inUse={keptModels.length ? { ramGb: Math.round(keptRam), vramGb: Math.round(keptVramOn(chosenCards)) } : null} fit={selectedSize ? fitOn(selectedSize, labelHardware, true, { context, kv }) : null}/><section className="st-card"><h2 className="h4">{tr("Model files")}</h2><code className="native-path">{native?.downloadDirectory ?? installed?.dataFolder ?? native?.installed?.data_folder ?? 'Choose an installation'}</code>{tr(dataFolderOfflineNotice(native) ? <p className="small native-offline-note" role="status"><Icon name="warning" size={15}/> {tr(dataFolderOfflineNotice(native)!.message)} {tr(dataFolderOfflineNotice(native)!.next)}</p> : null)}<div className="model-files__actions"><Btn size="sm" variant="secondary" onClick={() => { setSettingsSection('Storage'); go('settings'); }}>{tr("Storage settings")}</Btn><Btn size="sm" variant="secondary" onClick={onOtherModels} className="other-models">{tr("Other local models\u2026")}</Btn></div></section><div className="native-api-link"><Btn size="sm" variant="ghost" icon="link" onClick={() => { setSettingsSection('Models'); go('settings'); }}>{tr("Connect an API model")}</Btn></div></aside>
   {dragOver ? <div className="dropzone native-model-dropzone" aria-hidden="true" style={{ position: 'absolute', inset: 0, zIndex: 20, pointerEvents: 'none', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 8, borderRadius: 12, border: '2px dashed var(--accent, #3b82f6)', background: 'color-mix(in srgb, var(--surface, #111) 88%, transparent)', backdropFilter: 'blur(4px)' }}>
    <Icon name="model-file" size={28}/>
    <strong>{tr("Drop a local model file to load")}</strong>
    <span className="small muted">{tr("Supports .gguf, .strata, and .mix")}</span>
   </div> : null}
  </div>
  
  <NativeDeleteDialog id={deleting} onClose={() => setDeleting(null)}/>
  <Dialog open={manage} className="native-manage-dialog" title={tr("Manage models")} onClose={() => setManage(false)} actions={<><Btn variant="ghost" size="sm" icon="folder" className="native-manage-import" onClick={() => { setManage(false); (onImport ?? onOtherModels)(); }}>{tr("Use local model files (.strata or .gguf)…")}</Btn><Btn variant="primary" onClick={() => setManage(false)}>{tr("Done")}</Btn></>}><div className="native-manage">
   {tr(downloaded.some(m => !m.retired && (m.ready || m.diskGb)) ? <div className="native-manage-list" role="list">{tr(downloaded.filter(m => !m.retired && (m.ready || m.diskGb)).map(m => {
     const v = allSizes.find(x => x.id === m.model);
     const fam = v ? families.find(x => x.sizes.includes(v)) : undefined;
     const loaded = native?.instances.some(i => i.model === m.model && i.status === 'ready');
     const rowTitle = m.custom ? (m.display_name || (v ? versionName(v) : m.model_name ?? m.model)) : (v && fam ? `${fam.title} · ${versionName(v)}` : (m.model_name ?? m.model));
     const subParts = m.custom
       ? [tr('Custom'), fam?.title ?? m.base_model ?? '', Number.isFinite(m.diskGb) && m.diskGb! > 0 ? sizeGb(m.diskGb!) : '']
       : [v ? catalogVersionLabel(v) : '', Number.isFinite(m.diskGb) && m.diskGb! > 0 ? sizeGb(m.diskGb!) : ''];
     const rowSub = subParts.filter(part => part && (!v || part !== versionName(v))).join(' · ');
     const isCurrent = selectedSize?.id === m.model;
     return <div className="native-manage-row" role="listitem" key={m.model} data-selected={isCurrent || undefined}>
     <span className="native-manage-name">
       <span className="native-manage-title"><strong>{rowTitle}</strong><span className={loaded ? 'version-tag version-tag--have' : m.custom ? 'version-tag version-tag--custom' : 'version-tag'}>{tr(loaded ? 'Loaded' : m.custom ? 'Local' : 'Downloaded')}</span></span>
       {rowSub ? <small>{rowSub}</small> : null}
     </span>
     <span className="native-manage-actions"><Btn size="sm" variant="secondary" disabled={!!active || (!v && !m.ready) || (v ? isCurrent : !!loaded)} onClick={() => { if (v) { if (fam) setFamily(fam.family); setSize(v.id); setManage(false); } else if (m.ready) { setManage(false); void perform(async () => { const result = await nativeAction<NativeJob>('operations', { kind: 'load', args: { model: m.model, resourceProfile, vision: 'no' } }); if (mounted.current && result?.id) setJobId(result.id); }); } }}>{tr((v ? isCurrent : loaded) ? 'Selected' : 'Use version')}</Btn><Btn size="sm" variant="danger" disabled={!!active} onClick={() => setDeleting(m.model)}>{tr(m.custom ? "Remove from Strata" : "Delete")}</Btn></span>
    </div>; }))}</div> : <p className="small muted native-manage-empty">{tr("No downloaded models")}</p>)}
  </div></Dialog>
 {selectedSize && !isHy4Selected ? <NativeTune open={tuneOpen} onClose={() => setTuneOpen(false)} model={selectedSize.id} resourceProfile={resourceProfile} vision={selectedSize.images ? vision : 'no'} visionUnavailable={noReader}/> : null}
 </Screen>;
}
/** setup's "5/7: downloading …" as a sentence a person can read. */
/** The listed context sizes, plus the model's own when it is a size set by hand in its run config (the select would show nothing, and a load would silently pick another). */
export function contextChoices(listed: number[], current: number): number[] {
    return Number.isFinite(current) && current > 0 && !listed.includes(current) ? [...listed, current].sort((a, b) => a - b) : listed;
}
function installStepLabel(step?: string): string {
    const n = Number(step?.match(/^(\d+)\//)?.[1]);
    if (!n)
        return step ? 'Getting things ready…' : 'Downloading and preparing model files…';
    return n <= 2 ? 'Checking your computer…' : n <= 4 ? 'Getting things ready…' : n === 5 ? 'Downloading your model…' : n === 6 ? 'Preparing your model for Strata…' : 'Finishing up…';
}
/** The formats of the conversation cache and what each costs, in one line (the memory figures are from docs/DETAILS.md: Q4 half of 8-bit, K8/V4 23% less). */
const KV_CHOICES = [
    { value: 'int8', label: 'INT8', hint: 'INT8 is the standard: good quality and a medium amount of memory.' },
    { value: 'q4_0', label: 'Q4', hint: 'Q4 uses about half the memory of INT8, but is less precise on very long documents.' },
    { value: 'k8v4', label: 'K8 / V4', hint: 'K8 / V4 uses about a quarter less memory than INT8 and is more precise than Q4. Prompts are 2 to 5% slower.' },
];
/**
 * What a running job is doing, and nothing else: one line with the step, one small line with the numbers when there are any, a thin bar, and Stop as a
 * plain word. A soft ring breathes beside the step (transform and opacity only; still under reduced motion). The bar fills with the real percent, or
 * glides while no percent is known.
 */
export function NativeProgress({ job, label }: {
    job: NativeJob;
    label?: string;
}) {
    const download = installProgress(job.result?.install), detailsText = [job.details, job.result?.install?.engine?.details].filter(Boolean).join('\n');
    const eta = useDownloadEta(job.kind === 'install' ? download : undefined, job.id);
    const mounted = useRef(true); useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);
    const [stopping, setStopping] = useState(false), [error, setError] = useState('');
    async function stop() { setStopping(true); setError(''); try {
        await nativeAction(`operations/${job.id}/cancel`);
    }
    catch (e) {
        if (mounted.current) setError(plainFailureText(e instanceof Error ? e.message : String(e)).message);
    }
    finally {
        if (mounted.current) setStopping(false);
    } }
    const running = job.state === 'running', stoppable = ['install', 'load', 'pictures', 'autotune', 'recheck'].includes(job.kind);
    const kindTitle = job.kind === 'install' ? (label ? tr('Preparing {0}', [label]) : 'Preparing your model') : job.kind === 'load' ? 'Loading model' : job.kind === 'pictures' ? 'Downloading the picture files' : job.kind === 'autotune' || job.kind === 'recheck' ? 'Tuning your model' : 'Engine operation';
    const step = job.kind === 'install' ? (job.result?.install?.label ?? (download && /^5\//.test(job.result?.install?.step ?? '') ? stageText(installStage(job.result?.install)) : installStepLabel(job.result?.install?.step))) : job.summary;
    const percent = download && Number.isFinite(download.percent) ? Math.max(0, Math.min(100, Number(download.percent))) : null;
    const numbers = [percent !== null ? `${Math.round(percent)}%` : '', download && Number.isFinite(download.done_gb) && Number.isFinite(download.total_gb) ? `${download.done_gb!.toFixed(1)} / ${download.total_gb!.toFixed(1)} GB` : '', eta].filter(Boolean).join(' · ');
    const words = tr(step || kindTitle);
    return <section className="st-card native-progress" aria-live="off" data-state={job.state}>
        <div className="native-progress__row">
            <span className="native-progress__ring" aria-hidden="true"/>
            <div className="native-progress__text"><p className="native-progress__step" role="status" aria-live="polite">{words}</p>{numbers ? <p className="native-progress__numbers">{numbers}</p> : null}</div>
            {stoppable && running ? <button type="button" className="native-progress__stop" disabled={stopping} onClick={() => void stop()}>{tr(stopping ? 'Stopping…' : 'Stop')}</button> : null}
        </div>
        {running ? <div className="native-progress__bar" role="progressbar" aria-label={words} aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent ?? undefined} data-indeterminate={percent === null || undefined}><i style={percent !== null ? { transform: `scaleX(${percent / 100})` } : undefined}/></div> : null}
        <DownloadParts parts={job.result?.install?.parts}/>
        {detailsText ? <details><summary className="small">{tr("Details")}</summary><pre className="small muted error-detail-text">{detailsText}</pre></details> : null}
        {error ? <ErrorNotice message={error}/> : null}
    </section>;
}
