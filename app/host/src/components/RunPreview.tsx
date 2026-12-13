import { tr } from '../lib/i18n';
import type { Experience } from '../lib/experience';
import { speedText } from '../lib/experience';
import type { RunMemory } from '../lib/run-memory';
import type { Hardware } from '../lib/types';
import { Icon } from './ui';

function safeNum(value: unknown): number {
  return typeof value === 'number' && Number.isFinite(value) ? Math.max(0, value) : 0;
}

function fmtNum(value: unknown, digits = 1): string {
  return safeNum(value).toFixed(digits);
}

export function RunPreview({ experience, memory, hardware, imageEnabled = false }: {
    experience: Experience;
    memory: RunMemory | null;
    hardware: Hardware | null;
    imageEnabled?: boolean;
}) {
    const total = memory ? safeNum(memory.total) : 0;
    const budget = memory ? safeNum(memory.budget) : 0;
    const gpu = memory ? safeNum(memory.gpu) : 0;
    const ram = memory ? safeNum(memory.ram) : 0;
    const ssd = memory ? safeNum(memory.ssd) : 0;
    const spill = !!memory && ssd > 0.05;
    const cannotFit = !!memory && (!memory.cacheFits || (total > budget && !spill));
    const max = memory ? Math.max(1e-6, total, budget) : 1;
    const devices = Array.isArray(memory?.devices) ? memory.devices : [];
    const processors = Array.isArray(hardware?.processors) && hardware.processors.length > 0 ? hardware.processors : null;
    const gpus = Array.isArray(hardware?.gpus) ? hardware.gpus : [];
    const speeds = [
      { label: 'Reading', icon: 'file' as const, value: experience?.reading },
      { label: 'Generating', icon: 'chat' as const, value: experience?.answer },
    ];

    return <aside className="run-preview">
    <section className="run-card run-forecast" aria-label={tr("Expected experience")}>
      <div className="run-card__head"><span><Icon name="gauge" size={20}/><h2>{tr("Expected experience")}</h2></span><span className="run-source">{tr(experience?.source === 'measured' ? 'Measured' : 'Estimated')}</span></div>
      <div className="run-speeds">{speeds.map(item => {
        const hasSpeed = typeof item.value === 'number' && Number.isFinite(item.value) && item.value > 0;
        return <div key={item.label}><span><Icon name={item.icon} size={15}/>{tr(item.label)}</span><strong>{hasSpeed ? speedText(item.value!) : '—'}</strong><small>{tr(hasSpeed ? 'tokens / second' : 'Needs a speed test')}</small></div>;
      })}</div>
      {memory ? <>
        <div className="run-memory__total"><span>{tr(imageEnabled ? 'Chat memory needed' : 'Memory needed')}</span><strong>{fmtNum(total)} <small>{tr("GB")}</small></strong></div>
        <div className="run-memory-bar" role="img" aria-label={tr("Capacity estimate: {0} GB GPU, {1} GB {2}, {3} GB SSD spill{4}", [fmtNum(gpu), fmtNum(ram), memory.unified ? tr('unified memory') : tr('RAM'), fmtNum(ssd), cannotFit ? tr(', context cache does not fit') : tr('')])}>
          {gpu > 0 ? <span data-pool="gpu" style={{ flex: gpu / max }}/> : null}<span data-pool="ram" style={{ flex: ram / max }}/>{spill ? <span data-pool="ssd" style={{ flex: ssd / max }}/> : null}{budget > total ? <span data-pool="free" style={{ flex: (budget - total) / max }}/> : null}{cannotFit ? <span data-pool="over" style={{ flex: Math.max(0, total - budget) / max }}/> : null}
        </div>
        <div className="run-memory-legend">{gpu > 0 ? <span><i data-pool="gpu"/>{tr("GPU ")}<b>{fmtNum(gpu)}{tr(" GB")}</b></span> : null}<span><i data-pool="ram"/>{tr(memory.unified ? 'Unified' : 'RAM')} <b>{fmtNum(ram)}{tr(" GB")}</b></span>{spill ? <span><i data-pool="ssd"/>{tr("SSD ")}<b>{fmtNum(ssd)}{tr(" GB")}</b></span> : null}</div>
        <div className="run-fit-note" data-spill={spill || cannotFit || undefined}><Icon name={spill ? 'disk' : cannotFit ? 'warning' : 'check'} size={17}/><div><strong>{tr(cannotFit ? memory.cacheFits ? 'Model needs more memory' : 'Context cache needs more memory' : spill ? 'SSD spill · slower responses' : 'Fits in memory')}</strong><p>{tr(cannotFit ? memory.cacheFits ? 'This configuration needs more resident memory. Review memory mapping or choose a smaller version.' : 'The context cache and runtime need to fit in RAM or GPU memory.' : spill ? 'This is just a warning that model may run slower due to offloading model to SSD.' : `${Math.max(0, budget - total).toFixed(1)} GB of planned capacity remains.`)}</p></div></div>
        <details className="run-memory-details"><summary>{tr("Memory breakdown ")}<Icon name="chevron" size={14}/></summary><dl><div><dt>{tr("Model weights")}</dt><dd>{fmtNum(memory.weights)}{tr(" GB")}</dd></div><div><dt>{tr("Context cache")}</dt><dd>{fmtNum(memory.context)}{tr(" GB")}</dd></div><div><dt>{tr("Runtime")}</dt><dd>{fmtNum(memory.runtime)}{tr(" GB")}</dd></div><div><dt>{tr("RAM headroom")}</dt><dd>{fmtNum(memory.reserve)}{tr(" GB")}</dd></div>{devices.map((device, i) => <div key={device.name ? `${device.name}-${i}` : i}><dt>{tr(device.name)}</dt><dd>{fmtNum(device.budget)}{tr(" GB budget")}</dd></div>)}</dl><p className="xs muted">{tr("Capacity plan from model metadata. Actual placement, free memory and SSD reads need engine verification. ")}{tr(memory.unified ? 'CPU and GPU share one memory pool.' : '')}</p></details>
      </> : <p className="small muted">{tr("Memory placement is not available for this configuration.")}</p>}
      {imageEnabled ? <p className="run-image-memory-note"><Icon name="image" size={14}/>{tr("Image model memory is not included in this estimate.")}</p> : null}
    </section>
    {hardware ? <section className="run-card run-computer" aria-label={tr("This computer")}>
      <div className="run-card__head"><span><Icon name="computer" size={18}/><h2>{tr("This computer")}</h2></span></div>
      {processors ? processors.map((cpu, i) => <div key={cpu.id ?? i}><Icon name="cpu" size={17}/><span>{tr(cpu.model)}<small>{processors.length > 1 ? `CPU ${i + 1} · ` : ''}{cpu.cores}{tr(" cores \u00B7 ")}{cpu.threads}{tr(" threads")}</small></span></div>) : hardware.cpu ? <div><Icon name="cpu" size={17}/><span>{tr(hardware.cpu.model)}<small>{hardware.cpu.cores}{tr(" cores \u00B7 ")}{hardware.cpu.threads}{tr(" threads")}</small></span></div> : null}
      <div><Icon name="memory" size={17}/><span>{fmtNum(hardware.memory?.totalGb, 0)}{tr(" GB ")}{tr(hardware.accelerator?.unified ? 'unified memory' : 'RAM')}</span></div>
      {gpus.map((gpuItem, i) => <div key={gpuItem.id ?? i}><Icon name="gpu" size={17}/><span>{tr(gpuItem.name)}<small>{gpus.length > 1 ? `GPU ${i + 1} · ` : ''}{tr(gpuItem.unified ? 'Shared unified memory' : `${fmtNum(gpuItem.vramGb, 0)} GB VRAM`)} · {tr((gpuItem.backend ?? 'unknown').toUpperCase())}</small></span></div>)}
    </section> : null}
  </aside>;
}
