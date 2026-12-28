interface MemorySnapshot {
  vram_total_mib?: number;
  vram_free_mib?: number;
  gpu2?: { enabled: boolean; name?: string; vram_used_mib?: number; vram_total_mib?: number };
}

function reading(name: string, usage?: number, capacity?: number) {
  const total = capacity != null && Number.isFinite(capacity) && capacity > 0 ? capacity : null;
  const used = usage != null && Number.isFinite(usage) && usage >= 0 && (total == null || usage <= total)
    ? usage : null;
  return { name, used, total };
}

export function glimmerMemory({ vram_total_mib: total, vram_free_mib: free, gpu2 }: MemorySnapshot) {
  const used = total != null && total > 0 && free != null ? total - free : undefined;
  const devices = [reading('RX 7800 XT', used, total)];
  if (gpu2?.enabled) devices.push(reading(gpu2.name || 'GPU 2', gpu2.vram_used_mib, gpu2.vram_total_mib));
  return devices;
}
