// GPU name and memory on native Windows, for cards nvidia-smi doesn't cover (AMD Radeon, Intel Arc).
//
// Windows has no rocm-smi or sysfs, but it keeps what we need in two places every recent driver fills in:
// - total memory: the display adapter's registry key (HardwareInformation.qwMemorySize, a 64-bit value;
//   Win32_VideoController.AdapterRAM can't be used for big cards because it stops at 4 GB),
// - memory in use: the "GPU Adapter Memory" performance counters (the same numbers Task Manager shows),
//   read through their WMI class so the names are the same on every Windows language.
// Only adapters that are present right now count: the registry also keeps cards that were removed.

export const WIN_GPU_SCRIPT = String.raw`
$ErrorActionPreference = 'SilentlyContinue'
$base = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
$reg = @()
Get-ChildItem $base | Where-Object { $_.PSChildName -match '^\d{4}$' } | ForEach-Object {
  $p = Get-ItemProperty $_.PSPath
  $m = $p.'HardwareInformation.MemorySize'
  if ($m -is [byte[]]) { $m = [BitConverter]::ToUInt32($m, 0) }
  $reg += [pscustomobject]@{ desc = [string]$p.DriverDesc; match = [string]$p.MatchingDeviceId; qw = [double]$p.'HardwareInformation.qwMemorySize'; mem = [double]$m }
}
$present = @()
Get-CimInstance Win32_VideoController | ForEach-Object {
  $present += [pscustomobject]@{ name = [string]$_.Name; pnp = [string]$_.PNPDeviceID; ram = [double]$_.AdapterRAM; err = [int]$_.ConfigManagerErrorCode }
}
$use = @()
Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory | ForEach-Object {
  $use += [pscustomobject]@{ name = [string]$_.Name; dedicated = [double]$_.DedicatedUsage; shared = [double]$_.SharedUsage }
}
[pscustomobject]@{ registry = $reg; present = $present; usage = $use } | ConvertTo-Json -Depth 4 -Compress
`;

const MB = 1048576;
const VENDORS = { '1002': 'amd', '10de': 'nvidia', '8086': 'intel' };
const asList = (x) => (Array.isArray(x) ? x : x ? [x] : []);

/**
 * Turn the script's output into the engine's GPU list:
 * [{ vendor, name, memTotalMB, memUsedMB (null = unknown), integrated }].
 * Software adapters (Microsoft Basic Display, remote desktop) are dropped.
 */
export function parseWindowsGpus(raw) {
  let data;
  try { data = typeof raw === 'string' ? JSON.parse(raw) : raw; } catch { return []; }
  if (!data) return [];
  const registry = asList(data.registry);
  const usageRows = asList(data.usage).map((u) => ({ dedicated: Number(u.dedicated) || 0, shared: Number(u.shared) || 0 }));
  const usage = usageRows.map((u) => u.dedicated);
  const gpus = [];
  for (const a of asList(data.present)) {
    if (Number(a.err) && Number(a.err) !== 0) continue; // disabled or failed driver
    const pnp = String(a.pnp || '').toLowerCase();
    const ven = /ven_([0-9a-f]{4})/.exec(pnp)?.[1];
    const vendor = VENDORS[ven];
    if (!vendor) continue; // Microsoft Basic Display Adapter, virtual adapters…
    // Registry entry for this adapter: its MatchingDeviceId is the start of the adapter's PnP id.
    const entries = registry.filter((r) => r.match && pnp.startsWith(String(r.match).toLowerCase()));
    const reg = entries.find((r) => Number(r.qw) > 0) || entries.find((r) => Number(r.mem) > 0) || entries[0];
    let bytes = Number(reg?.qw) || Number(reg?.mem) || 0;
    // AdapterRAM is a 32-bit number: trust it only when it's clearly below the 4 GB ceiling.
    if (!bytes && Number(a.ram) > 0 && Number(a.ram) < 4095 * MB) bytes = Number(a.ram);
    const memTotalMB = Math.round(bytes / MB);
    gpus.push({
      vendor,
      name: String(a.name || reg?.desc || `${vendor.toUpperCase()} GPU`).trim(),
      memTotalMB,
      memUsedMB: null,
      memSharedMB: null, // system RAM Windows lends this card when its own memory is full (slow)
      // Built-in graphics: Intel without its own memory, or any adapter with under 2 GB set aside.
      integrated: memTotalMB < 2048,
      utilization: null,
      tempC: null,
    });
  }
  // The memory counters are listed per adapter LUID, which the registry doesn't record. With one
  // dedicated card (the usual case) the busiest counter is that card; with more, it's left unknown.
  const dedicated = gpus.filter((g) => !g.integrated);
  if (dedicated.length === 1 && usage.length) {
    const busiest = usageRows.reduce((a, u) => (u.dedicated > a.dedicated ? u : a), usageRows[0]);
    dedicated[0].memUsedMB = Math.round(busiest.dedicated / MB);
    dedicated[0].memSharedMB = Math.round(busiest.shared / MB);
  }
  // No rocmIndex: how HIP numbers the cards on Windows isn't known from here, so the engine doesn't guess.
  return gpus;
}

/** What the engine's /status should say about these adapters (same shape as on Linux). */
export function windowsGpuInfo(gpus, { torchMB = 0, torchName = '' } = {}) {
  const list = gpus.map((g) => ({ ...g }));
  // A total PyTorch measured after install fills in a card the registry didn't size.
  if (torchMB > 0) {
    const card = list.find((g) => g.vendor === 'amd' && !g.memTotalMB && (!torchName || g.name === torchName))
      || list.find((g) => g.vendor === 'amd' && !g.memTotalMB);
    if (card) { card.memTotalMB = torchMB; card.integrated = false; }
  }
  const real = list.filter((g) => g.vendor === 'amd' || g.vendor === 'intel');
  const cards = real.filter((g) => !g.integrated);
  if (!real.length) return { available: false };
  const shown = cards.length ? cards : real;
  return {
    available: true,
    vendor: shown.some((g) => g.vendor === 'amd') ? 'amd' : shown[0].vendor,
    source: 'Windows (driver registry + memory counters)',
    gpus: cards.length ? cards : real,
    ignored: cards.length ? real.filter((g) => g.integrated).map((g) => g.name) : [],
  };
}
