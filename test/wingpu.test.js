import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseWindowsGpus, windowsGpuInfo, WIN_GPU_SCRIPT } from '../lib/wingpu.js';

const GB = 1024 ** 3;
// Shaped like the script's ConvertTo-Json output on a PC with an RX 7900 XTX next to Ryzen built-in graphics,
// plus a registry entry left behind by an NVIDIA card that was taken out.
const sample = {
  registry: [
    { desc: 'AMD Radeon RX 7900 XTX', match: 'pci\\ven_1002&dev_744c', qw: 24 * GB, mem: 0 },
    { desc: 'AMD Radeon(TM) Graphics', match: 'pci\\ven_1002&dev_164e', qw: 512 * 1024 ** 2, mem: 512 * 1024 ** 2 },
    { desc: 'NVIDIA GeForce GTX 1060 6GB', match: 'pci\\ven_10de&dev_1c03', qw: 6 * GB, mem: 0 },
  ],
  present: [
    { name: 'AMD Radeon RX 7900 XTX', pnp: 'PCI\\VEN_1002&DEV_744C&SUBSYS_471E1849&REV_C8\\6&2C6B0E9B&0&0000000C', ram: 4293918720, err: 0 },
    { name: 'AMD Radeon(TM) Graphics', pnp: 'PCI\\VEN_1002&DEV_164E&SUBSYS_88771043&REV_C1\\4&1A6E2C9&0&0041', ram: 536870912, err: 0 },
    { name: 'Microsoft Basic Display Adapter', pnp: 'ROOT\\BASICDISPLAY\\0000', ram: 0, err: 0 },
  ],
  usage: [
    { name: 'luid_0x00000000_0x0000E8C2_phys_0', dedicated: 3.2 * GB, shared: 5 * GB },
    { name: 'luid_0x00000000_0x0000F1A4_phys_0', dedicated: 0.1 * GB },
  ],
};

test('Windows GPU list: big card sized from the registry, built-in graphics set aside, old cards ignored', () => {
  const gpus = parseWindowsGpus(JSON.stringify(sample));
  assert.equal(gpus.length, 2);
  const xtx = gpus.find((g) => /7900/.test(g.name));
  assert.equal(xtx.vendor, 'amd');
  assert.equal(xtx.memTotalMB, 24576);           // not the 4 GB AdapterRAM ceiling
  assert.equal(xtx.integrated, false);
  assert.equal(xtx.memUsedMB, Math.round(3.2 * 1024));
  assert.equal(xtx.memSharedMB, 5 * 1024);       // system RAM Windows lends the card
  assert.equal(gpus.find((g) => /Graphics/.test(g.name)).integrated, true);
  const info = windowsGpuInfo(gpus);
  assert.equal(info.available, true);
  assert.equal(info.vendor, 'amd');
  assert.deepEqual(info.gpus.map((g) => g.name), ['AMD Radeon RX 7900 XTX']);
  assert.deepEqual(info.ignored, ['AMD Radeon(TM) Graphics']);
});

test('Windows GPU list: single objects, missing sizes, PyTorch fallback, junk', () => {
  // PowerShell writes a one-item list as a plain object; no qwMemorySize on this driver.
  const one = {
    registry: { desc: 'AMD Radeon RX 7900 XTX', match: 'PCI\\VEN_1002&DEV_744C', qw: 0, mem: 0 },
    present: { name: 'AMD Radeon RX 7900 XTX', pnp: 'PCI\\VEN_1002&DEV_744C&SUBSYS_1\\X', ram: 4293918720, err: 0 },
    usage: null,
  };
  const gpus = parseWindowsGpus(JSON.stringify(one));
  assert.equal(gpus.length, 1);
  assert.equal(gpus[0].memTotalMB, 0);           // AdapterRAM at its ceiling isn't trusted
  assert.equal(gpus[0].memUsedMB, null);
  assert.equal(gpus[0].memSharedMB, null);
  const info = windowsGpuInfo(gpus, { torchMB: 24560, torchName: 'AMD Radeon RX 7900 XTX' });
  assert.equal(info.gpus[0].memTotalMB, 24560);
  assert.equal(info.gpus[0].integrated, false);
  // Two dedicated cards: memory in use can't be matched to a card, so it stays unknown.
  const two = { ...sample, present: [sample.present[0], { ...sample.present[0], pnp: sample.present[0].pnp.replace('0C', '0D') }] };
  assert.ok(parseWindowsGpus(two).every((g) => g.memUsedMB === null));
  assert.deepEqual(parseWindowsGpus('not json'), []);
  assert.deepEqual(parseWindowsGpus(''), []);
  assert.equal(windowsGpuInfo([]).available, false);
  // A disabled adapter doesn't count.
  assert.equal(parseWindowsGpus({ ...sample, present: [{ ...sample.present[0], err: 22 }] }).length, 0);
});

test('Windows GPU script reads the 64-bit size and the language-independent counters', () => {
  assert.match(WIN_GPU_SCRIPT, /HardwareInformation\.qwMemorySize/);
  assert.match(WIN_GPU_SCRIPT, /Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory/);
  assert.match(WIN_GPU_SCRIPT, /ConvertTo-Json/);
});
