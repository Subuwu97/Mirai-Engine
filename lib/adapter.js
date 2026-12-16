import fs from 'node:fs';
import path from 'node:path';

const MARKERS = ['adapter_config.json', 'lokr_weights.safetensors'];
const isAdapter = (dir) => MARKERS.some((m) => fs.existsSync(path.join(dir, m)));

/**
 * The folder ACE-Step's /v1/lora/load wants: the one holding adapter_config.json (PEFT LoRA) or
 * lokr_weights.safetensors (LoKr). Recent ACE-Step saves lora/final/adapter/…, older ones lora/final/….
 * Returns the given folder when neither layout is found, so callers keep their own error handling.
 */
export function adapterDir(dir) {
  if (!dir) return dir;
  if (isAdapter(dir)) return dir;
  const sub = path.join(dir, 'adapter');
  if (isAdapter(sub)) return sub;
  return dir;
}
