// AMD's ROCm 7.2 wheels for native Windows (Python 3.12), as listed in ACE-Step's requirements-rocm.txt.
export const RADEON_WIN = 'https://repo.radeon.com/rocm/windows/rocm-rel-7.2/';
export const WIN_ROCM_FALLBACK = {
  sdk: ['rocm_sdk_core-7.2.0.dev0-py3-none-win_amd64.whl', 'rocm_sdk_devel-7.2.0.dev0-py3-none-win_amd64.whl',
    'rocm_sdk_libraries_custom-7.2.0.dev0-py3-none-win_amd64.whl', 'rocm-7.2.0.dev0.tar.gz'].map((f) => RADEON_WIN + f),
  torch: ['torch-2.9.1+rocmsdk20260116-cp312-cp312-win_amd64.whl', 'torchaudio-2.9.1+rocmsdk20260116-cp312-cp312-win_amd64.whl',
    'torchvision-0.24.1+rocmsdk20260116-cp312-cp312-win_amd64.whl'].map((f) => RADEON_WIN + f),
};
/**
 * The ROCm SDK and PyTorch wheel URLs to install on native Windows. Read from requirements-rocm.txt (its
 * comments name them), so an ACE-Step update that moves to a newer ROCm brings the new wheels too. Only
 * https links on repo.radeon.com count. Falls back to the ROCm 7.2 list above.
 */
export function parseWindowsRocmWheels(text) {
  const urls = [...new Set(String(text).match(/https:\/\/repo\.radeon\.com\/rocm\/windows\/[^\s^"'`]+/g) || [])];
  const torch = urls.filter((u) => /\/(torch|torchaudio|torchvision)-[^/]+\.whl$/.test(u));
  const sdk = urls.filter((u) => /\/rocm[_-][^/]+$/.test(u));
  if (!torch.some((u) => /\/torch-/.test(u)) || !sdk.length) return { ...WIN_ROCM_FALLBACK, fromFile: false };
  return { sdk, torch, fromFile: true };
}
