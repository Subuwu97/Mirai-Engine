# Loaded automatically by Python (Mirai Engine adds this folder to PYTHONPATH).
# MIRAI_ATTN=safe turns off PyTorch's fused attention kernels, which return
# garbage on some AMD/ROCm GPUs (songs come out as static), and keeps the plain,
# correct implementation. Slower and uses a little more memory, but right.
import os

if os.environ.get("MIRAI_ATTN") == "safe":
    try:
        import torch

        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        # Make the flash-attn package look absent so ACE-Step doesn't pick it.
        import sys

        sys.modules.setdefault("flash_attn", None)
        print("[mirai] Safe attention mode: fused attention kernels are off", flush=True)
    except Exception as exc:  # never block startup
        print(f"[mirai] Could not switch to safe attention: {exc}", flush=True)
