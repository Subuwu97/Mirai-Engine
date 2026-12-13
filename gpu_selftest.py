"""
Mirai Engine GPU self-test.

Runs the kinds of math ACE-Step uses (matrix multiply, attention, convolution,
normalisation) on the GPU and on the CPU, and compares the results. On some
AMD/ROCm setups a fast kernel returns garbage instead of failing, which turns
songs into static. This finds which one.

Prints one JSON line: {"ok": bool, "device": ..., "tests": {name: {"ok", "err", "note"}}, "fix": {...}}
"""
import json
import os
import sys
import traceback

out = {"ok": False, "device": None, "torch": None, "hip": None, "tests": {}, "fix": {}}


def emit():
    print("MIRAI_SELFTEST " + json.dumps(out), flush=True)


try:
    import torch
    import torch.nn.functional as F
except Exception as exc:  # torch missing / broken install
    out["error"] = f"PyTorch failed to import: {exc}"
    emit()
    sys.exit(0)

out["torch"] = torch.__version__
out["hip"] = getattr(torch.version, "hip", None)
# Test hooks (used by Mirai Engine's own tests on machines without a GPU)
FAKE = os.environ.get("MIRAI_SELFTEST_DEVICE") == "cpu"
BREAK = os.environ.get("MIRAI_SELFTEST_BREAK", "")
if FAKE:
    torch.cuda.synchronize = lambda *a, **k: None
elif not torch.cuda.is_available():
    out["error"] = "PyTorch can't see the GPU"
    emit()
    sys.exit(0)

dev = torch.device("cpu" if FAKE else "cuda")
out["device"] = "CPU (test mode)" if FAKE else torch.cuda.get_device_name(0)
try:
    props = torch.cuda.get_device_properties(0)
    out["arch"] = getattr(props, "gcnArchName", None)
except Exception:
    pass

dtype_name = os.environ.get("ACESTEP_ROCM_DTYPE", "float32") if out["hip"] else "bfloat16"
DT = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}.get(dtype_name, torch.float32)
out["dtype"] = str(DT).replace("torch.", "")
torch.manual_seed(0)

# Relative error allowed per dtype (low precision is expected to be a bit off; garbage is off by ~100%).
TOL = {torch.float32: 2e-3, torch.float16: 3e-2, torch.bfloat16: 6e-2}


def rel_err(a, b):
    a = a.float().cpu()
    b = b.float().cpu()
    if not torch.isfinite(a).all():
        return float("inf")
    return float((a - b).norm() / (b.norm() + 1e-8))


def check(name, fn_gpu, ref, tol, note=""):
    try:
        got = fn_gpu()
        torch.cuda.synchronize()
        err = rel_err(got, ref)
        out["tests"][name] = {"ok": err <= tol, "err": round(err, 6) if err != float("inf") else "nan/inf", "note": note}
    except Exception as exc:
        out["tests"][name] = {"ok": None, "err": None, "note": f"not available: {str(exc).splitlines()[0][:160]}"}


# 1. Matrix multiply (everything depends on this)
a = torch.randn(512, 768)
b = torch.randn(768, 1024)
ref = a @ b
check("matmul_fp32", lambda: a.to(dev) @ b.to(dev), ref, TOL[torch.float32])
if DT != torch.float32:
    check(f"matmul_{out['dtype']}", lambda: (a.to(dev, DT) @ b.to(dev, DT)), ref, TOL[DT])

# 2. Attention: the reference is plain softmax(QK^T/sqrt(d))V on the CPU in float32
B, H, L, D = 1, 8, 1024, 64
q, k, v = (torch.randn(B, H, L, D) for _ in range(3))
ref_attn = torch.softmax((q @ k.transpose(-1, -2)) / D ** 0.5, dim=-1) @ v


def sdpa_with(backend):
    from torch.nn.attention import SDPBackend, sdpa_kernel  # torch >= 2.3
    be = {"flash": SDPBackend.FLASH_ATTENTION, "mem_efficient": SDPBackend.EFFICIENT_ATTENTION, "math": SDPBackend.MATH}[backend]

    def run():
        with sdpa_kernel([be]):
            r = F.scaled_dot_product_attention(q.to(dev, DT), k.to(dev, DT), v.to(dev, DT))
        if BREAK == "fused" and backend != "math":
            r = torch.randn_like(r)  # simulate a kernel that returns garbage
        return r
    return run


for backend in ("flash", "mem_efficient", "math"):
    check(f"attention_{backend}", sdpa_with(backend), ref_attn, TOL[DT],
          note="PyTorch fused attention kernel" if backend != "math" else "plain attention (safe)")

def sdpa_default():
    r = F.scaled_dot_product_attention(q.to(dev, DT), k.to(dev, DT), v.to(dev, DT))
    if BREAK == "fused" and os.environ.get("MIRAI_ATTN") != "safe":
        r = torch.randn_like(r)
    return r


check("attention_default", sdpa_default, ref_attn, TOL[DT],
      note="what ACE-Step gets without changes")

# flash-attn package (used by ACE-Step when importable)
try:
    from flash_attn import flash_attn_func  # noqa: F401
    fdt = DT if DT != torch.float32 else torch.float16
    check("flash_attn_package",
          lambda: flash_attn_func(q.transpose(1, 2).to(dev, fdt), k.transpose(1, 2).to(dev, fdt), v.transpose(1, 2).to(dev, fdt)).transpose(1, 2),
          ref_attn, TOL[torch.float16], note="flash-attn package")
except Exception:
    out["tests"]["flash_attn_package"] = {"ok": None, "err": None, "note": "not installed"}

# 3. Convolution (audio decoder / VAE)
x = torch.randn(1, 64, 4096)
w = torch.randn(128, 64, 7)
ref_conv = F.conv1d(x, w, padding=3)
check("conv1d", lambda: F.conv1d(x.to(dev, DT), w.to(dev, DT), padding=3), ref_conv, TOL[DT] * 2, note="audio decoder")
xt = torch.randn(1, 64, 1024)
wt = torch.randn(64, 32, 8)
ref_convt = F.conv_transpose1d(xt, wt, stride=4)
check("conv_transpose1d", lambda: F.conv_transpose1d(xt.to(dev, DT), wt.to(dev, DT), stride=4), ref_convt, TOL[DT] * 2, note="audio decoder")

# 4. Normalisation / activations
y = torch.randn(4, 1024, 768)
check("layer_norm", lambda: F.layer_norm(y.to(dev, DT), (768,)), F.layer_norm(y, (768,)), TOL[DT])
check("silu_gelu", lambda: F.gelu(F.silu(y.to(dev, DT))), F.gelu(F.silu(y)), TOL[DT])

# ---- verdict + suggested fix -------------------------------------------------
t = out["tests"]
bad = [n for n, r in t.items() if r["ok"] is False]
out["bad"] = bad
core_bad = [n for n in bad if n.startswith(("matmul", "layer_norm", "silu"))]
attn_fast_bad = any(n in bad for n in ("attention_flash", "attention_mem_efficient", "attention_default"))
if core_bad:
    out["fix"] = {"kind": "broken_stack", "message": "Basic GPU math is wrong (" + ", ".join(core_bad) + "). The PyTorch/ROCm build doesn't work with this GPU or driver. Try another ROCm PyTorch index (Reinstall for AMD), check the GFX override, or use CPU only."}
elif "flash_attn_package" in bad or attn_fast_bad:
    if t.get("attention_math", {}).get("ok"):
        out["fix"] = {"kind": "safe_attention", "message": "The fast attention kernels give wrong results on this GPU; plain attention is correct. Switching ACE-Step to safe attention fixes static."}
    else:
        out["fix"] = {"kind": "broken_stack", "message": "Attention gives wrong results even in safe mode. Try another ROCm PyTorch index or CPU only."}
elif any(n.startswith("conv") for n in bad):
    out["fix"] = {"kind": "vae_cpu", "message": "Convolutions are wrong on the GPU. Decode audio on the CPU."}
elif DT != torch.float32:
    out["fix"] = {"kind": "none", "message": f"All GPU math checks passed in {out['dtype']}. If songs are still static, try float32."}
else:
    out["fix"] = {"kind": "none", "message": "All GPU math checks passed."}
out["ok"] = not bad
emit()
