"""Mirai Engine music-video clip server.

A tiny HTTP server (standard library only) around Wan 2.2 TI2V-5B (diffusers), which turns a
picture plus a short description into a few seconds of moving video. Runs in ACE-Step's Python
environment, so it reuses the same PyTorch (CUDA or ROCm).

- The model loads on the first clip and unloads after VID_IDLE_MIN minutes idle.
- Memory tiers (VID_TIER or picked from the GPU):
    full     everything on the GPU (40 GB+ cards)
    offload  each part moves to the GPU only while it works (16 GB+)
    low      the model stays in system RAM and streams to the GPU layer by layer (8–16 GB).
             Slow, but it fits small cards. Needs about 32 GB of system RAM.
- The VAE decodes in tiles in every tier: without that, decoding a clip can need 20+ GB.
- Listens on 127.0.0.1 only; Mirai Engine is the front door (it handles sign-in).
"""
import gc
import json
import os
import random
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

MODEL = os.environ.get("VID_MODEL", "Wan-AI/Wan2.2-TI2V-5B-Diffusers")
PORT = int(os.environ.get("VID_PORT", "8003"))
IDLE_SECONDS = float(os.environ.get("VID_IDLE_MIN", "5")) * 60
TIER = os.environ.get("VID_TIER", "auto")  # auto | full | offload | low
OUT_DIR = os.environ.get("VID_OUT", tempfile.gettempdir())
NEGATIVE = (
    "blurry, low quality, distorted face, deformed hands, extra fingers, flicker, jitter, text, watermark, "
    "subtitles, static image, still frame, worst quality, jpeg artifacts, ugly, messy background"
)

pipe = None
last_used = time.time()
lock = threading.Lock()
info = {"model": MODEL, "loaded": False, "loading": False, "device": None, "tier": None, "lastError": None,
        "progress": None, "vramGB": None}


def vram_gb():
    try:
        return torch.cuda.get_device_properties(0).total_memory / 1024**3
    except Exception:
        return 0.0


def pick_tier(force=None):
    if force in ("full", "offload", "low"):
        return force
    if TIER in ("full", "offload", "low"):
        return TIER
    gb = vram_gb()
    if gb >= 40:
        return "full"
    if gb >= 16:
        return "offload"
    return "low"


def best_dtype():
    # bfloat16 is what Wan was trained in, and float16 can overflow into black or noisy frames.
    # VID_DTYPE=float16 is there for cards where bfloat16 is very slow (try it if clips crawl).
    want = os.environ.get("VID_DTYPE", "auto")
    if want == "float16":
        return torch.float16
    if want == "bfloat16":
        return torch.bfloat16
    try:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
    except Exception:
        pass
    return torch.float16 if torch.cuda.is_available() else torch.float32


def load(tier=None):
    global pipe
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev != "cuda":
        raise RuntimeError("Animated clips need a GPU (CUDA or ROCm). Still pictures are used instead")
    tier = pick_tier(tier)
    dtype = best_dtype()
    info.update(loading=True, device=dev, tier=tier, vramGB=round(vram_gb(), 1))
    print(f"Loading {MODEL} ({tier} mode, {str(dtype).replace('torch.', '')}). The first time downloads about 30 GB…", flush=True)
    # The VAE is small; float32 keeps colours clean.
    vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.float32)
    p = WanImageToVideoPipeline.from_pretrained(MODEL, vae=vae, torch_dtype=dtype)
    if tier == "full":
        p.to("cuda")
    elif tier == "offload":
        p.enable_model_cpu_offload()
    else:
        try:
            # Stream the big parts to the GPU a layer at a time, overlapping copies with work.
            from diffusers.hooks import apply_group_offloading

            onload = torch.device("cuda")
            for name in ("transformer", "text_encoder"):
                m = getattr(p, name, None)
                if m is not None:
                    apply_group_offloading(m, onload_device=onload, offload_type="leaf_level", use_stream=True)
            p.vae.to("cuda")
            if getattr(p, "image_encoder", None) is not None:
                p.image_encoder.to("cuda")
        except Exception as e:  # older diffusers or a driver without streams
            print(f"Group offload not available ({e}); using sequential CPU offload", flush=True)
            p.enable_sequential_cpu_offload()
    try:
        p.vae.enable_tiling()
    except Exception:
        pass
    pipe = p
    info.update(loaded=True, loading=False, tier=tier)
    print(f"Ready ({tier} mode)", flush=True)


def unload(reason):
    global pipe
    if pipe is None:
        return
    pipe = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    info.update(loaded=False)
    print(f"Unloaded the video model ({reason}) to free memory", flush=True)


def idle_watch():
    while True:
        time.sleep(20)
        if pipe is not None and time.time() - last_used > IDLE_SECONDS:
            with lock:
                if pipe is not None and time.time() - last_used > IDLE_SECONDS:
                    unload("idle")


def fit_image(path, width, height):
    """Open the picture and crop it to the clip's shape (centre crop), then resize."""
    from PIL import Image

    im = Image.open(path).convert("RGB")
    w, h = im.size
    target = width / height
    if w / h > target:
        nw = int(h * target)
        im = im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = int(w / target)
        im = im.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    return im.resize((width, height), Image.LANCZOS)


def generate(req):
    global last_used
    from diffusers.utils import export_to_video

    image = str(req.get("image", ""))
    if not image or not os.path.isfile(image):
        raise ValueError("The picture for the clip was not found")
    prompt = str(req.get("prompt", "")).strip() or "gentle natural motion, cinematic"
    width = max(256, int(req.get("width", 640)) // 32 * 32)
    height = max(256, int(req.get("height", 352)) // 32 * 32)
    frames = int(req.get("frames", 49))
    frames = max(17, min(121, (frames - 1) // 4 * 4 + 1))  # Wan wants 4k+1 frames
    steps = max(4, min(60, int(req.get("steps", 20))))
    guidance = float(req.get("guidance", 5.0))
    fps = int(req.get("fps", 24))
    seed = req.get("seed")
    seed = int(seed) if seed not in (None, "") else random.randint(0, 2**31 - 1)
    out = str(req.get("output") or os.path.join(OUT_DIR, f"clip_{seed}_{int(time.time())}.mp4"))
    want_tier = req.get("tier")

    with lock:
        if pipe is not None and want_tier and want_tier != info.get("tier"):
            unload(f"switching to {want_tier} mode")
        if pipe is None:
            load(want_tier)
        last_used = time.time()
        img = fit_image(image, width, height)
        t0 = time.time()

        def on_step(_p, i, _t, kw):
            info["progress"] = (i + 1) / steps
            return kw

        info["progress"] = 0.0
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        g = torch.Generator(device="cpu").manual_seed(seed)
        result = pipe(
            image=img, prompt=prompt, negative_prompt=str(req.get("negative") or NEGATIVE),
            height=height, width=width, num_frames=frames, num_inference_steps=steps,
            guidance_scale=guidance, generator=g, callback_on_step_end=on_step,
        ).frames[0]
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        export_to_video(result, out, fps=fps)
        took = time.time() - t0
        try:
            peak_mb = round(torch.cuda.max_memory_reserved() / 1024**2)
        except Exception:
            peak_mb = None
        last_used = time.time()
        info["progress"] = None
        print(f"Clip {width}×{height}, {frames} frames, {steps} steps done in {took:.0f}s (seed {seed})", flush=True)
    return {"file": out, "seed": seed, "seconds": round(took, 1), "width": width, "height": height,
            "frames": frames, "fps": fps, "steps": steps, "tier": info.get("tier"), "peakMB": peak_mb}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"ok": True, **info})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/unload":
            with lock:
                unload("asked")
            return self._send(200, {"ok": True})
        if self.path != "/generate":
            return self._send(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length) or b"{}")
            self._send(200, generate(req))
        except Exception as e:
            msg = str(e)
            if "out of memory" in msg.lower():
                msg = "The GPU ran out of memory making the clip (out of memory)"
                with lock:
                    unload("out of memory")
            info["lastError"] = msg
            info["progress"] = None
            traceback.print_exc()
            self._send(500, {"error": msg})
        finally:
            info["loading"] = False


if __name__ == "__main__":
    threading.Thread(target=idle_watch, daemon=True).start()
    print(f"Video clip server on 127.0.0.1:{PORT} · model {MODEL} · {pick_tier() if torch.cuda.is_available() else 'no GPU'}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
