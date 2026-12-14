"""Mirai Engine cover-art server.

A tiny HTTP server (standard library only) around a diffusers text-to-image pipeline.
Runs in ACE-Step's Python environment, so it reuses the same PyTorch (CUDA or ROCm).

- The model loads on the first request and unloads after IMG_IDLE_MIN minutes idle,
  so it doesn't keep GPU memory away from the music model.
- Low-VRAM mode (CPU offload) keeps only the active part of the model on the GPU.
- Listens on 127.0.0.1 only; Mirai Engine is the front door (it handles sign-in).
"""
import base64
import gc
import io
import json
import os
import random
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

MODEL = os.environ.get("IMG_MODEL", "cagliostrolab/animagine-xl-4.0")
PORT = int(os.environ.get("IMG_PORT", "8002"))
IDLE_SECONDS = float(os.environ.get("IMG_IDLE_MIN", "10")) * 60
LOW_VRAM = os.environ.get("IMG_LOW_VRAM", "auto")  # auto | on | off

pipe = None
last_used = time.time()
lock = threading.Lock()
info = {"model": MODEL, "loaded": False, "loading": False, "device": None, "lowVram": None, "lastError": None}


def pick_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def vram_gb():
    try:
        return torch.cuda.get_device_properties(0).total_memory / 1024**3
    except Exception:
        return 0.0


def load(force_low=False):
    global pipe
    from diffusers import AutoPipelineForText2Image

    dev = pick_device()
    dtype = torch.float16 if dev == "cuda" else torch.float32
    info.update(loading=True, device=dev)
    print(f"Loading {MODEL} on {dev} (first time downloads several GB)…", flush=True)
    kwargs = dict(torch_dtype=dtype, use_safetensors=True)
    p = None
    if dev == "cuda":
        try:
            p = AutoPipelineForText2Image.from_pretrained(MODEL, variant="fp16", **kwargs)
        except Exception:
            p = None  # not every model ships an fp16 variant
    if p is None:
        p = AutoPipelineForText2Image.from_pretrained(MODEL, **kwargs)

    low = force_low or LOW_VRAM == "on" or (LOW_VRAM == "auto" and dev == "cuda" and vram_gb() < 14)
    if dev == "cuda":
        if low:
            p.enable_model_cpu_offload()  # needs `accelerate`; keeps VRAM use small
        else:
            p.to("cuda")
        for fn in ("enable_vae_tiling", "enable_vae_slicing"):
            try:
                getattr(p, fn)()
            except Exception:
                pass
    pipe = p
    info.update(loaded=True, loading=False, lowVram=low)
    print(f"Ready ({'low-VRAM' if low else 'full GPU'} mode)", flush=True)


def unload(reason):
    global pipe
    if pipe is None:
        return
    pipe = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    info.update(loaded=False)
    print(f"Unloaded the image model ({reason}) to free GPU memory", flush=True)


def idle_watch():
    while True:
        time.sleep(30)
        if pipe is not None and time.time() - last_used > IDLE_SECONDS:
            with lock:
                if pipe is not None and time.time() - last_used > IDLE_SECONDS:
                    unload("idle")


def generate(req):
    global last_used
    prompt = str(req.get("prompt", "")).strip()
    if not prompt:
        raise ValueError("A prompt is required")
    negative = str(req.get("negative", ""))
    width = int(req.get("width", 1024)) // 8 * 8
    height = int(req.get("height", 1024)) // 8 * 8
    steps = max(1, min(80, int(req.get("steps", 28))))
    guidance = float(req.get("guidance", 6.0))
    count = max(1, min(4, int(req.get("count", 1))))
    seed = req.get("seed")
    seed = int(seed) if seed not in (None, "") else random.randint(0, 2**31 - 1)

    # low_vram: the engine's retry after running out of GPU memory. Reload with CPU offload if needed.
    want_low = bool(req.get("low_vram"))
    with lock:
        if pipe is not None and want_low and not info.get("lowVram"):
            unload("switching to low-VRAM mode")
        if pipe is None:
            load(force_low=want_low)
        last_used = time.time()
        images, seeds = [], []
        # One image at a time keeps peak memory low on 8–12 GB cards.
        for i in range(count):
            s = seed + i
            g = torch.Generator(device="cpu").manual_seed(s)
            t0 = time.time()
            out = pipe(
                prompt=prompt, negative_prompt=negative or None, width=width, height=height,
                num_inference_steps=steps, guidance_scale=guidance, generator=g,
            ).images[0]
            buf = io.BytesIO()
            out.save(buf, format="PNG")
            images.append(base64.b64encode(buf.getvalue()).decode())
            seeds.append(s)
            print(f"Image {i + 1}/{count} done in {time.time() - t0:.1f}s (seed {s})", flush=True)
        last_used = time.time()
    return {"images": images, "seeds": seeds, "model": MODEL}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # keep the engine log readable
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
        except Exception as e:  # report a readable reason to Mirai Music
            msg = str(e)
            if "out of memory" in msg.lower():
                msg = "The GPU ran out of memory. Turn on low-VRAM mode, stop the ACE-Step web UI, or use a smaller size"
                with lock:
                    unload("out of memory")
            info["lastError"] = msg
            traceback.print_exc()
            self._send(500, {"error": msg})
        finally:
            info["loading"] = False


if __name__ == "__main__":
    threading.Thread(target=idle_watch, daemon=True).start()
    print(f"Cover-art server on 127.0.0.1:{PORT} · model {MODEL} · device {pick_device()}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
