# Loaded automatically by Python (Mirai Engine adds this folder to PYTHONPATH).
# MIRAI_ATTN=safe turns off PyTorch's fused attention kernels, which return
# garbage on some AMD/ROCm GPUs (songs come out as static), and keeps the plain,
# correct implementation. Slower and uses a little more memory, but right.
import os

# ---------------------------------------------------------------------------
# AMD's ROCm SDK wheels (native Windows) run ROCm's `offload-arch` tool, with no time limit, on every
# `import torch` to work out which GPU family's libraries to use, unless ROCM_SDK_TARGET_FAMILY says
# so already. offload-arch can hang while the GPU is busy, and every Python that loads torch (data
# workers, helpers) starts one more: on one PC 1,334 hung copies held 12 GB of RAM until Windows ran
# out of memory. When the installed SDK has only one family there's nothing to discover, so name it.
# Runs before torch is imported and is inherited by every child process. Does nothing elsewhere.
# ---------------------------------------------------------------------------
def _mirai_pin_rocm_family():
    if os.environ.get("ROCM_SDK_TARGET_FAMILY"):
        return
    try:
        import importlib.util

        spec = importlib.util.find_spec("rocm_sdk")
        if spec is None or not spec.submodule_search_locations:
            return
        info_path = os.path.join(list(spec.submodule_search_locations)[0], "_dist_info.py")
        if not os.path.isfile(info_path):
            return
        # Load only the small data file (stdlib imports), not the rocm_sdk package itself.
        info_spec = importlib.util.spec_from_file_location("_mirai_rocm_dist_info", info_path)
        info = importlib.util.module_from_spec(info_spec)
        info_spec.loader.exec_module(info)
        families = list(getattr(info, "AVAILABLE_TARGET_FAMILIES", []) or [])
        if len(families) == 1:
            os.environ["ROCM_SDK_TARGET_FAMILY"] = families[0]
    except Exception:
        pass


_mirai_pin_rocm_family()

# ---------------------------------------------------------------------------
# PyTorch builds without torch.distributed (AMD's native Windows ROCm wheels).
# ACE-Step's music models import vector_quantize_pytorch, which imports torch.distributed.nn,
# which does `from torch.distributed import group, ReduceOp`. Without distributed support those
# names don't exist, so every model load fails with "cannot import name 'group' from
# 'torch.distributed'". Songs never use more than one GPU, so harmless stand-ins are enough:
# no process group, a world of one, nothing initialised. Always on; does nothing when the build
# has torch.distributed.
# ---------------------------------------------------------------------------
def _mirai_no_distributed_stubs(dist):
    if dist.is_available() or hasattr(dist, "group"):
        return False

    class group:  # noqa: N801 (same name as torch's)
        WORLD = None

    class ReduceOp:
        SUM, AVG, PRODUCT, MIN, MAX, BAND, BOR, BXOR, PREMUL_SUM = (
            "sum", "avg", "product", "min", "max", "band", "bor", "bxor", "premul_sum")

    stand_ins = {
        "group": group,
        "GroupMember": group,
        "ReduceOp": ReduceOp,
        "is_initialized": lambda: False,
        "get_world_size": lambda group=None: 1,
        "get_rank": lambda group=None: 0,
    }
    for name, value in stand_ins.items():
        if not hasattr(dist, name):
            setattr(dist, name, value)
    print("[mirai] This PyTorch build has no torch.distributed (AMD's Windows build); added stand-ins so the music model can load", flush=True)
    return True


try:
    import importlib.abc as _mirai_abc
    import sys as _mirai_sys

    class _MiraiDistributedFix(_mirai_abc.MetaPathFinder):
        """Adds the stand-ins right after torch.distributed loads, before anything imports names from it."""

        def find_spec(self, name, path=None, target=None):
            if name != "torch.distributed":
                return None
            for finder in _mirai_sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(name, path, target)
                if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    orig_exec = spec.loader.exec_module

                    def exec_module(module, _orig=orig_exec):
                        _orig(module)
                        try:
                            _mirai_no_distributed_stubs(module)
                        except Exception as exc:  # never block startup
                            print(f"[mirai] Could not add torch.distributed stand-ins: {exc}", flush=True)

                    spec.loader.exec_module = exec_module
                    return spec
            return None

    if "torch.distributed" in _mirai_sys.modules:
        _mirai_no_distributed_stubs(_mirai_sys.modules["torch.distributed"])
    else:
        _mirai_sys.meta_path.insert(0, _MiraiDistributedFix())
except Exception as _exc:  # never block startup
    print(f"[mirai] torch.distributed check skipped: {_exc}", flush=True)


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


# MIRAI_SAFE_AUDIO_SAVE=1 (set by Mirai Engine for the model): recent torchaudio needs the
# separate `torchcodec` package for torchaudio.save, which ROCm installs don't have, so
# FLAC/WAV saves fail and jobs "finish" with no audio. Fall back to soundfile (and ffmpeg
# for Opus/AAC), with the audio moved to the CPU first.
if os.environ.get("MIRAI_SAFE_AUDIO_SAVE") == "1":
    try:
        import torchaudio

        _orig_save = torchaudio.save
        _warned = []

        def _mirai_save(uri, src, sample_rate, *args, **kwargs):
            try:
                return _orig_save(uri, src, sample_rate, *args, **kwargs)
            except Exception as exc:
                import pathlib
                import soundfile as sf

                channels_first = kwargs.get("channels_first", args[0] if args else True)
                t = src.detach().to("cpu").float()
                if t.dim() == 1:
                    t = t.unsqueeze(0 if channels_first else 1)
                data = (t.transpose(0, 1) if channels_first else t).contiguous().numpy()  # -> [samples, channels]
                path = str(uri)
                ext = (kwargs.get("format") or pathlib.Path(path).suffix.lstrip(".") or "wav").lower()
                if not _warned:
                    _warned.append(1)
                    print(f"[mirai] torchaudio.save failed ({str(exc).splitlines()[0][:120]}); saving with soundfile instead", flush=True)
                if ext in ("flac", "wav", "ogg"):
                    sf.write(path, data, int(sample_rate), format=ext.upper())
                    return None
                # Opus / AAC / M4A: write a WAV, then let ffmpeg encode it
                import subprocess
                import tempfile

                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp_path = tmp.name
                try:
                    sf.write(tmp_path, data, int(sample_rate), format="WAV")
                    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", tmp_path, path], check=True, timeout=300)
                finally:
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass
                return None

        torchaudio.save = _mirai_save
    except Exception as exc:  # torchaudio not installed in this environment: nothing to patch
        if os.environ.get("MIRAI_HOOK_DEBUG"):
            print(f"[mirai] audio save patch skipped: {exc}", flush=True)


# Same problem for torchaudio.load (needed for training data, reference audio, covers, repaint…):
# fall back to soundfile, and to ffmpeg for formats soundfile can't read (m4a, opus, aac…).
if os.environ.get("MIRAI_SAFE_AUDIO_SAVE") == "1":
    try:
        import torchaudio

        _orig_load = torchaudio.load
        _load_warned = []

        def _mirai_load(uri, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, *args, **kwargs):
            try:
                return _orig_load(uri, frame_offset, num_frames, normalize, channels_first, *args, **kwargs)
            except Exception as exc:
                import soundfile as sf
                import torch

                if not _load_warned:
                    _load_warned.append(1)
                    print(f"[mirai] torchaudio.load failed ({str(exc).splitlines()[0][:120]}); loading with soundfile instead", flush=True)
                path = str(uri)
                stop = None if num_frames is None or num_frames < 0 else frame_offset + num_frames
                try:
                    data, sr = sf.read(path, start=frame_offset, stop=stop, dtype="float32", always_2d=True)
                except Exception:
                    # Formats libsndfile can't read: decode with ffmpeg to a temporary WAV first
                    import subprocess
                    import tempfile

                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                        tmp_path = tmp.name
                    try:
                        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", path, "-f", "wav", tmp_path], check=True, timeout=600)
                        data, sr = sf.read(tmp_path, start=frame_offset, stop=stop, dtype="float32", always_2d=True)
                    finally:
                        try:
                            os.remove(tmp_path)
                        except OSError:
                            pass
                t = torch.from_numpy(data)  # [frames, channels]
                return (t.transpose(0, 1).contiguous() if channels_first else t), int(sr)

        torchaudio.load = _mirai_load
        print(f"[mirai] Audio load/save fallbacks ready (torchaudio {getattr(torchaudio, '__version__', '?')})", flush=True)
    except Exception as exc:
        print(f"[mirai] Audio fallbacks NOT active: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Small fixes for ACE-Step bugs, applied when its modules load (MIRAI_ACE_FIXES=1).
# ---------------------------------------------------------------------------
if os.environ.get("MIRAI_ACE_FIXES") == "1":
    import importlib.abc
    import sys

    def _fix_context_latents(mod):
        # Training prep: build_context_latents() glues `silence_latent` (often still in system RAM)
        # to a mask created on the GPU -> "Expected all tensors to be on the same device".
        orig = getattr(mod, "build_context_latents", None)
        if orig is None:
            return

        def build_context_latents(silence_latent, latent_length, device, dtype, src_latents=None):
            if hasattr(silence_latent, "to"):
                silence_latent = silence_latent.to(device)
            if src_latents is not None and hasattr(src_latents, "to"):
                src_latents = src_latents.to(device)
            return orig(silence_latent, latent_length, device, dtype, src_latents)

        mod.build_context_latents = build_context_latents
        print("[mirai] Fixed ACE-Step training prep (CPU/GPU mix-up in build_context_latents)", flush=True)

    def _fix_json(mod):
        # ACE-Step replies can contain NaN/Infinity floats or raw tensors (e.g. the training loss), which can't be
        # turned into JSON, so the whole status page answers HTTP 500 and nobody can see what happened.
        # Make them encodable: NaN -> "NaN", tensors/numpy values -> plain numbers.
        import math

        orig = mod.jsonable_encoder

        def clean(o, depth=0):
            if depth > 40:
                return o
            if isinstance(o, float):
                return o if math.isfinite(o) else ("NaN" if o != o else ("Infinity" if o > 0 else "-Infinity"))
            if isinstance(o, dict):
                return {k: clean(v, depth + 1) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [clean(v, depth + 1) for v in o]
            mod_name = type(o).__module__ or ""
            if (mod_name.startswith("torch") or mod_name.startswith("numpy")) and hasattr(o, "tolist"):
                try:
                    size = o.numel() if hasattr(o, "numel") else getattr(o, "size", 1)
                    return clean(o.item() if size == 1 else o.tolist(), depth + 1)
                except Exception:
                    return str(o)
            return o

        def jsonable_encoder(obj, *args, **kwargs):
            return orig(clean(obj), *args, **kwargs)

        mod.jsonable_encoder = jsonable_encoder

    def _int8_weights(mod):
        # MIRAI_INT8=on: load the audio model with INT8 weights (torchao), about half its GPU memory.
        # ACE-Step's REST server never passes `quantization`, so default it here. Without a working
        # torchao, ACE-Step turns quantization off by itself and loads the model as usual.
        cls = getattr(mod, "InitServiceOrchestratorMixin", None)
        if cls is None:
            return
        orig = cls.initialize_service

        def initialize_service(self, *args, **kwargs):
            if kwargs.get("quantization") is None:
                kwargs["quantization"] = "int8_weight_only"
            return orig(self, *args, **kwargs)

        cls.initialize_service = initialize_service
        print("[mirai] INT8 weights requested for the audio model (needs torchao; falls back to full weights)", flush=True)

    def _lean_planner(mod):
        # ACE-Step loads the planner (5Hz LM) with transformers' default precision, float32, and only
        # shrinks it to bfloat16 after the full-size copy is in system RAM (1.7B: about 7 GB of RAM;
        # then that full-size copy goes to the GPU too). On PCs with 16 GB of RAM that makes Windows
        # swap to disk and a load takes 10+ minutes. Load it at its final precision instead, straight
        # onto the GPU when it stays there. Any problem: fall back to ACE-Step's own loader.
        cls = getattr(mod, "LLMHandler", None)
        orig = getattr(cls, "_load_pytorch_model", None) if cls is not None else None
        if orig is None:
            return

        def _load_pytorch_model(self, model_path, device):
            try:
                import torch
                from transformers import AutoModelForCausalLM

                kwargs = dict(trust_remote_code=True, torch_dtype=self.dtype, low_cpu_mem_usage=True)
                on_gpu = not self.offload_to_cpu and str(device).startswith(("cuda", "xpu"))
                if on_gpu:
                    dev = torch.device(device)
                    if dev.index is None and dev.type == "cuda":
                        dev = torch.device("cuda", torch.cuda.current_device())
                    kwargs["device_map"] = {"": dev}
                llm = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
                llm = llm.to(device if on_gpu else "cpu").to(self.dtype)
                llm.eval()
                self.llm = llm
                self.llm_backend = "pt"
                self.llm_initialized = True
                where = device if on_gpu else "cpu"
                print(f"[mirai] Planner loaded in {str(self.dtype).replace('torch.', '')} directly on {where} (low RAM)", flush=True)
                return True, (f"\u2705 5Hz LM initialized successfully\nModel: {model_path}\nBackend: PyTorch\nDevice: {device}")
            except Exception as exc:
                print(f"[mirai] Low-RAM planner load failed ({exc}); using ACE-Step's own loader", flush=True)
                self.llm = None
                try:
                    import gc
                    gc.collect()
                except Exception:
                    pass
                return orig(self, model_path, device)

        cls._load_pytorch_model = _load_pytorch_model

    def _lean_training_workers(mod):
        # ACE-Step's trainer feeds data with 4 DataLoader worker processes and pinned (locked) RAM. On
        # Windows every worker is a brand-new Python that loads PyTorch and ACE-Step again (about 2 GB
        # each), so with the XL model loaded a 16 GB PC runs out of RAM at the first training step and
        # Windows kills the engine. The data is a handful of small preprocessed tensors, so loading it
        # in the main process costs nothing. MIRAI_TRAIN_WORKERS overrides the number.
        cls = getattr(mod, "TrainingConfig", None)
        if cls is None:
            return
        raw = os.environ.get("MIRAI_TRAIN_WORKERS", "")
        if raw.strip().isdigit():
            workers = int(raw)
        elif sys.platform == "win32":
            workers = 0
        else:
            return
        orig_post = getattr(cls, "__post_init__", None)

        def __post_init__(self, *a, **k):
            if orig_post is not None:
                orig_post(self, *a, **k)
            self.num_workers = workers
            if workers == 0:
                self.persistent_workers = False
                self.pin_memory = False

        cls.__post_init__ = __post_init__
        print(f"[mirai] Style training: {workers} data-loader worker process(es)" + (" (saves RAM on Windows)" if workers == 0 else ""), flush=True)

    def _nan_trace(mod):
        # Finds where training first produces NaN/inf: every layer's output during the forward pass,
        # and every trainable weight's gradient during the backward pass. Checks are queued on the GPU
        # and read once per step, so training slows only a little. Reports the first culprit once.
        # MIRAI_NAN_TRACE=0 turns it off.
        if os.environ.get("MIRAI_NAN_TRACE", "1") == "0":
            return
        import torch

        def _first_tensor(x):
            if torch.is_tensor(x):
                return x
            if isinstance(x, (list, tuple)):
                for y in x:
                    t = _first_tensor(y)
                    if t is not None:
                        return t
            if isinstance(x, dict):
                for y in x.values():
                    t = _first_tensor(y)
                    if t is not None:
                        return t
            return None

        def _all_finite(x):
            flags = []
            for y in (x if isinstance(x, (list, tuple)) else (x,)):
                if torch.is_tensor(y) and y.is_floating_point() and y.numel():
                    flags.append(torch.isfinite(y).all())
            return torch.stack(flags).all() if flags else None

        def _install(self):
            state = {"step": 0, "reported_fwd": False, "reported_bwd": False, "flags": []}
            self._mirai_nan = state
            decoder = getattr(getattr(self, "model", None), "decoder", None)
            if decoder is None:
                return
            def make_hook(name, cls):
                def hook(module, inputs, output):
                    if state["reported_fwd"] or len(state["flags"]) > 50000:
                        return
                    out_t = _first_tensor(output)
                    if out_t is None or not out_t.is_floating_point():
                        return
                    out_ok = torch.isfinite(out_t).all()
                    in_ok = _all_finite(inputs)
                    state["flags"].append((name, cls, str(out_t.dtype).replace("torch.", ""), tuple(out_t.shape), out_ok, in_ok))
                return hook
            n = 0
            for name, module in decoder.named_modules():
                module.register_forward_hook(make_hook(name or "decoder", type(module).__name__))
                n += 1
            names = {id(p): nm for nm, p in decoder.named_parameters()}
            def make_grad_hook(pname):
                def ghook(grad):
                    if not state["reported_bwd"] and not bool(torch.isfinite(grad).all()):
                        state["reported_bwd"] = True
                        g = grad.float()
                        print(f"[mirai] NaN trace: first bad GRADIENT at step {state['step']} in {pname} "
                              f"(dtype {str(grad.dtype).replace('torch.', '')}, nan {int(torch.isnan(g).sum())}, inf {int(torch.isinf(g).sum())} of {g.numel()})", flush=True)
                    return grad
                return ghook
            k = 0
            for p in decoder.parameters():
                if p.requires_grad:
                    p.register_hook(make_grad_hook(names.get(id(p), "?")))
                    k += 1
            print(f"[mirai] NaN trace on: watching {n} layers and {k} trainable weights", flush=True)

        def _check(self, loss):
            state = self._mirai_nan
            flags, state["flags"] = state["flags"], []
            state["step"] += 1
            if state["reported_fwd"] or not flags:
                return
            all_ok = bool(torch.stack([f[4] for f in flags]).all())
            if all_ok:
                return
            for name, cls, dt, shape, out_ok, in_ok in flags:
                if not bool(out_ok):
                    state["reported_fwd"] = True
                    inputs = "were already bad" if in_ok is not None and not bool(in_ok) else "were fine"
                    print(f"[mirai] NaN trace: first bad OUTPUT at step {state['step']} in {name} ({cls}, {dt}, shape {shape}); its inputs {inputs}", flush=True)
                    break

        for cls_name in ("PreprocessedLoRAModule", "PreprocessedLoKRModule"):
            cls = getattr(mod, cls_name, None)
            orig = getattr(cls, "training_step", None) if cls is not None else None
            if orig is None:
                continue

            def training_step(self, batch, *a, _orig=orig, **k):
                if not hasattr(self, "_mirai_nan"):
                    try:
                        _install(self)
                    except Exception as exc:
                        self._mirai_nan = {"step": 0, "reported_fwd": True, "reported_bwd": True, "flags": []}
                        print(f"[mirai] NaN trace could not start: {exc}", flush=True)
                loss = _orig(self, batch, *a, **k)
                try:
                    _check(self, loss)
                except Exception as exc:
                    print(f"[mirai] NaN trace check failed: {exc}", flush=True)
                return loss

            cls.training_step = training_step

    def _serialize_model_moves(mod):
        # ACE-Step's preprocessing moves the decoder (about 10 GB for XL) to system RAM to make room for
        # the VAE, and moves it back in a background thread *after* it has already reported "completed".
        # The engine then starts training at once, and the training route moves the same decoder: two
        # threads copying it at the same time crashed amdhip64_7.dll (access violation) every run once
        # the models loaded quickly from an SSD. Keeping the decoder on the GPU instead avoided the race
        # but overfilled a 24 GB card during preprocessing, so training crawled.
        # Fix: ACE-Step moves everything exactly as designed, but one lock makes the moves take turns,
        # each after the GPU finishes pending work and followed by freeing cached GPU memory.
        # MIRAI_SERIAL_MOVES=0 turns this off.
        if os.environ.get("MIRAI_SERIAL_MOVES", "1") == "0":
            return
        cls = getattr(mod, "RuntimeComponentManager", None)
        if cls is None:
            return
        import threading

        lock = threading.RLock()

        def _sync():
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception:
                pass

        def _free():
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            except Exception:
                pass

        names = ("move_decoder_to", "offload_decoder_to_cpu", "offload_vae_to_cpu",
                 "offload_text_encoder_to_cpu", "offload_model_encoder_to_cpu", "restore")
        for name in names:
            orig = getattr(cls, name, None)
            if orig is None:
                continue

            def serialized(self, *a, _orig=orig, **k):
                with lock:
                    _sync()
                    try:
                        return _orig(self, *a, **k)
                    finally:
                        _free()

            setattr(cls, name, serialized)
        print("[mirai] Model moves for style training run one at a time (avoids a crash in AMD's Windows runtime)", flush=True)

    def _train_memory_report(mod):
        # Prints, right before the first training steps, how much GPU memory is in use and which
        # precision/device the decoder's weights are in. Style training on a 24 GB card overflowed into
        # system RAM (Windows) without finishing a step; this shows where the memory goes.
        # MIRAI_TRAIN_MEMREPORT=0 turns it off.
        if os.environ.get("MIRAI_TRAIN_MEMREPORT", "1") == "0":
            return
        import torch

        def report(self, when):
            try:
                gb = 1024 ** 3
                dec = getattr(getattr(self, "model", None), "decoder", None)
                by = {}
                if dec is not None:
                    for p in dec.parameters():
                        key = f"{str(p.dtype).replace('torch.', '')}/{p.device.type}" + ("/trainable" if p.requires_grad else "")
                        by[key] = by.get(key, 0) + p.numel() * p.element_size()
                parts = ", ".join(f"{k} {v / gb:.1f} GB" for k, v in sorted(by.items(), key=lambda kv: -kv[1]))
                if torch.cuda.is_available():
                    free, total = torch.cuda.mem_get_info()
                    gpu = (f"allocated {torch.cuda.memory_allocated() / gb:.1f} GB, reserved {torch.cuda.memory_reserved() / gb:.1f} GB, "
                           f"peak {torch.cuda.max_memory_allocated() / gb:.1f} GB, free {free / gb:.1f} of {total / gb:.1f} GB")
                else:
                    gpu = "no GPU"
                print(f"[mirai] Training memory {when}: GPU {gpu}; decoder weights: {parts}", flush=True)
            except Exception as exc:
                print(f"[mirai] Training memory report failed: {exc}", flush=True)

        for cls_name in ("PreprocessedLoRAModule", "PreprocessedLoKRModule"):
            cls = getattr(mod, cls_name, None)
            orig = getattr(cls, "training_step", None) if cls is not None else None
            if orig is None:
                continue

            def training_step(self, batch, *a, _orig=orig, **k):
                n = getattr(self, "_mirai_mem_n", 0)
                self._mirai_mem_n = n + 1
                if n < 2:
                    report(self, f"before step {n + 1}")
                out = _orig(self, batch, *a, **k)
                if n < 2:
                    report(self, f"after forward {n + 1}")
                return out

            cls.training_step = training_step

    def _bf16_frozen_base(mod):
        # With "bf16-mixed" precision (its default on any GPU) ACE-Step converts the whole decoder to
        # float32 before training. Only the LoRA weights are trained, so that doubles the frozen model:
        # XL's decoder went from 7.8 GB to 15.5 GB and training overflowed a 24 GB card (Windows paged
        # about 9 GB of GPU memory into RAM and no step finished). Training runs under bf16 autocast
        # anyway, so keep the frozen weights in bfloat16 and only the trainable ones in float32 (ACE-Step's
        # own fixup right after does that part). MIRAI_TRAIN_BASE_DTYPE=float32 keeps ACE-Step's way.
        if os.environ.get("MIRAI_TRAIN_BASE_DTYPE", "bfloat16").lower() in ("float32", "fp32"):
            return
        orig = getattr(mod, "_ensure_trainable_params_fp32", None)
        if orig is None:
            return
        import torch

        def _ensure_trainable_params_fp32(module, *a, **k):
            moved = 0
            try:
                with torch.no_grad():
                    for p in module.parameters():
                        if (not p.requires_grad and p.is_floating_point() and p.dtype == torch.float32
                                and p.device.type in ("cuda", "xpu")):
                            p.data = p.data.to(torch.bfloat16)
                            moved += p.numel() * 2
                if moved:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    print(f"[mirai] Style training: frozen model weights kept in bfloat16 (saves {moved / 1024 ** 3:.1f} GB of GPU memory); trained weights stay float32", flush=True)
            except Exception as exc:
                print(f"[mirai] Couldn't keep the frozen weights in bfloat16: {exc}", flush=True)
            return orig(module, *a, **k)

        mod._ensure_trainable_params_fp32 = _ensure_trainable_params_fp32

    _POST_IMPORT = {
        "acestep.training.dataset_builder_modules.preprocess_context": _fix_context_latents,
        "fastapi.encoders": _fix_json,
    }
    _POST_IMPORT["acestep.training.configs"] = _lean_training_workers
    _POST_IMPORT["acestep.training.trainer"] = lambda m: (_bf16_frozen_base(m), _nan_trace(m), _train_memory_report(m))
    _POST_IMPORT["acestep.api.train_api_runtime"] = _serialize_model_moves
    if os.environ.get("MIRAI_LEAN_LOAD", "1") != "0":
        _POST_IMPORT["acestep.llm_inference"] = _lean_planner
    if os.environ.get("MIRAI_INT8") == "on":
        _POST_IMPORT["acestep.core.generation.handler.init_service_orchestrator"] = _int8_weights

    class _MiraiPostImport(importlib.abc.MetaPathFinder):
        """Runs a fix right after a module loads, before anything imports names from it."""

        def find_spec(self, name, path, target=None):
            fix = _POST_IMPORT.get(name)
            if fix is None:
                return None
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(name, path, target)
                if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    orig_exec = spec.loader.exec_module

                    def exec_module(module, _orig=orig_exec, _fix=fix):
                        _orig(module)
                        try:
                            _fix(module)
                        except Exception as exc:  # never break ACE-Step
                            print(f"[mirai] Fix for {module.__name__} failed: {exc}", flush=True)

                    spec.loader.exec_module = exec_module
                    return spec
            return None

    sys.meta_path.insert(0, _MiraiPostImport())
