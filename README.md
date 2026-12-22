# Mirai Engine

A small Node server for the **GPU machine**, the companion to [Mirai Music](https://github.com/Subuwu97/mirai-music). It installs, configures and supervises ACE-Step 1.5 (and, optionally, local chat models with Ollama and Open WebUI), with its own **web dashboard**: open the engine's address in a browser and unlock it with the token. You can also manage it from Mirai Music → ⚙ Settings → **Engine (GPU)**.

- No npm dependencies. Run `node server.js` (Node 20.12+).
- Needs **git** and GPU drivers: **NVIDIA** (CUDA) or **AMD Radeon** (ROCm). It installs **uv** automatically if it's missing.
- About **20 GB** of free disk space for ACE-Step and the model weights.

## Run

```bash
git clone https://github.com/Subuwu97/mirai-engine.git && cd mirai-engine
cp .env.example .env     # optional
npm start                # or: node server.js
```

Then open `http://<this-machine>:8010` (or the address Hexaris gives the app) and **create the engine account** with a username and password. Use the same login in Mirai Music → ⚙ Settings → **Engine (GPU)**.

**Accounts**
- **First-run setup** stays open for **30 minutes** after the engine starts, so nobody else on the network can claim it later. If you miss it, restart the engine, or use the engine token from the log.
- **Or create the first account automatically** by setting `ENGINE_ADMIN_USER` and `ENGINE_ADMIN_PASSWORD` (handy in Hexaris).
- **More people and password changes** are in the dashboard's **Engine accounts** card.
- **Storage and limits:** passwords are stored as scrypt hashes in `engine-data/state.json`. Sessions are HTTP-only cookies that last 14 days, and logins are limited to 10 failed tries per 10 minutes.
- **The API token** is still printed in the log and still works for scripts and older Mirai Music versions. Mirai Music fetches it for you when you connect with a username and password (`POST /auth/token`). Set `ENGINE_TOKEN` to choose your own.

**On Hexaris:** deploy this repo as a Node app with start command `node server.js`. It uses the port Hexaris assigns (`PORT`). In Mirai Music, enter the address Hexaris gives the app, not `:8010`. Keep `engine-data/` on persistent storage, because that's where ACE-Step and its models are installed. Or set `ACE_DIR` to a folder on your big drive, e.g. `/mnt/Fukuoka/ACE-Step-1.5`.

## Windows 🪟

Double-click **`start-engine.bat`**. It:
- offers to install **Node.js** (20+) and **Git** with winget if they're missing; the engine installs `uv` and Python itself
- loads `.env` (PORT, ENGINE_DATA, …), starts the engine, and opens the dashboard at `http://localhost:8010`
- restarts the engine if it crashes; close the window or press Ctrl+C to stop

More options (from PowerShell in this folder, or after the `.bat`):

| | |
|---|---|
| `.\start-engine.ps1 -Port 8020` | use another port |
| `.\start-engine.ps1 -OpenFirewall` | let Mirai Music on other PCs connect (opens the dashboard port, ACE-Step's 8001 and Open WebUI's 8080 on private networks; asks for admin) |
| `.\start-engine.ps1 -InstallStartup` | start hidden whenever you sign in (Task Scheduler), logging to `engine.log` |
| `.\start-engine.ps1 -RemoveStartup` | undo that |
| `stop-engine.bat` / `.\start-engine.ps1 -Stop` | stop the engine **and** the model processes it started |

**Using the GPU PC from another machine** (firewall limited to your network and Tailscale, start at boot, pointing Mirai Music at it): see [docs/windows-remote-gpu.md](docs/windows-remote-gpu.md).

**GPU support on Windows:** NVIDIA cards work as on Linux. For AMD Radeon RX 7000/9000 cards, **WSL2** (below) is the tested route. The engine can now also install AMD's ROCm PyTorch on native Windows 11 (Adrenalin 26.1.1+, Python 3.12, ROCm 7.2), but that route hasn't been tried on a real card yet. On native Windows the engine reads the card's name and memory from Windows itself, so it sizes everything for the card without AMD tools. See Part C of [docs/windows-remote-gpu.md](docs/windows-remote-gpu.md).

## WSL2 (AMD Radeon on a Windows PC) 🐧

Use this for a Radeon RX 7000/9000 card, such as an RX 7900 XTX, on Windows. The engine runs inside Ubuntu on WSL2 and reaches the GPU through `/dev/dxg`.

1. **Windows:** install the latest **AMD Software: Adrenalin Edition** that lists *WSL2* support (see AMD's ROCm-on-WSL compatibility page for your card), then, in PowerShell:
   ```powershell
   wsl --install -d Ubuntu-24.04
   wsl --update
   ```
2. **In Ubuntu (WSL):** install ROCm for WSL by following AMD's guide [*Use ROCm on Radeon GPUs in WSL*](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html). Its exact commands depend on your driver and ROCm version. Check it worked:
   ```bash
   rocminfo | grep -E "Marketing Name|gfx"     # should list your Radeon and e.g. gfx1100
   ```
3. **Node.js, Git and the engine** (inside Ubuntu):
   ```bash
   sudo apt update && sudo apt install -y git curl ffmpeg
   curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash - && sudo apt install -y nodejs
   git clone https://github.com/Subuwu97/Mirai-Engine.git ~/mirai-engine && cd ~/mirai-engine
   node server.js
   ```
   Keep the engine and ACE-Step **inside the Linux file system** (`~/…`), not under `/mnt/c`, where installs are very slow.
4. Open `http://localhost:8010` in Windows, click **Install**, then **Start**. The engine detects WSL. After installing ROCm PyTorch, it swaps in the system ROCm runtime (`/opt/rocm/lib/libhsa-runtime64.so`) as AMD's guide requires. The RX 7900 XTX (gfx1100) needs no GFX override.
5. **Mirai Music on another PC:** WSL2 is reachable through Windows. Either turn on *mirrored networking* (in `%UserProfile%\.wslconfig`, add `[wsl2]` then `networkingMode=mirrored`, then run `wsl --shutdown`), or use the Windows PC's address with port forwarding. Then run `start-engine.ps1 -OpenFirewall` on Windows (or allow ports 8010 and 8001 yourself).
6. **Start automatically:** create a Windows scheduled task that runs `wsl -d Ubuntu-24.04 -- bash -lc "cd ~/mirai-engine && node server.js"` at sign-in.

## What it does

| | |
|---|---|
| Install / Update | installs uv if needed → `git clone` (or `git pull`) → `uv sync` → writes ACE-Step's `.env` |
| Model settings | **✨ Best for this GPU** (Auto picks the audio model, planner and AMD precision that fit), or pick by hand: DiT model, planner (LM, or **None**), optional second DiT (**Swap** loads it on demand, or **Keep both loaded**), port, listen address (0.0.0.0 by default), API key, written to `.env` and passed to the process |
| ACE-Step API key | Made by the engine on first start (and on upgrade to 0.10 if none was set). Mirai Music fetches it with the engine token (`GET /ace-key`), so ACE-Step's port is locked without any copying. **🔑 New key** makes another one; restart the model to use it |
| Run | `uv run acestep-api`, health-checked, auto-start on boot, auto-restart on crash with backoff |
| Web UI | `uv run acestep` on port 7860 (Gradio) for LoRA training |
| Cover art | on-demand image model (diffusers) for Mirai Music's Cover Studio, one request at a time, unloads when idle |
| Video clips | optional: Wan 2.2 TI2V-5B turns a cover picture into a few seconds of motion for Mirai Music's music videos, with RAM offload on small cards |
| Chat models | optional: Ollama for local text/chat models (sharing the GPU with the music model), Open WebUI as a chat app, and an OpenAI-compatible API for other apps |
| Status | GPU name, VRAM, usage and temperature (nvidia-smi or rocm-smi); free disk space; install state; live logs (last 3000 lines) |

## AMD Radeon (ROCm)

The engine detects AMD cards (`rocm-smi`), or you can pick **GPU type → AMD Radeon (ROCm)** in the dashboard. ACE-Step's normal `uv run` installs CUDA PyTorch and would overwrite ROCm, so for AMD the engine instead:

1. creates a Python 3.12 environment (`.venv` on Linux, `venv_rocm` on Windows),
2. installs ROCm PyTorch (Linux: the newest build that installs, trying rocm7.1, then 7.0, 6.4 and 6.3, or the index you set; Windows: AMD's ROCm SDK and PyTorch wheels from repo.radeon.com, as named in ACE-Step's `requirements-rocm.txt`, then the rest of that file),
3. installs ACE-Step's ROCm requirements (`requirements-rocm-linux.txt`), then ACE-Step itself with `--no-deps`. ACE-Step's `pyproject.toml` pins a CUDA PyTorch build on Linux, so the engine never lets uv resolve it,
4. checks that PyTorch can see the GPU,
5. runs `python acestep/api_server.py` with `ACESTEP_LM_BACKEND=pt` and `MIOPEN_FIND_MODE=FAST`.

**No GPU tools needed.** On HexOS/TrueNAS and similar systems without `rocm-smi`, the engine finds Radeons through the kernel driver (`/dev/kfd`, `/sys/class/drm`). ROCm PyTorch brings its own runtime libraries. The user running the engine must be able to open `/dev/kfd`, so add it to the `render` and `video` groups if the dashboard says otherwise.

**`/dev/kfd` missing?** If the dashboard can see your card but says `/dev/kfd` is missing, the app is running in a container or sandbox. Check on the host with `ls -l /dev/kfd /dev/dri`. If they exist there, pass them through to the app:
- Docker: `--device /dev/kfd --device /dev/dri --group-add video --group-add render`
- systemd: allow the devices (`DeviceAllow=/dev/kfd rw`, `DeviceAllow=/dev/dri rw`) and don't use `PrivateDevices=yes`

Built-in Ryzen graphics are ignored, and the model is pinned to the discrete card using ROCm's own GPU order.

**"Operation not permitted" during install?** Some NAS datasets (e.g. TrueNAS/HexOS shares with restricted ACLs) refuse `chmod`, which breaks Python package builds. The engine avoids builds on AMD (ACE-Step and nano-vllm load from source through `PYTHONPATH`) and retries uv with its cache in the system temp folder. If it still happens, point `ACE_DIR` at a dataset with ACL mode *passthrough* or a plain POSIX dataset.

**Several AMD cards?** One GFX override applies to every visible card, so the engine pins the model to one card (`HIP_VISIBLE_DEVICES`), the biggest by default. You can choose another under *Which AMD GPU runs the model*.

**GFX override** (picked automatically for known cards): RDNA3 cards need it: `11.0.0` for RX 7900 XT/XTX and RX 9070 XT, `11.0.1` for RX 7800/7700 XT, `11.0.2` for RX 7600, and RX 6000 cards (e.g. 6700 XT) commonly use `10.3.0`. You can change it in Model settings. ROCm drivers must already work on the machine (`rocm-smi` should list the card). Windows ROCm needs Python 3.12, which the engine fetches through uv. The Windows ROCm route is less tested than Linux.

Switching GPU type later? Stop the model, save the new type, then click **Reinstall**.

## Cover art model 🎨

Mirai Music's **Cover Studio** asks the engine for artwork. The engine runs a small image server (`image_server.py`, Python standard library + diffusers) inside ACE-Step's Python environment, so it reuses the same CUDA or ROCm PyTorch:

- **Starts on demand** when Mirai Music requests a cover. It loads the model for the first image (the first time downloads about 7 GB from Hugging Face) and **unloads it after 10 idle minutes** (configurable).
- **Low-VRAM mode** (automatic on cards under 14 GB, e.g. an RX 6700 XT) keeps only the active part of the model on the GPU. That's slower, but it leaves room for the music model.
- **On cards under 14 GB** the cover-art model unloads **1 minute** after the last cover instead of waiting for the idle time, so the next song has the GPU back.
- **On bigger cards whose music setup leaves no room for it** (about 8 GB; for example XL SFT + planner 1.7B on a 24 GB card), it unloads **a few seconds** after the last cover. Keeping both loaded would go over the card, and on Windows the driver quietly moves the overflow into system RAM: RAM fills up and loading and making songs get many times slower.
- **If the GPU runs out of memory** while the cover-art model is loaded, the engine unloads cover art first (Mirai Music retries the song) instead of moving the music model to RAM.
- **Default model:** `cagliostrolab/animagine-xl-4.0`, anime-focused and licensed under CreativeML Open RAIL++-M, which permits commercial use. Alternatives are SDXL 1.0 or any Hugging Face model in diffusers format.
- **Install** adds `diffusers`, `accelerate` and `safetensors` (also re-added after an Update). The server listens on 127.0.0.1 only; Mirai Music reaches it through the engine's signed-in API (`POST /image/generate`, `GET /image/jobs/:id`).

## Video clips (Wan 2.2) 🎬

Optional, and off until you turn it on. Mirai Music's music-video tool can ask the engine to turn each cover picture into a short moving clip (instead of a still picture with a slow zoom). The engine runs `video_server.py` (standard library + diffusers) around **[Wan 2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers)** (Apache 2.0) inside ACE-Step's Python environment.

To turn it on: dashboard → **🎬 Video clips** → tick **Allow Mirai Music to make animated clips** → **Save** → **⤓ Install support** (adds a newer diffusers, ftfy and imageio-ffmpeg). The model itself, about 30 GB, downloads with the first clip.

- **Memory tiers** (Auto picks from the card): *everything on the GPU* on 40 GB+ cards; *one part at a time* on 16 GB+ cards (e.g. RX 7900 XTX); *stream from system RAM* on 8–16 GB cards (e.g. RX 6700 XT). The RAM tiers need about **32 GB of system RAM**. The video decoder works in tiles in every tier, which keeps its peak down.
- **Sizes:** Fast 640×352, 2 s of video, 20 steps · Standard 960×544, 3.4 s, 30 steps · Best 1280×704, 5 s, 50 steps (Wan's native 720p). 9:16 and 1:1 have matching sizes.
- **Time and VRAM** for each size show on the dashboard and in Mirai Music. They start as a guess for the card and switch to what this machine measured after the first clips. First guesses: RX 7900 XTX about 1 min (Fast) to 25 min (Best) per clip; RX 6700 XT about 2 min (Fast) to over an hour (Best). Use Fast on small cards.
- **Sharing the GPU:** on cards under 32 GB the music model waits (after the song it's making) while clips are made, and starts again by itself about 15 seconds after the last clip. Mirai Music holds new songs during that time. Style training goes first: clips wait for it. The cover-art model is unloaded before clips.
- **Out of memory:** a clip that runs out of GPU memory is made again at the Fast size, streamed from RAM. If that fails too, Mirai Music uses the still picture for that part of the video.
- **AMD:** runs in bfloat16 where the card supports it (float16 can turn frames black). If clips crawl on an older card, set `VID_DTYPE=float16` in the engine's `.env` and compare.
- **API** (token or dashboard session): `POST /video/clips?prompt=&quality=fast|standard|best&aspect=16:9|9:16|1:1&seed=` with the picture as the request body (25 MB max) → `{ jobId, estimate }`; `GET /video/jobs/:id` (status, progress, what it waits for); `GET /video/jobs/:id/file` (the mp4, kept for two hours); `POST /video/cancel` (drops waiting clips); `POST /video/install`, `POST /video/stop`.

## GPU memory 🧠

**Model settings → GPU memory:**
- **Auto** (default): starts on the GPU. If the GPU runs out of memory, the engine moves more work to system RAM/CPU by itself and restarts the model, one step per out-of-memory error:
  1. **GPU**: ACE-Step defaults
  2. **GPU + RAM**: models wait in system RAM and move to the GPU only while they work
  3. **GPU + CPU planner**: the planner (LM) runs on the CPU, and the GPU only makes the audio
  4. **CPU only**: always works, but a song takes many minutes

  The dashboard shows the current step, and **Try GPU-only again** resets it. Saving new model settings also resets it. Mirai Music retries songs that failed from running out of memory (up to 3 times).
- **Save memory:** always step 2.
- **Keep everything on the GPU:** fastest, for 20 GB+ cards. Never steps down.

**Silent songs on AMD:** ACE-Step can produce invalid values (NaN) while turning the music into sound on some AMD setups, so the song saves but is silent. **Decode audio on → Auto** handles it: when Mirai Music reports a silent song, the engine moves audio decoding to the CPU and Mirai Music regenerates it. Decoding on the CPU adds a little time per song. You can also set it to CPU by hand.

**Static instead of music:** on some ROCm setups, PyTorch's fast fused attention kernels return garbage instead of failing, so songs come out as noise. **🩺 Test GPU** runs matrix multiply, attention (each kernel), convolutions and normalisation on the GPU, compares them with the CPU, and turns on the fix it finds. **Attention kernels → Auto** does this by itself when Mirai Music reports a static song: it switches to **safe attention** (fused kernels off via `pyhooks/sitecustomize.py`, plus no flash-attn), restarts the model, and Mirai Music regenerates. If even basic math fails the test, the ROCm PyTorch build doesn't fit the GPU or driver. In that case, Reinstall for AMD with another ROCm index (e.g. `rocm6.3`).

**AMD precision:** **Auto** (default) picks float32 or bfloat16 as described below. By hand: ACE-Step's own default on AMD is **float32**. That's safe, but it uses twice the memory, so even turbo needs about 9–10 GB. **float16** halves that. **bfloat16** (opt-in, untested) also halves it and keeps float32's range, so it's less likely to overflow into silence; RX 7000 cards and newer support it. If songs come out silent or fail with NaN errors in float16 or bfloat16, go back to float32; the automatic fix for silent songs does that by itself.

**Audio model weights → INT8** (opt-in, untested on AMD): loads the audio model's weights as 8-bit integers with torchao, about half its GPU memory, with a small loss in quality. It needs torchao, which AMD's native Windows build can't run; where it's missing, ACE-Step logs a warning and loads full weights. Style training always uses full weights.

**"cannot import name 'group' from 'torch.distributed'" on native Windows AMD:** AMD's Windows PyTorch is built without `torch.distributed` (the multi-GPU part of PyTorch). Every ACE-Step music model loads a quantizer library (`vector_quantize_pytorch`) that imports it anyway, so the model failed to load. Since 0.12 the engine's Python hook (`pyhooks/sitecustomize.py`) adds harmless stand-ins when a PyTorch build has no `torch.distributed`: one GPU, no process group. The model log says *added stand-ins so the music model can load* when it happens. Builds that have `torch.distributed` (Linux, WSL, NVIDIA) are left alone. Nothing to reinstall: the hook runs every time the model starts.

**Who is using the GPU?** If an out-of-memory error says most of the GPU is used "by another program", list everything holding the AMD GPU:

```bash
for p in /proc/[0-9]*; do sudo ls -l $p/fd 2>/dev/null | grep -q -E 'kfd|renderD' && echo "$(basename $p): $(tr '\0' ' ' < $p/cmdline | cut -c1-120)"; done
```

Before style training, the engine unloads the cover-art model and stops leftover model processes by itself.

**Leftover processes:** if the engine was killed (RAM, crash), an old model process can survive and keep the GPU full, so even the smallest model then runs out. The engine now stops such leftovers before every start. **🧹 Free GPU memory** does it on demand, and the log names anything else using the GPU.

**✨ Best for this GPU** (default since 0.12): the audio model, the planner, AMD precision and GPU memory are on **Auto**, and the engine picks the best-sounding setup that fits the card the music model runs on. It weighs, most important first: the audio model (XL SFT sounds best), having a planner at all, keeping everything on the GPU, two takes per song (one on 12 GB cards and smaller), a bigger planner, and on AMD float32 over bfloat16. The sizes come from ACE-Step's own table, with 10% kept free (and another half GB on Windows, where the desktop shares the card), because on Windows a setup that doesn't fit borrows system RAM and gets many times slower instead of failing.

| GPU | Auto picks |
|---|---|
| RX 7900 XTX / 24 GB AMD | `acestep-v15-xl-sft`, bfloat16, planner 1.7B, all on the GPU, 2 takes |
| 24 GB NVIDIA | `acestep-v15-xl-sft`, planner 1.7B, all on the GPU, 2 takes |
| 32 GB+ | `acestep-v15-xl-sft`, planner 4B, 2 takes (float32 on AMD from 40 GB) |
| 16 GB | `acestep-v15-xl-sft`, planner 0.6B, 1 take |
| 12 GB | `acestep-v15-sft`, planner 0.6B, 1 take |
| 8 GB | `acestep-v15-turbo`, planner 0.6B, models wait in RAM |
| under 7 GB | `acestep-v15-turbo`, no planner (Custom mode only in Mirai Music) |
| unknown | ACE-Step's own choice |

**bfloat16 on AMD:** on a 24 GB card XL only fits next to a planner in bfloat16, so Auto uses it there. bfloat16 is how ACE-Step's weights are stored and what NVIDIA cards always run, but songs in bfloat16 on AMD are less tested than float32. If a song comes out silent or as static, the engine switches Auto to float32 for good (the first fix it tries), re-plans around it (on 24 GB: `acestep-v15-sft` with planner 1.7B), restarts the model and Mirai Music makes the song again. **Try GPU-only again** lets Auto try bfloat16 once more.

Anything you pick by hand is kept, and Auto chooses the rest around it (pick planner 4B, and Auto still fits the audio model around it). **✨ Best for this GPU** in Model settings puts everything back on Auto. Installs from before 0.12 move to Auto once on first start; the first model start logs what they had, so you can pick those again by hand. Mirai Music reads the plan too: its takes, song quality and video clip quality default to what suits the card.

The dashboard shows what Auto picked and why. **None** turns the planner off: Mirai Music then hides Simple mode, Thinking, Auto-enhance, ✍ lyrics and 🎲 Inspire, since they all need it. An install that was saved on the old default (LM 1.7B) moves to Auto on first start; pick 1.7B again by hand to keep it.

**Second audio model → Swap** (default since 0.9): instead of keeping two audio models on the GPU, ACE-Step loads the one a song asks for and unloads the other (`ACESTEP_ON_DEMAND_MODEL_LOAD`, one song at a time). Switching costs a load (seconds to a minute), so keep songs on one model when you can. **Keep both loaded** is the old behaviour, for 24 GB+ cards.

For a **12 GB card**: `acestep-v15-turbo` (or `sft`), planner Auto (0.6B), second model on Swap. XL needs 16 GB+ in practice. The cover-art model shares the GPU too.

## If the engine restarts while generating (RAM) 🧯

If the dashboard disconnects mid-song and the model is off afterwards, the system ran out of **RAM** (not VRAM), and Linux killed the process. Under systemd (Hexaris), the default `OOMPolicy=stop` then restarts the **whole** service. Since 0.5.2:
- sign-ins survive restarts (stored hashed in `engine-data/sessions.json`)
- the model process is marked as the one to kill first, so the engine itself stays up and restarts the model
- the dashboard shows RAM free, any service memory limit, and why the last run ended

On Hexaris, add these lines to the same drop-in you made for the GPU. They let a killed model leave the engine running, and **cap** the engine so it can never starve the rest of the server (adjust 12G to your RAM minus about 4 GB):

```bash
sudo tee -a /etc/systemd/system/hexaris-node-mirai-engine.service.d/gpu.conf >/dev/null <<'CONF'
OOMPolicy=continue
MemoryHigh=11G
MemoryMax=12G
CPUWeight=20
CONF
sudo systemctl daemon-reload && sudo systemctl restart hexaris-node-mirai-engine
```

Don't use `MemoryMax=infinity`: the engine can then take all of the server's RAM, and Hexaris and SSH stop responding.

**Built-in protection (0.7.1+):**
- the model runs at low priority (nice 15) and uses at most half the CPU cores (`ENGINE_CPU_SHARE`, default 0.5)
- a RAM guard stops the model when free RAM drops below about 6% (at least 1 GB)
- Auto memory mode only steps down as far as *GPU + RAM*. The CPU modes are only used when picked by hand.
- after an unexpected stop, the model isn't auto-started on the next boot
- **safe mode:** create `engine-data/safe-mode` (or set `ENGINE_SAFE_MODE=1`), and the engine starts without starting the model

Check what happened last time: `journalctl -u hexaris-node-mirai-engine -n 80` and `sudo dmesg -T | grep -i -E "oom|killed process"`.

**Style training on Windows** (since 0.12.5) loads its data in the main process instead of 4 worker processes. On Windows each worker is a new Python with PyTorch loaded again (about 2 GB each), which ran 16 GB PCs out of RAM at the first training step. `MIRAI_TRAIN_WORKERS=<n>` sets the number yourself.

**Low-RAM planner load** (on by default since 0.12.2, `MIRAI_LEAN_LOAD=0` turns it off): ACE-Step loads the planner (LM) at full float32 size in system RAM before shrinking it, about 7 GB for the 1.7B planner. The engine's Python hook loads it at its final precision straight onto the GPU instead, which keeps loads from swapping to disk on 16 GB PCs.

How much RAM the model needs: about 8–10 GB with turbo + LM 0.6B, and more with **Save memory** (models wait in RAM) or bigger LMs. With 16 GB total, use GPU memory **Auto**, LM 0.6B, and keep the cover-art model unloaded. Adding swap (8–16 GB) also prevents hard kills.

## "Finished but returned no audio" 🎧

ACE-Step saves MP3 by running the `ffmpeg` program. If the machine has no ffmpeg, the save fails, and ACE-Step still reports the job as done, with no file. Since 0.7.2 the engine checks before starting the model. If ffmpeg is missing, it installs a private copy (`imageio-ffmpeg`) into ACE-Step's environment and puts it on the model's PATH. Mirai Music also retries such a song once in FLAC (which doesn't need ffmpeg) and converts it back to MP3. You can also just run `apt install ffmpeg` on the server.

FLAC/WAV have the same problem in a different place: recent torchaudio needs the separate `torchcodec` package for `torchaudio.save`, which ROCm installs don't include. Since 0.7.3 the engine's Python hook (`pyhooks/sitecustomize.py`, `MIRAI_SAFE_AUDIO_SAVE=1`) falls back to `soundfile` (and ffmpeg for Opus/AAC) with the audio moved to the CPU, so every format saves. `torchaudio.load` has the same problem (training data, reference audio, covers), so the hook also falls back to soundfile, and to ffmpeg for M4A/Opus/AAC.

## Style training (LoRA) 🧬

Mirai Music's **My styles** tab trains a LoRA on your own songs here. Each job:

1. receives the songs plus side files (`.caption.txt` style tags, `.lyrics.txt`, `.json` BPM/key/language) into `ACE-Step-1.5/mirai_styles/<id>/audio/`. ACE-Step only accepts paths inside its own folder.
2. runs ACE-Step's `/v1/dataset/scan` → `/v1/dataset/preprocess_async` → `/v1/training/start`, and polls progress, loss and ETA.
3. keeps the adapter in `mirai_styles/<id>/lora/final` (or the newest checkpoint if stopped early) and deletes the encoded tensors to free disk.

Notes:
- For training, the engine restarts the model in **training mode**: everything on the GPU (ACE-Step's training prep mixes up CPU and GPU parts when models are offloaded to RAM) and no planner model. Afterwards it switches back to normal. On 8–12 GB AMD cards, set AMD precision to **float16** first. Clips (video) wait while a style trains; if a clip is being made, training starts right after it.
- The **music model must be running** (training uses it), and song generation pauses while training. One job trains at a time; others queue.
- Expect roughly 30 minutes to a few hours on a 12–24 GB GPU, depending on epochs and song count. 8–20 songs that sound alike work best.
- On AMD, training runs through the same ROCm PyTorch. It works on RDNA2/3, but slower than NVIDIA.
- API (token or dashboard session): `GET/POST /train/jobs`, `PUT /train/jobs/:id/file?name=`, `POST /train/jobs/:id/start|stop`, `GET/DELETE /train/jobs/:id`.
- If the engine restarts mid-training, the job is marked failed. Retry it from Mirai Music.

## Chat models (Ollama) and Open WebUI 💬

Besides the music model, the engine can run **local text and chat models** with [Ollama](https://ollama.com), and **[Open WebUI](https://openwebui.com)**, a ChatGPT-style web app for them. Both are optional and work without ACE-Step installed. Dashboard → **💬 Chat models** and **🌐 Open WebUI**.

**Ollama**
- **⤓ Install Ollama** downloads Ollama's portable package into `engine-data/ollama` (no installer, no root or admin): `ollama-linux-amd64.tar.zst` on Linux, `ollama-windows-amd64.zip` on Windows, plus AMD's ROCm package on Radeon machines. **Update** does the same with the newest version. It uses the same AMD card and GFX override as the music model. Vulkan (Ollama's extra Radeon support) stays on unless you turn it off.
- **Already have Ollama?** If an Ollama is already running on the port (the Windows app or a Linux service), the engine uses that one as it is and shows *Running (outside the engine)*. One on the `PATH` is used if the engine hasn't downloaded its own.
- **Models:** pick one in the **🧭 Model guide** (below) or type any name from [ollama.com/library](https://ollama.com/library), e.g. `qwen3.5:9b`, `gemma4:12b`, `gpt-oss:20b`, or `hf.co/<user>/<repo>:<quant>`. Models are stored in `engine-data/ollama-models`, or a folder you set (e.g. `/mnt/Fukuoka/ollama-models`).
- **Radeons: ROCm or Vulkan.** *GPU backend* is Auto by default: ROCm first, and if a model never starts through ROCm (Ollama's Linux ROCm libraries are ROCm 7 and hang on an older kernel driver, which shows as *timed out waiting for llama-server to start*), the engine switches the chat models to **Vulkan** by itself, restarts Ollama and says so in the log. Choosing Auto again later lets ROCm try again (e.g. after a driver update). You can also pick ROCm, Vulkan or CPU only.
- **Longer context:** *Context length* sets it for every model (Open WebUI can set it per model). Context takes GPU memory; *Conversation memory: Compact (q8_0)* fits about twice as much in the same memory with no real quality loss, *Smallest (q4_0)* about four times.
- **Slow first loads:** the engine lets a model take up to 15 minutes to load (Ollama's own limit is 5), for big models on a hard disk or split into RAM. *Wait for a model to load* changes it.
- **Small cards:** a model that doesn't fit is put partly on the GPU and partly in system RAM by Ollama itself. It runs, just slower. On cards under 20 GB the engine keeps one model loaded and one request at a time.
- **Listens on 127.0.0.1 by default.** Ollama has no sign-in, so other machines and apps reach it through the engine (below). *Let other machines reach Ollama directly* opens it to the network; only use that on a trusted network.

**🧭 Model guide** (dashboard): what to install for each kind of job, judged for this machine's GPU and RAM, with ⭐ on the best pick (the biggest model that fits on the GPU, or the smallest that runs at all):

| Kind | Models | Runs in |
|---|---|---|
| 💬 General questions | `qwen3.5:4b`, `qwen3.5:9b`, `gemma4:12b`, `gemma4:26b`, `qwen3.5:27b` | Ollama |
| 🧑‍💻 Coding | `qwen2.5-coder:7b`, `qwen3.6:27b`, `qwen3-coder:30b` | Ollama |
| 👁 Pictures in, text out | `gemma4:e4b`, `gemma4:12b`, `qwen3.6:27b` | Ollama |
| 🧠 Thinking / reasoning | `qwen3.5:9b`, `gpt-oss:20b`, `qwen3.6:35b` | Ollama |
| ⚡ Quick & tiny | `qwen3.5:0.8b`, `qwen3.5:2b` | Ollama |
| 📚 Documents (search) | `qwen3-embedding:0.6b`, `qwen3-embedding:4b` (for Open WebUI's document search) | Ollama |
| 🎨 Image generation | Animagine XL 4.0, SDXL 1.0 (**Use for covers** switches the cover-art model) | the cover-art model |
| 🎬 Video generation | Wan 2.2 TI2V-5B (**Turn on & install**) | the clip model |

Each model says whether it fits on the GPU, would be split into system RAM (or, for pictures and video, run in low-VRAM / RAM-streaming mode), or is too big, and whether it also fits next to the running music model. Image and video generation stay in the engine's own diffusers models rather than Ollama, whose image generation is still experimental and not for AMD. `GET /llm/guide` returns the same list.

**Sharing the GPU with the music model** (*Share the GPU*: Auto by default)
- Before the music model starts, the chat model is unloaded if the two don't fit on the card together.
- Before **video clips** or **style training**, the chat model is always unloaded (unless set to Never).
- If the GPU runs out of memory while a chat model is loaded, the engine unloads the chat model first (before cover art, and before moving the music model to RAM). Mirai Music retries the song.
- The next chat loads the model again by itself (a few seconds once it's downloaded). *Always* gives the GPU back first every time; *Never* is for big cards.
- Chats during style training or clips can still load a model; the log warns when that happens.

**Open WebUI**
- **⤓ Install Open WebUI** makes its own Python 3.12 environment with uv in `engine-data/open-webui/venv` and installs the **CPU** build of PyTorch first (Open WebUI only uses it for document search), so it's a few GB and never takes GPU memory. Chats and settings live in `engine-data/open-webui/data`.
- It starts on port **8080** (changeable) and talks to the engine's Ollama. **The first account you create in it becomes its admin.** New sign-ups are off unless you allow them; people who sign up wait for your approval in Open WebUI.
- The first start takes a minute or two (it sets up its database and downloads a small search model).
- Windows: `start-engine.ps1 -OpenFirewall` also opens 8080 for other PCs.

**Using the models from other apps** (Mirai Music, your own apps, scripts): the engine forwards an **OpenAI-compatible API** at `http://<engine>/llm/v1` (and Ollama's own API at `/llm/api/…`), streaming included. Send the engine's API token as `Authorization: Bearer <token>`:

```bash
curl http://gpu-pc:8010/llm/v1/chat/completions -H "Authorization: Bearer $ENGINE_TOKEN" -H "Content-Type: application/json" \
  -d '{"model":"qwen3.5:9b","messages":[{"role":"user","content":"Write three song titles about rain"}]}'
```

API (token or dashboard session): `GET /llm/status`, `POST /llm/install|start|stop|restart`, `GET /llm/models` (installed, loaded, suggestions), `GET /llm/guide` (the model guide), `POST /llm/pull {name}` (progress in `/llm/status` → `pulls`), `POST /llm/delete {name}`, `POST /llm/unload {name?}`, `POST /webui/install|start|stop|restart`.

## Options (`.env` or environment)

| Variable | Default | |
|---|---|---|
| `PORT` / `ENGINE_PORT` | `8010` | engine port (`PORT`, if your host sets it, wins) |
| `ENGINE_HOST` | `0.0.0.0` | listen address |
| `ENGINE_DATA` | `./engine-data` | state + default ACE-Step location |
| `ENGINE_TOKEN` | auto | API token (scripts / Mirai Music) |
| `ENGINE_ADMIN_USER`, `ENGINE_ADMIN_PASSWORD` | – | create the first account on start |
| `ENGINE_SETUP_MINUTES` | `30` | how long first-run setup stays open |
| `ACE_DIR` | `$ENGINE_DATA/ACE-Step-1.5` | where ACE-Step is cloned |
| `ACE_REPO` | official GitHub repo | |
| `UV_PATH`, `GIT_PATH` | auto-detected | |
| `ENGINE_TEST_MODE` | – | set by the automated tests: the engine leaves other model processes on the machine alone at start |
| `VID_DTYPE` | auto | video clips: `bfloat16` or `float16` instead of picking by the card |
| `ENGINE_VIDEO_EXTERNAL` | – | testing only: use a clip server already running on the video port instead of starting one |
| `ENGINE_SIMULATE_GPU_MB` | – | testing only: pretend there is one GPU with this much memory (MB), to check the Auto planner and small-card behaviour without the card |

## Tests

`npm test` runs the automated tests: the ACE-Step API key (new installs, upgrades, a key set by hand, a new key), the list of AMD wheels for native Windows, reading GPU memory on native Windows (from sample Windows output), video clips (sizes, tiers and estimates, the clip queue and file download, and the out-of-memory retry, against a stand-in clip server), and chat models (Ollama packages, model sizing, Ollama's settings, GPU sharing, and the model, download and OpenAI-style routes against a stand-in Ollama). They start a throwaway engine on a free port with its own data folder, so they don't touch your install or the GPU.

## Security

Every endpoint except `/health`, the dashboard page and the sign-in endpoints needs a signed-in session or the token. Dashboard changes also need the dashboard's own request header, which blocks cross-site form posts. Keep the port inside your Tailscale network rather than exposing it to the internet: anyone with the token can start and stop processes on that machine. The Mirai Music server talks to the engine for you, so the token never reaches the browser.
