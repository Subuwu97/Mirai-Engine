# Mirai Engine

A small Node server for the **GPU machine**, the companion to [Mirai Music](https://github.com/Subuwu97/mirai-music). It installs, configures and supervises ACE-Step 1.5, with its own **web dashboard**: open the engine's address in a browser and unlock it with the token. You can also manage it from Mirai Music → ⚙ Settings → **Engine (GPU)**.

- No npm dependencies. Run `node server.js` (Node 20.12+).
- Needs **git** and an **NVIDIA driver** (for `nvidia-smi` GPU stats). It installs **uv** automatically if it's missing.
- About **20 GB** of free disk space for ACE-Step and the model weights.

## Run

```bash
git clone https://github.com/Subuwu97/mirai-engine.git && cd mirai-engine
cp .env.example .env     # optional
npm start                # or: node server.js
```

The log prints:

```
Mirai Engine 0.1.0 on http://0.0.0.0:8010
Engine token: xxxxxxxxxxxx   ← paste this into Mirai Music → Settings → Engine
```

Open `http://<this-machine>:8010` (or the address Hexaris gives the app) and paste the token to unlock the dashboard. The token is saved in `engine-data/state.json`. Set `ENGINE_TOKEN` to choose your own.

**On Hexaris:** deploy this repo as a Node app with start command `node server.js`. It uses the port Hexaris assigns (`PORT`). In Mirai Music, enter the address Hexaris gives the app, not `:8010`. Keep `engine-data/` on persistent storage, because that's where ACE-Step and its models are installed. Or set `ACE_DIR` to a folder on your big drive, e.g. `/mnt/Fukuoka/ACE-Step-1.5`.

## What it does

| | |
|---|---|
| Install / Update | installs uv if needed → `git clone` (or `git pull`) → `uv sync` → writes ACE-Step's `.env` |
| Model settings | DiT + LM model, optional second DiT, port, listen address (0.0.0.0 by default), API key, written to `.env` and passed to the process |
| Run | `uv run acestep-api`, health-checked, auto-start on boot, auto-restart on crash with backoff |
| Web UI | `uv run acestep` on port 7860 (Gradio) for LoRA training |
| Status | GPU name, VRAM, usage and temperature; free disk space; install state; live logs (last 3000 lines) |

## Options (`.env` or environment)

| Variable | Default | |
|---|---|---|
| `PORT` / `ENGINE_PORT` | `8010` | engine port (`PORT`, if your host sets it, wins) |
| `ENGINE_HOST` | `0.0.0.0` | listen address |
| `ENGINE_DATA` | `./engine-data` | state + default ACE-Step location |
| `ENGINE_TOKEN` | auto | bearer token the app uses |
| `ACE_DIR` | `$ENGINE_DATA/ACE-Step-1.5` | where ACE-Step is cloned |
| `ACE_REPO` | official GitHub repo | |
| `UV_PATH`, `GIT_PATH` | auto-detected | |

## Security

Every endpoint except `/health` needs the token. Keep the port inside your Tailscale network rather than exposing it to the internet: anyone with the token can start and stop processes on that machine. The Mirai Music server talks to the engine for you, so the token never reaches the browser.
