# Run the engine on a Windows GPU PC, use it from another machine

This guide sets up **Mirai Engine + ACE-Step on a Windows PC with the strong GPU**, and points **Mirai Music on another machine** (for example Hexaris) at it over your home network or Tailscale.

```
 Mirai Music (Hexaris, laptop…)  ──LAN / Tailscale──▶  Windows GPU PC
                                                        ├─ Mirai Engine   :8010  (dashboard + API, login)
                                                        └─ ACE-Step API   :8001  (music model)
```

Only two ports need to be reachable from the other machine: **8010** and **8001**. Keep everything else (ACE-Step's Gradio UI on 7860, the cover-art server) local to the GPU PC.

## Which route for your card

| GPU | Route | Why |
|---|---|---|
| **NVIDIA** (RTX 20/30/40/50) | **Native Windows** (Part A) | CUDA works on Windows the same as on Linux, and the engine supports it fully. |
| **AMD Radeon RX 7900 XTX** (and other RX 7000/9000) | **WSL2** (Part B), or **native Windows** (Part C, new and not yet tested on a real card) | See below. |

**AMD on Windows, as of December 2026.** AMD now lists the RX 7900 XTX as supported by ROCm 7.2.1 both on native Windows 11 (PyTorch 2.9, Python 3.12 only) and on WSL2 (PyTorch 2.9.1, Ubuntu 22.04/24.04, Adrenalin 26.1.1 or newer). Even so, **WSL2 is the better path today**:

- The engine's WSL2 route is the tested one: it installs ROCm PyTorch, swaps in the system ROCm runtime as AMD's WSL guide requires, and has the GPU test, safe-attention fallback and memory steps that keep songs coming out right.
- The engine's **native Windows AMD install is new** (Part C). It installs AMD's ROCm SDK and PyTorch wheels the way ACE-Step's own guide does, but nobody has run it on a real Radeon yet.
- On native Windows, AMD's PyTorch build has no `torch.distributed`, and the full ROCm stack isn't supported on Windows yet, so some libraries are left out: INT8 weights (torchao) don't work there. The dashboard reads the card's memory from Windows itself (engine 0.11.1 and newer), so the planner, takes and video clips are sized for the card as on Linux.

**Plain Linux** (a dual-boot Ubuntu 24.04) is the fastest and least fiddly for a 7900 XTX, if you're willing to give the GPU PC a Linux partition. Then follow the main README instead of this guide.

---

## Part A: NVIDIA on native Windows

### A1. Prerequisites

Open **PowerShell** (normal, not admin) and run:

```powershell
winget install -e --id OpenJS.NodeJS.LTS
winget install -e --id Git.Git
nvidia-smi
```

- `nvidia-smi` should print your card. If it doesn't, install the current **NVIDIA Game Ready or Studio driver** from nvidia.com and restart.
- **Python:** nothing to install. The engine installs `uv`, and uv fetches the Python version ACE-Step wants.
- **Disk:** about 20 GB free on the drive you install to.

Close and reopen PowerShell so `node` and `git` are on the path, then check:

```powershell
node --version   # v20.12 or newer
git --version
```

### A2. Install the engine

Pick a folder on a big drive (here `D:\mirai`):

```powershell
mkdir D:\mirai; cd D:\mirai
git clone https://github.com/Subuwu97/mirai-engine.git
cd mirai-engine
copy .env.example .env
notepad .env
```

In `.env`, set at least:

```ini
ENGINE_PORT=8010
ENGINE_HOST=0.0.0.0
ENGINE_DATA=D:\mirai\engine-data
# optional: create the dashboard login on first start
ENGINE_ADMIN_USER=subaru
ENGINE_ADMIN_PASSWORD=pick-a-long-password
```

Start it once in a window:

```powershell
.\start-engine.bat
```

The dashboard opens at `http://localhost:8010`. Sign in (or create the account), then:

1. Click **Install** (first time takes a while: ACE-Step plus several GB of models).
2. **Model settings → API key** is already filled in: the engine (0.10 and newer) makes a random key for ACE-Step, because ACE-Step itself has no login. Mirai Music picks it up when it connects to the engine (A5), so there's nothing to copy.
3. Click **Start** and wait for the model to show as running.

To make a random key in PowerShell:

```powershell
-join ((48..57)+(65..90)+(97..122) | Get-Random -Count 40 | % {[char]$_})
```

### A3. Firewall: allow only your LAN and Tailscale

Open **PowerShell as administrator** and run:

```powershell
Remove-NetFirewallRule -DisplayName 'Mirai Engine' -ErrorAction SilentlyContinue
New-NetFirewallRule -DisplayName 'Mirai Engine' -Direction Inbound -Protocol TCP `
  -LocalPort 8010,8001 -Action Allow -Profile Private,Domain `
  -RemoteAddress LocalSubnet,100.64.0.0/10
```

- `LocalSubnet` is your home network; `100.64.0.0/10` is the Tailscale address range. Nothing else can connect.
- Make sure Windows calls your home network **Private**: Settings → Network & internet → your connection → **Private network**. The rule above does nothing on a network marked Public, by design.
- `.\start-engine.ps1 -OpenFirewall` makes a similar rule, but without the address limit; the command above is stricter.
- **Never forward ports 8010 or 8001 on your router.** For access from outside the house, use Tailscale (below).

### A4. Start at boot, without signing in

`.\start-engine.ps1 -InstallStartup` starts the engine when **you sign in**. To start it when the **PC boots**, even with nobody signed in, run this in **PowerShell as administrator** from the engine folder (it asks for your Windows password once, so the task can run while you're signed out):

```powershell
$dir = (Get-Location).Path
$act = New-ScheduledTaskAction -Execute 'powershell.exe' -WorkingDirectory $dir `
  -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$dir\start-engine.ps1`" -Hidden -NoBrowser"
$trg = New-ScheduledTaskTrigger -AtStartup
$set = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
$cred = Get-Credential -UserName "$env:USERDOMAIN\$env:USERNAME" -Message 'Your Windows password, so the engine can run while you are signed out'
Register-ScheduledTask -TaskName 'Mirai Engine (boot)' -Action $act -Trigger $trg -Settings $set `
  -User $cred.UserName -Password $cred.GetNetworkCredential().Password -RunLevel Highest -Force
Start-ScheduledTask -TaskName 'Mirai Engine (boot)'
```

- The script restarts the engine if it crashes, and logs to `engine.log` in the engine folder.
- In the dashboard's Model settings, tick **Start the model automatically when the engine starts** so ACE-Step comes up too.
- Stop everything: `.\stop-engine.bat`. Remove the boot task: `Unregister-ScheduledTask -TaskName 'Mirai Engine (boot)' -Confirm:$false`.
- Set the PC not to sleep: Settings → System → Power → **Sleep: Never** (when plugged in).

### A5. Point Mirai Music at it

Find the GPU PC's address: `ipconfig` (the IPv4 address, e.g. `192.168.1.50`), or its Tailscale name/100.x address. Give it a fixed address in your router so it doesn't change.

From the Mirai Music machine, check you can reach it:

```bash
curl http://192.168.1.50:8010/health        # engine
curl http://192.168.1.50:8001/health        # ACE-Step (answers once the model is running)
```

Then in **Mirai Music → Settings**:

1. **Engine (GPU)**: Engine URL `http://192.168.1.50:8010`, sign in with the engine login, keep **Use this machine for ACE-Step** ticked. Mirai Music sets the ACE-Step address to `http://192.168.1.50:8001` by itself.
2. **Connection**: leave the **API key** empty. Mirai Music gets it from the engine when you connect in **Engine (GPU)**. Only paste one if you run ACE-Step without the engine.

Or, for a server-side setup on Hexaris, set these in Mirai Music's `server/.env` and restart it:

```ini
ENGINE_URL=http://192.168.1.50:8010
ACE_URL=http://192.168.1.50:8001
ACE_API_KEY=the-same-key
```

(You still sign in to the engine once in Settings → Engine (GPU), so Music gets the engine token.)

---

## Part B: AMD Radeon (RX 7900 XTX) with WSL2

The engine runs inside Ubuntu on WSL2 and reaches the card through `/dev/dxg`. Windows forwards the network ports.

### B1. Windows side

1. Install **AMD Software: Adrenalin Edition 26.1.1 or newer** (AMD's WSL support list names the driver for each ROCm release).
2. In **PowerShell as administrator**:

   ```powershell
   wsl --install -d Ubuntu-24.04
   wsl --update
   ```

   Restart if asked, then open **Ubuntu** from the Start menu and create your Linux user.

3. Turn on **mirrored networking**, so the Windows PC's own address (LAN and Tailscale) reaches WSL. Create or edit `%UserProfile%\.wslconfig`:

   ```powershell
   notepad $env:UserProfile\.wslconfig
   ```

   ```ini
   [wsl2]
   networkingMode=mirrored
   memory=24GB          # optional: RAM WSL may use (default is half the PC's RAM)
   ```

   Then: `wsl --shutdown`.

### B2. ROCm inside Ubuntu

In the Ubuntu window, follow AMD's guide **"Use ROCm on Radeon GPUs in WSL"** (rocm.docs.amd.com, Radeon and Ryzen section) for **ROCm 7.2.1**. Its commands depend on the driver version, so take them from that page. Then check:

```bash
rocminfo | grep -E "Marketing Name|gfx"   # should show Radeon RX 7900 XTX and gfx1100
ls -l /dev/dxg                             # must exist
```

### B3. Node, Git and the engine (inside Ubuntu)

```bash
sudo apt update && sudo apt install -y git curl ffmpeg
curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash - && sudo apt install -y nodejs
git clone https://github.com/Subuwu97/mirai-engine.git ~/mirai-engine
cd ~/mirai-engine && cp .env.example .env
node server.js
```

Keep it in the Linux home folder (`~/…`), never under `/mnt/c`, where installs are very slow.

Open `http://localhost:8010` in Windows, create the login, then:

1. **GPU type** should say AMD Radeon (ROCm) and WSL. Click **Install**.
2. **Model settings**: the **API key** is made for you (as in A2). The 7900 XTX needs no GFX override in WSL. With 24 GB, **Keep everything on the GPU** and planner **Auto** (it picks the 1.7B planner) are fine. If songs come out silent or as static, run **Test GPU** in the dashboard.
3. Click **Start**.

### B4. Run it as a service inside WSL

Turn on systemd in WSL once:

```bash
printf '[boot]\nsystemd=true\n' | sudo tee /etc/wsl.conf
```

In Windows: `wsl --shutdown`, then reopen Ubuntu. Now create the service (it restarts the engine if it crashes):

```bash
sudo tee /etc/systemd/system/mirai-engine.service >/dev/null <<EOF
[Unit]
Description=Mirai Engine
After=network-online.target

[Service]
User=$USER
WorkingDirectory=$HOME/mirai-engine
ExecStart=/usr/bin/node server.js
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now mirai-engine
systemctl status mirai-engine --no-pager
journalctl -u mirai-engine -f        # live log, Ctrl+C to leave
```

### B5. Start WSL at Windows boot

WSL only runs while something keeps it open. This task starts Ubuntu at boot and keeps it running. In **PowerShell as administrator**:

```powershell
$act = New-ScheduledTaskAction -Execute 'wsl.exe' -Argument '-d Ubuntu-24.04 --exec sleep infinity'
$trg = New-ScheduledTaskTrigger -AtStartup
$set = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
$cred = Get-Credential -UserName "$env:USERDOMAIN\$env:USERNAME" -Message 'Your Windows password, so WSL can run while you are signed out'
Register-ScheduledTask -TaskName 'Mirai Engine WSL (boot)' -Action $act -Trigger $trg -Settings $set `
  -User $cred.UserName -Password $cred.GetNetworkCredential().Password -RunLevel Highest -Force
Start-ScheduledTask -TaskName 'Mirai Engine WSL (boot)'
```

systemd then starts the engine, and the engine starts ACE-Step if auto-start is on. If the engine doesn't come up after a reboot while signed out, change the trigger to **At log on** (`New-ScheduledTaskTrigger -AtLogOn`) and let Windows sign you in automatically; WSL is less reliable with nobody signed in on some Windows builds.

Also set Sleep to **Never**, as in A4.

### B6. Firewall for WSL (two layers)

With mirrored networking, inbound connections pass the normal Windows firewall **and** the Hyper-V firewall that guards WSL. In **PowerShell as administrator**:

```powershell
# Windows firewall (same as A3)
Remove-NetFirewallRule -DisplayName 'Mirai Engine' -ErrorAction SilentlyContinue
New-NetFirewallRule -DisplayName 'Mirai Engine' -Direction Inbound -Protocol TCP `
  -LocalPort 8010,8001 -Action Allow -Profile Private,Domain `
  -RemoteAddress LocalSubnet,100.64.0.0/10

# Hyper-V firewall for WSL ({40E0AC32-…} is WSL's fixed ID)
New-NetFirewallHyperVRule -Name 'MiraiEngineWSL' -DisplayName 'Mirai Engine (WSL)' -Direction Inbound `
  -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol TCP -LocalPorts 8010,8001
```

Mark the home network as **Private** and don't forward ports on the router, as in A3.

### B7. Point Mirai Music at it

Exactly as A5, using the **Windows PC's** address (with mirrored networking, WSL answers on it).

---

## Tailscale (recommended for anything beyond the house)

1. Install Tailscale on the GPU PC (`winget install -e --id Tailscale.Tailscale`) and on the machine running Mirai Music, and sign both in to the same tailnet.
2. Use the GPU PC's Tailscale name (MagicDNS, e.g. `http://gpu-pc:8010`) or its `100.x` address in Mirai Music.
3. The firewall rules above already allow the Tailscale range (`100.64.0.0/10`) and nothing from the internet.
4. Optional, stricter: in the Tailscale admin console, add an ACL so only the Mirai Music machine may reach ports 8010 and 8001 on the GPU PC.

## Security checklist

- ACE-Step has **no login of its own**, so the engine locks it with an **API key** it makes itself and hands to Mirai Music when Music connects with your engine login. Don't clear it in Model settings.
- The engine dashboard needs your engine login; first-run setup closes 30 minutes after start.
- Firewall rules limited to `LocalSubnet` and `100.64.0.0/10`, **Private** profile only.
- No router port forwards. Use Tailscale for remote access.
- Keep ports 7860 (Gradio training UI) and the cover-art server closed to the network; the steps above never open them.

## Part C: AMD Radeon on native Windows (new, untested)

No WSL, no Ubuntu: the engine and ACE-Step run straight on Windows 11. This follows ACE-Step's own Windows ROCm steps (`requirements-rocm.txt`). It hasn't been tried on a real card yet, so keep Part B as the fallback.

**Needs:** Windows 11, an RX 7000 or RX 9000 series card (the 7900 XTX is on AMD's list; RX 6000 cards aren't, so use WSL2 for those), **AMD Software: Adrenalin Edition 26.1.1 or newer**, and about 15 GB free for the Python packages.

1. Install the driver, restart Windows, then do **A1** (Node.js and Git) and **A2** (get the engine, start it, create the login) exactly as for NVIDIA.
2. In the dashboard: **GPU type → AMD Radeon (ROCm)**, then **Install**. The engine:
   - makes a Python 3.12 environment in `ACE-Step-1.5\venv_rocm` (uv downloads Python 3.12 if needed),
   - installs AMD's ROCm SDK and ROCm PyTorch from `repo.radeon.com` (the wheels that `requirements-rocm.txt` names; ROCm 7.2 today), several GB,
   - installs the rest of `requirements-rocm.txt`, then ACE-Step itself without its CUDA PyTorch,
   - checks that PyTorch sees the card (the log shows `ROCm/HIP: … | GPU visible: True | AMD Radeon RX 7900 XTX`).
3. **Model settings:** the 7900 XTX needs no GFX override. Keep **AMD precision float32** for the first songs. Once songs sound right, you can try **bfloat16** to halve the audio model's memory. Leave **Audio model weights** on **Full**: INT8 needs torchao, which AMD's Windows build can't run.
4. Click **Start**, then **🩺 Test GPU**. If songs come out silent or as static, the same automatic fixes as on Linux apply (CPU decode, safe attention).
   The **GPU** box on the dashboard should show the card's name and size, for example `AMD Radeon RX 7900 XTX · 3.1 / 24.0 GB VRAM`. The engine reads this from Windows (the driver's registry entry for the total, and the same memory counters Task Manager uses for what's in use), so it works without AMD tools. If it says *size unknown*, the install's last step asks PyTorch for the size and uses that instead. With **GPU type** on Auto, an AMD card found this way also picks the AMD install.
5. Firewall, start at boot and Mirai Music: as **A3–A5**.

**If the install says PyTorch can't see the GPU:** update the Adrenalin driver, restart Windows and click **Reinstall**. If it still fails, use WSL2 (Part B); the engine keeps the two installs separate.

## What the engine doesn't do on Windows yet

- **Tested AMD on native Windows:** Part C is new. Report what the install log says if it fails.
- **AMD load and temperature on native Windows:** the dashboard shows the card's name, total memory and memory in use (read from Windows), but not how busy it is or its temperature. With two or more dedicated cards, memory in use shows as unknown, because Windows lists the counters per adapter in a way the engine can't match to a card yet.
- **Boot without sign-in** isn't built into `start-engine.ps1` (its `-InstallStartup` is at sign-in). Use the scheduled task in A4 or B5.
- `-OpenFirewall` opens 8010 and 8001 to any address on Private networks; it doesn't add the LAN/Tailscale limit, or the Hyper-V rule WSL needs.

## Quick troubleshooting

| Symptom | Check |
|---|---|
| Music says the engine is offline | `curl http://<gpu-pc>:8010/health` from the Music machine. If it times out: firewall rule, network marked Public, or (WSL) the Hyper-V rule. |
| Engine OK, ACE-Step offline | The model isn't started (dashboard → Start), or 8001 is missing from the firewall rule. |
| 401 from ACE-Step, or "ACE-Step asks for an API key" in Music | Music has an old key. In Music → Settings → **Engine (GPU)**, connect again; Music fetches the key. Without the engine, copy `ACESTEP_API_KEY` from ACE-Step's `.env` into Settings → Connection. |
| WSL: dashboard works on the PC but not from other machines | `networkingMode=mirrored` missing or WSL not restarted (`wsl --shutdown`); the Hyper-V rule from B6. |
| WSL: "no /dev/dxg" or no GPU | Update the Adrenalin driver and `wsl --update`; re-check `rocminfo`. |
