# Build dos Mano

[![Release](https://img.shields.io/github/v/release/joaodestro7/BuildDosMano?label=release&color=00c853)](https://github.com/joaodestro7/BuildDosMano/releases)
[![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11%20x64-0078d4)](https://github.com/joaodestro7/BuildDosMano)
[![GPU](https://img.shields.io/badge/GPU-NVIDIA%20RTX%20Only-76b900)](https://github.com/joaodestro7/BuildDosMano)
[![License](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)

**Build dos Mano** is a high-performance standalone Windows x64 Xbox Series compatibility layer built around **NVIDIA RTX** GPUs. It runs the supported title from your own supplied copy and focuses on maximum rendered frame rates, tight frame-time pacing, low RAM/VRAM overhead, and effortless one-click PC setup.

> **Disclaimer:** This repository and its releases contain **no original game files, game code, game assets, saves, caches, or proprietary SDK binaries**. Supply your own copy of the Xbox Series title. This project is independent of the game's developer and publisher.

---

## Key Features

### One-Click Installer, Auto-Updater & Rollback
- **Windows Installer (`BuildDosMano-Setup.exe`)** and **portable archive (`mano-win64.zip`)** with SHA-256 verification.
- **Built-in GitHub Auto-Updater:** Checks for new releases inside `mano-launcher.exe`, downloads updates in one click, and restarts seamlessly while keeping game files, saves, and shader caches intact.
- **In-App Version Rollback:** Roll back to any previous compatible release directly from **Settings → Game & Paths → Previous versions**.

### NVIDIA Reflex 2 Frame Warp & DLSS Stack
- **DLSS Super Resolution** with **Transformer Preset L** support (DLAA, Ultra Quality, Quality, Balanced, Performance, Ultra Performance).
- **DLSS Frame Generation (2× / 3× / 4×)** via NVIDIA Streamline and integrated MFG-Unlocker support for **RTX 30 / 40 / 50 series** GPUs.
- **NVIDIA Reflex Low Latency** and **Reflex 2 Frame Warp** — late-latch camera warping compatible with Frame Generation for noticeably crisper input feel at high frame multipliers.

### DXIL Shader Translator Optimizations (`v1.6.1`, Wave 1 + Wave 2)
100% provably lossless codegen upgrades tailored for NVIDIA RTX Ada/Ampere/Blackwell Wave32:
- **8-Byte & 16-Byte Raw Buffer Alignment Promotion:** Upgrades provably aligned `rawBufferLoad` / `rawBufferStore` calls to `align = 8` / `16`, unlocking native `LDG.E.64` / `LDG.E.128` and `STG.E.64` / `STG.E.128` instructions across MS, PS, and CS shaders.
- **Wide `.f32` & Multi-Dword Store Coalescing:** Merges contiguous partial/vector stores up to 128-bit (`mask = 15`), cutting `STG` store transactions 2–4×.
- **Cross-Type (`i32` ↔ `f32`) Load Coalescing:** Folds mixed struct loads into single 64/96/128-bit loads with zero-cost bitcasts.
- **Hoisted SMEM Alignment & Batched 16B Dynamic CBV Row Loads:** Collapses dynamic `s_buffer_load_dwordx4/x8/x16` and `cbufferLoadLegacy` sequences into minimal 16-byte row fetches.
- **Loop-Invariant SRV Load Hoisting & Non-Aliasing Store Filtering:** Moves read-only buffer loads out of loops in store-free shaders and stops flushing coalescing windows on non-aliasing LDS/private/texture stores.
- **Single-Dword Even 16-Bit Loads & Stores:** Removes straddling second loads and divergent UAV atomic branches on 2-byte-aligned 16-bit accesses.
- **Mesh Shader `emitIndices` / `mesh_pre_cull` Elision:** Eliminates redundant per-corner bounds checks and unconditional pre-cull index emissions under `MeshExact::Live`.
- **FMad Contraction & ALU Cleanup:** Runs `merge_linear_blocks()` before `contract_non_strict_fmad()`, strips double negations, fast-paths constant-shift `v_alignbit` / `v_alignbyte` / `v_mul_u32_u24`, and protects tight inner `UMin` clamps.

### Low-Overhead D3D12 Submission & Streaming Engine (`v1.3.0`–`v1.5.5`)
- **True Async Compute Overlap:** Removes unnecessary graphics-queue stalls against in-flight async compute work and replaces global L2-flush aliasing barriers with scoped barriers emitted only when element aliases exist.
- **Adaptive Submission Coalescing & Worker-Thread `Close()` Offload:** Merges consecutive same-queue `ExecuteCommandLists` calls safely and moves D3D12 command-list `Close()` work off the single submit-ahead thread onto recording workers.
- **Merged `InlineCopy` Prelude & Single-Flush `CopyBatch`:** Combines `pieces_send`, `small_send`, and `heap_send` uploads into a single command list per submission (~3× fewer helper lists and barriers).
- **Lock-Free Caches & L1 `StagedMemo`:** Direct-mapped 8 KiB L1 descriptor cache, 64-entry transient table cache, 128-slot 2-way `held_lately` cache, per-list raw CBV SRV cache, and zero-alloc command-list detach.
- **Batched GPU Texture Detiling & Parallel Unread Drain:** Hoists PSO/RootSignature and barriers across detile waves, and detiles concurrent unread textures across up to 4 scoped worker threads.
- **Lean RAM & Pipeline Footprint:** Aggressive arena/inflate-cache tuning, NVIDIA DXCache working-set trimming, and **Lazy Pipelines (Balanced)** preloading to keep commit and system RAM low without page-file bloat.

### Desktop Launcher & Diagnostics (`mano-launcher.exe`)
- Clean, modern per-game launcher UI with automatic settings persistence and **Console** live logging toggle (**OFF** by default for zero log-spam overhead during gameplay).
- **In-app GPU Profiling toggle** (`LARP_GPU_TIMING=1`) for capturing per-shader and per-pass GPU timings plus RT walker breakdowns directly into `launcher.log`.
- Built-in **PC Setup** checker (pagefile, HAGS, GPU selection, NVIDIA shader cache profile, RAM/disk diagnostics) and **VI-Ultrawide** support (21:9, 32:9, 16:10).
- Native **Mods** loader (`.dll` / `.asi` in `mods\`) and optional post-processing toggles (Motion Blur, Depth of Field, Vignette, Aim & Speed Vignette, Dark Screen Edges, Heat Haze).

---

## Performance Estimates

Verified open-world benchmark numbers on **Build dos Mano `v1.6.3`**:

> **Test Platform:** **NVIDIA GeForce RTX 4080 SUPER** · **2560×1440** · **DLSS Quality** (Transformer Preset L) · **HDR ON** · **Hardware RT** · **16× AF** · **GI High / Reflections Ultra / Imposter High** · **Reflex 2 Frame Warp ON**

| Scene Complexity (Draw Calls / Frame) | Base Rendered FPS | Effective Displayed FPS (DLSS FG 4×) |
| --- | ---: | ---: |
| **Light / Interior** (`2k–5k` draws/f) | **~43–44 FPS** | **~172–176 FPS** |
| **Medium City** (`5k–7k` draws/f) | **~40.5 FPS** | **~162 FPS** |
| **Dense City** (`7k–9k` draws/f) | **~39.8 FPS** | **~159 FPS** |
| **Heavy City / High-Speed Driving** (`9k–11k` draws/f) | **~36.5 FPS** | **~146 FPS** |
| **Peak Stress** (`11k–13k+` draws/f) | **~34.2–34.7 FPS** | **~137–139 FPS** |

### Key Progression Highlights (`v1.5.5` → `v1.6.3`)
- **+10% to +17% GPU FPS uplift** across `5k–13k+` draw-call city scenes (`v1.5.5` → `v1.6.3`, HDR ON, DLSS FG 4×, 16× AF).
- **Tighter frame pacing:** **p95** frame time improved by **~4 ms** (`35.2 → 31.2 ms`) and **p99** by **~3.8 ms** (`42.4 → 38.7 ms`).
- **Typical memory footprint:** **~9.5–10.3 GB VRAM** and **~11.8–12.8 GB System RAM** with **Lazy Pipelines (Balanced)** enabled.

> *Note:* Actual performance varies by scene, lighting/weather, CPU, and GPU tier. **RTX 4090 / 5080 / 5090** GPUs will scale higher; **RTX 30 / 4070-class** GPUs should adjust resolution, DLSS mode, and GI/Reflections settings accordingly.

---

## System Requirements

- **GPU (Required):** **NVIDIA GeForce RTX** (RTX 30 / 40 / 50 series recommended) with up-to-date Game Ready drivers.
  - Direct3D 12 with Enhanced Barriers, **Shader Model 6.6**, Resource Binding Tier 3, Wave32, Mesh Shaders, and **DXR** for hardware ray tracing.
- **OS:** Windows 10 or Windows 11 (64-bit).
- **CPU:** x86-64-v3 CPU with **AVX2** support.
- **Memory & Storage:** 16 GB+ System RAM recommended (32 GB ideal for dense open-world play) and an SSD for game files and shader cache.
- **Runtimes:** Microsoft D3D12 Agility SDK, NVIDIA DLSS, Streamline, MFG-Unlocker, and SDL3 — all downloadable with SHA-256 verification directly from the launcher's **Runtimes** tab.
- **Launcher UI:** Microsoft Edge WebView2 Runtime (the CLI runtime `launcherdosmano.exe` works without WebView2).

---

## Installation & Updating

### Option A — Windows Installer (Recommended)
1. Download **`BuildDosMano-Setup.exe`** and `SHA256SUMS.txt` from the [latest release](https://github.com/joaodestro7/BuildDosMano/releases).
2. *(Optional)* Verify integrity in PowerShell:
   ```powershell
   Get-FileHash -Algorithm SHA256 .\BuildDosMano-Setup.exe
   ```
3. Run the installer, choose a dedicated folder outside your game directory, and open **`mano-launcher.exe`**.

### Option B — Portable Archive
1. Download **`mano-win64.zip`** and extract it to a writable folder outside your game directory.
2. Keep `mano-launcher.exe`, `launcherdosmano.exe`, and `shader-replace\` together in the same folder.
3. To store launcher settings beside the executable, create an empty `mano-portable.txt` file next to `mano-launcher.exe` before first launch.

### First-Launch Setup & Shader Cache
1. On **Play**, select your game folder and open **Runtimes** to install **D3D12**, **DLSS**, **Streamline**, **MFG-Unlocker**, and **SDL3**.
2. First launch after a fresh install or major shader-translator update (such as `v1.6.1`) automatically rebuilds the shader and pipeline cache. Keep the cache folder when updating minor releases so subsequent launches start fast.

### In-App Updates & Rollback
- Open **Settings → Game & Paths** and click **Check updates** to download and apply the newest GitHub release automatically.
- To return to an earlier release, use **Previous versions** → **Install and restart**. Your game files, saves, and caches are preserved.

### Command Line Example
```powershell
.\scripts\get-runtimes.ps1 -Components D3D12,DLSS,Streamline,MFG,SDL3
$env:LARP_DLSS_PATH = Join-Path $PWD.Path 'dlss'
$env:LARP_STREAMLINE_DIR = Join-Path $PWD.Path 'streamline'
$env:LARP_MFG_UNLOCKER = Join-Path $PWD.Path 'mfg\MFGUnlocker.dll'
$env:LARP_RESOLUTION = '2560x1440'
.\launcherdosmano.exe run 'F:\Games\Xbox Series Title\game_scarlett_master.exe' --execute --console series-x
```

Use `.\launcherdosmano.exe config` to inspect active data/cache directories (`%APPDATA%\mano\data` and `%APPDATA%\mano\cache` by default, or local `data\` / `cache\` folders in portable setups).

---

## Controls & Launcher Tips

### Keyboard & Mouse + DualSense
- **Native 1:1 Raw Mouse Aiming:** Context-aware on-foot, vehicle, boat, and aircraft controls with live in-game **`F10 → Controls`** remapping.
- **Default Keys:** `Shift` run · `Space` jump/handbrake · `Ctrl` crouch/lean · `H` headlights · `G` quick throw/landing gear · `X` swap shoulder · `N` horn · `RMB` drive-by aim · Scroll wheel weapon switch.
- **Partial Trigger Pressure:** Hold `U` (LT) or `O` (RT) and tap `7`/`8` or `9`/`0` to step pressure (combine with `Alt` when needed).
- **DualSense Controller:** Install **SDL3** under **Runtimes** and choose **SDL** or **Native** under **Settings → Controls → DualSense Controller** for adaptive triggers and haptics. If the mouse cursor stays visible while using a pad, set `LARP_HIDE_PAD_CURSOR=1`.

### Live Hotkeys
| Hotkey | Action |
| --- | --- |
| `F5` | Force On-Foot control mode toggle |
| `F6` | Lock / unlock mouse cursor |
| `F7` | First-Person View toggle *(supported builds)* |
| `F8` | Cycle vehicle camera auto-center (`auto` / `off` / `on`) |
| `[` / `]` | Adjust live aim sensitivity |
| `F9` | Toggle performance HUD overlay |
| `F10` | Open in-game settings & live Controls menu |
| `Alt + Enter` | Borderless fullscreen toggle |

### Helpful Launcher Settings & Diagnostics
- **Console Live Logging Toggle:** Keep **OFF** during normal gameplay for zero logging overhead; toggle **ON** only when inspecting startup or mod logs.
- **GPU Profiling Toggle (`LARP_GPU_TIMING=1`):** Available in the **Console** toolbar and **Settings → Advanced**. When enabled, logs top GPU passes and RT walker timings to `launcher.log` every ~5 seconds (zero cost when OFF).
- **Balanced / Lazy Pipelines (`LARP_LAZY_PIPELINES=1`):** Recommended on 16–32 GB RAM PCs to skip full pipeline replay at boot while keeping compute, bake, cull, and previously used graphics pipelines ready.
- **Shader Preparation Mode:** **Full** (default), **Balanced** (compute + previously drawn graphics), or **Fast** (translate only).
- **GPU Crash Details (`LARP_D3D12_DRED=hw`):** Enable only while diagnosing a repeatable GPU crash, then turn back off.

### Useful Environment Overrides
| Variable | Effect |
| --- | --- |
| `LARP_LAZY_PIPELINES=1` | Skip full startup pipeline replay to lower RAM & commit usage |
| `LARP_SUBMIT_COALESCE=0` | Disable adaptive same-queue submission coalescing |
| `LARP_DEFER_CLOSE=1` | Run D3D12 `Close()` on the submit-ahead thread instead of workers |
| `LARP_GPU_TIMING=1` | Enable per-shader / per-pass GPU profiling in `launcher.log` |
| `LARP_HITCH_MS=100` | Log frames at or above 100 ms (`0` to disable) |
| `LARP_ULTRAWIDE=1` | Enable built-in VI-Ultrawide scaling (`ultrawide\uw-options.ini`) |
| `LARP_NO_MODS=1` | Disable native `.dll` / `.asi` mods in `mods\` |
| `LARP_PANEL_SCALE=125%` | Override the F9 performance overlay scale |

---

## Building from Source

### Prerequisites
- Rust toolchain specified in `rust-toolchain.toml` (via `rustup`)
- Visual Studio Build Tools (C++ x64 workload + Windows SDK)
- x64 DirectX Shader Compiler (set `DXC` if not on `PATH`)
- Node.js 24, `pnpm` 11, and WebView2 *(for `mano-launcher.exe`)*
- NSIS *(for building `BuildDosMano-Setup.exe`)*

### Checks & Release Packaging
```powershell
# Run checks (no game files required)
.\scripts\check.ps1                   # Runtime + launcher
.\scripts\check.ps1 -Scope Runtime    # Runtime only
.\scripts\check.ps1 -Scope Launcher   # Launcher only

# Build portable folder, ZIP, installer, and SHA256SUMS into dist\
.\scripts\build-release.ps1

# Local test build with uncommitted changes or portable-only output
.\scripts\build-release.ps1 -AllowDirty -SkipInstaller
```

`build-release.ps1` compiles `launcherdosmano.exe` with `-C target-cpu=x86-64-v3`, bundles `mano-launcher.exe` and `shader-replace\`, and writes artifacts under `dist\`.

---

## License & Credits

**Build dos Mano** is licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE) and [GPLv3 Section 6](https://www.gnu.org/licenses/gpl-3.0.html#section6). Third-party components retain their original upstream notices.

- **VIctory** (Marvisak & contributors) — original Xbox Series compatibility layer.
- **XCL** (ivall & contributors) — title behavior reference.
- **Darner** (TrustNo1 & contributors) — mouse/keyboard bindings, 1:1 mouse look, and post-processing toggles.
- **VI-Ultrawide** (outcome) — built-in ultrawide and custom aspect-ratio scaling (`crates/larp-ultrawide`).
- **Universal MFG-Unlocker** (`dashdogy/MFG-Unlocker`) — optional on-demand runtime enabling native Streamline DLSS Frame Generation on RTX 30/40 series GPUs.
- **OceanDrive**, **Community Enhanced larp**, **GIMZZY**, **Tequila**, **MiniXS**, **Boxon**, **DropItLikeItsHot**, and upstream **larp** contributors for foundational fixes, audio stability, DXR optimizations, and tooling improvements under GPL-3.0-or-later.

See [CHANGELOG.md](CHANGELOG.md) for the complete version-by-version engineering history.
