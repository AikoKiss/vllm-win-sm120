# Handoff — vllm-win-sm120

_Snapshot: 2026-12-15. Read this first, then [README.md](README.md) for the full feature and benchmark write-up._

## What this is

A native Windows 11 x64 build of **vLLM 0.34.0** for Blackwell **SM120** GPUs (RTX PRO 6000 96 GB + RTX 5080 16 GB), carrying four groups of changes:

1. Native SM120 NVFP4/FP8 CUTLASS on Windows (`VLLM_WIN_NATIVE_SM120=1`, `TORCH_CUDA_ARCH_LIST=12.0a`).
2. Basalt-inspired low-batch decode kernels: NVFP4 W4A16 GEMV + fused MoE, bit-exact screened BF16 LM head, cluster argmax, fused Qwen4 HC up-gate-mix.
3. Tiered KV cache: VRAM → pinned RAM → 100 GbE TrueNAS (SMB `fs` tier or Winsock2 `netkv` tier + Rust server), sensitivity eviction, adaptive FP8/NVFP4 wire codec.
4. PLE / N-gram embedding offload to NVMe via Windows 11 IoRing (multi-threaded, zero-copy to GPU) and DirectStorage 1.4 (`dstorage_gpu` on WDDM).

## Current state

| Item | State |
|---|---|
| Source changes | Complete in `vllm-source/` (local, not in git). Captured in full by `vllm-0.34.0-win-sm120-directple-basalt.patch`. |
| Patch | 113 files (+10.5K / −0.5K lines) against upstream vLLM **`62d4bc3`**. Checked 2026-12-15: applies cleanly to a clean export of `62d4bc3`, and every resulting file matches the local `vllm-source/` tree. |
| Wheel | `vllm-0.34.0-cp313-cp313-win_amd64.whl` (124 MB, SHA-256 `5410a7ea49338e833b3d99db856e7d199db8fd1315d5212cca234a0719ea8c33`), built 2026-12-15 03:01. No source file was modified after that build. Published as GitHub release [`v0.34.0-sm120`](https://github.com/AikoKiss/vllm-win-sm120/releases/tag/v0.34.0-sm120). |
| Benchmarks / accuracy | Numbers in README were measured on the target workstation with the scripts in this repo. They have not been re-run since publishing. |
| CI | None. Every test needs the target hardware (see below). |

## Where things live

| What | Where |
|---|---|
| This repo (patch, scripts, KV server, docs) | `https://github.com/AikoKiss/vllm-win-sm120` |
| Working directory on the workstation | `C:\Users\lenha\.gemini\antigravity\scratch\vllm-win-sm120` |
| Patched vLLM tree (git checkout of upstream + uncommitted changes) | `.\vllm-source\` (local only) |
| Python 3.13 venv with the wheel installed | `.\.venv\` (local only) |
| DirectStorage 1.4.0 SDK, protoc, cuda shim | `.\directstorage\`, `.\tools\`, `.\cuda-shim\` (local only) |
| Reference clones (not part of the build) | `.\basalt-ref\` (jesdga95/basalt, MIT), `.\vllm-windows-build\` (aivrar/vllm-windows-build) |
| Build logs | `.\build*.log` (local only; written by PowerShell, so UTF-16) |

## Key files in the patch

| Area | Files (under `vllm-source/`) |
|---|---|
| Build | `CMakeLists.txt`, `cmake/utils.cmake`, `cutlass-windows-sm120.patch`, `build-034-win.bat` |
| Basalt kernels | `csrc/quantization/fp4/nvfp4_basalt_sm120.cu`, `csrc/quantization/bf16_screened_lm_head.cu`, `csrc/qwen4_exp/hc_up_gate_mix_sm120.cu`, `csrc/core/pdl.cuh` |
| Basalt Python wiring | `vllm/model_executor/layers/fused_moe/experts/cutlass_moe.py`, `vllm/models/qwen4_exp/nvidia/{screened_lm_head,low_latency_gemm,ple_layer}.py`, `.../ops/hc.py` |
| Network KV | `csrc/fs_io.cpp`, `csrc/net_kv_win.cpp`, `vllm/v1/kv_offload/tiering/{kv_codec.py,netkv/manager.py}`, `vllm/v1/kv_offload/cpu/policies/sensitivity.py` |
| PLE / DirectStorage | `csrc/ple_direct_win.cpp`, `vllm/models/qwen4_exp/nvidia/{ple_direct_storage,ngram_embedding}.py` |

## Rebuilding from scratch

```powershell
git clone https://github.com/vllm-project/vllm.git vllm-source
cd vllm-source; git checkout 62d4bc3
git apply ..\vllm-0.34.0-win-sm120-directple-basalt.patch
cd ..
```

Then provide the local-only pieces and run `.\build_vllm_sm120.bat`:

- **Toolchain:** VS 2022 BuildTools (`vcvarsall.bat x64`), CUDA 13.4, Python 3.13 venv at `.\.venv`, `uv`, Rust (`~\.cargo\bin`, optional frontend step).
- **`directstorage\`:** Microsoft.Direct3D.DirectStorage 1.4.0 NuGet package, extracted. The script copies `native\bin\x64\dstorage*.dll` into `vllm\`.
- **`tools\bin\protoc.exe`:** protoc 37.0 win64.
- **`cuda-shim\cuda.h`:** copy CUDA 13.4 `include\cuda.h` and apply `cuda-shim-cuda.h.patch` (`CUtensorMap` `alignas(128)` → `alignas(64)`).
- **Edit the hard-coded paths** at the top of `build_vllm_sm120.bat` (`WORK`, `VLLM_CUDA_SHIM_DIR`, `VLLM_DSTORAGE_INCLUDE_DIR`) if not on this workstation.

The script does `setup.py build_ext --inplace` and then `uv build` from a `subst V:` drive to stay under Windows `MAX_PATH`. A full build takes a long time; the old `build.log` alone is 169 MB.

## Runtime knobs

| Variable | Default | Purpose |
|---|---|---|
| `VLLM_WIN_BASALT_NVFP4` | `1` | `0` falls back to stock W4A4 CUTLASS NVFP4 paths (used by `verify_basalt_sm120.py` for A/B). |
| `VLLM_PLE_IO_BACKEND` | — | `direct_gpu` = `dstorage_gpu` on WDDM, zero-copy `ioring_mt` on MCDM. Also `auto`. |
| `VLLM_PLE_DIRECT_SLAB_DIR(S)` | — | Slab directory, or `;`-separated list for `striped` / `mirrored`. |
| `VLLM_PLE_IO_THREADS_PER_DRIVE` | — | IoRing workers per drive (up to 8). |
| `VLLM_PLE_HOT_CACHE_MB` | — | `VirtualLock`'d CLOCK hot-row cache size. |
| `VLLM_PLE_HEDGE_US` / `VLLM_PLE_HEDGE_MAX_BATCH` | — / `64` | Mirrored layout straggler hedge; above the batch cap it switches to 50/50 load balance. |
| `VLLM_PLE_ASYNC_PREFETCH` | — | `1` overlaps PLE reads behind layers 0–1. |
| `VLLM_KV_TIER_SINK_TOKENS` / `_TAIL_TOKENS` / `_HOT_REUSE` | `1024` / `2048` / `2` | Sensitivity eviction bands. |

## Tests and the hardware they assume

| Script | Needs |
|---|---|
| `verify_baseline.py` | `cuda:0` SM120; built `_C`, `_moe_C`, `_ple_direct_C` extensions |
| `verify_basalt_sm120.py` | `cuda:0` |
| `test_tiered_kv_precision.py`, `test_network_kv.py` | `cuda:0`; `truenas-kv-server.exe` built at `truenas-kv-server\target\release\` (path hard-coded); `test_network_kv.py` also uses `Z:\` (TrueNAS SMB share) |
| `test_dual_ssd_ple.py` | `C:\` and `D:\` (writes `C:\_vllm_ple_bench_c`, `D:\_vllm_ple_bench_d`) |
| `test_optane_and_direct_gpu.py` | `O:\`, `C:\`, `D:\`; `cuda:0` (MCDM) and `cuda:1` (WDDM) |

Build the KV server with `cargo build --release` in `truenas-kv-server\`; for TrueNAS use its `Dockerfile` / `docker-compose.yml` (host networking, port 19100, RAM cap via `--ram-gb`, spill via `--disk-dir`).

## Known limitations and gotchas

- **DirectStorage on MCDM:** on the RTX PRO 6000 in MCDM compute-only mode, `dstoragecore.dll` returns `0x887a0002` from `CreateQueue(Device)`. `direct_gpu` detects this and uses `ioring_mt` instead. Native `dstorage_gpu` only runs on the WDDM GPU (`cuda:1`).
- **Hard-coded paths:** `build_vllm_sm120.bat` and two test scripts point at `C:\Users\lenha\...`.
- **PowerShell redirection writes UTF-16.** The original patch was produced with `>` in Windows PowerShell 5.1 and was unreadable by `git apply`. Generate patches from Git Bash, or use `Out-File -Encoding utf8`.
- **Line endings:** Git for Windows here has `core.autocrlf=true` system-wide. To regenerate the patch, keep that setting (do not pass `-c core.autocrlf=false`, which turns every CRLF file into a whole-file rewrite). Include the untracked files through a throwaway index so they are normalised too:

  ```bash
  cd vllm-source
  export GIT_INDEX_FILE=/tmp/vllm.index && cp .git/index "$GIT_INDEX_FILE"
  git add -N .gitattributes build-034-win.bat cutlass-windows.patch \
            vllm-flash-attn-cutlass-windows.patch vllm/v1/attention/ops/multi_turboquant_kv.py
  git diff HEAD --binary > ../vllm-0.34.0-win-sm120-directple-basalt.patch
  unset GIT_INDEX_FILE
  ```

- **Untracked files in `vllm-source`:** the five files above are new and untracked upstream; `vllm/dstorage.dll` and `vllm/dstoragecore.dll` are copied in by the build script and intentionally left out of the patch.
- **`build_inc.log` ends in a failed wheel build;** later builds (`build_basalt4`, `build_netkv`, `build_tier_codec`, and the 03:01 wheel) succeeded.

## Credits and licensing

- Repo: Apache-2.0 (same as vLLM).
- Decode-kernel design is inspired by [jesdga95/basalt](https://github.com/jesdga95/basalt) (MIT); `basalt-ref\` was used as a reference only and is not redistributed here.
- The release wheel bundles Microsoft DirectStorage 1.4.0 redistributable DLLs under Microsoft's license.
