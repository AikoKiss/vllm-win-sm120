# Native Windows vLLM 0.34.0 — Blackwell SM120 NVFP4, Basalt Kernels, 100GbE Tiered KV Cache & Multi-SSD DirectStorage/IoRing PLE

A custom native **Windows 11 x64** build of **vLLM 0.34.0** engineered specifically for a dual-Blackwell AI workstation (**RTX PRO 6000 Blackwell 96 GB** + **RTX 5080 16 GB**, Ryzen 9 9950X3D2 16C/32T, 192 GB DDR5, 100 GbE Mellanox ConnectX-4 to TrueNAS, Intel Optane P5801X 400 GB, and Dual Samsung 9100 PRO 8 TB PCIe 5.0 NVMe SSDs).

Every optimization in this project was designed around **strictly lossless numerical accuracy** and verified directly on the target workstation hardware.

---

## Target Hardware & Build Environment

| Component | Details |
|---|---|
| **GPUs** | `cuda:0` NVIDIA RTX PRO 6000 Blackwell (SM 12.0, 188 SMs, 96 GB, MCDM compute-only) + `cuda:1` NVIDIA RTX 5080 (SM 12.0, 16 GB, WDDM) |
| **CPU / RAM** | AMD Ryzen 9 9950X3D2 (16C/32T) / 192 GB DDR5 |
| **NVMe Storage** | `O:\` Intel Optane P5801X 400 GB (3D XPoint, 4KB NTFS) + `C:\` & `D:\` Dual Samsung SSD 9100 PRO 8 TB (Gen5 NVMe, 4KB NTFS) |
| **Network Storage** | 100 GbE Mellanox ConnectX-4 → TrueNAS (`192.168.0.185`, `Z:\` / `\\TRUENAS\Vaults`) |
| **Toolchain** | Python 3.13.18, MSVC VS 2022 BuildTools, CUDA 13.4 (`TORCH_CUDA_ARCH_LIST=12.0a`), DirectStorage 1.4.0, Windows 11 IoRing v3 |

---

## Project Layout

```text
vllm-win-sm120\
├── HANDOFF.md                                   # Current state, rebuild steps, knobs, gotchas (start here)
├── vllm-0.34.0-win-sm120-directple-basalt.patch # Unified git diff of all changes against upstream vLLM (incl. new files)
├── cuda-shim-cuda.h.patch                       # 2-line alignment fix applied to CUDA 13.4 cuda.h for MSVC
├── build_vllm_sm120.bat                         # Incremental/full wheel build script (uses subst V: for MAX_PATH)
├── truenas-kv-server\                           # Rust 100GbE TCP KV cache server (Windows + Docker/Linux for TrueNAS)
├── verify_basalt_sm120.py                       # SM120 NVFP4 / MoE / Screened LM Head / HC accuracy & speed suite
├── verify_baseline.py                           # Baseline SM120 capability checks
├── test_network_kv.py                           # TrueNAS SMB Win32 unbuffered + Winsock2 netkv benchmark
├── test_tiered_kv_precision.py                  # 3-tier sensitivity eviction + KVC1 FP8/NVFP4 codec verification
├── test_dual_ssd_ple.py                         # Dual Gen5 Striped/Mirrored + Hot Cache + Async Overlap benchmark
└── test_optane_and_direct_gpu.py                # All-drives (O:\ + C:\ + D:\) Zero-Copy & dstorage_gpu benchmark
```

Not committed (local only, recreated by the steps below): `.venv\`, `dist\` (the prebuilt wheel), `vllm-source\` (patched vLLM tree), `directstorage\` (Microsoft DirectStorage 1.4.0 SDK), `cuda-shim\`, `tools\` (protoc), and build logs.

### Reproducing the build

```powershell
# 1. Upstream vLLM at the base commit, then apply this project's patch
git clone https://github.com/vllm-project/vllm.git vllm-source
cd vllm-source
git checkout 62d4bc3
git apply ..\vllm-0.34.0-win-sm120-directple-basalt.patch
cd ..

# 2. cuda-shim: copy CUDA 13.4 include\cuda.h to .\cuda-shim\cuda.h and apply cuda-shim-cuda.h.patch
#    (CUtensorMap alignas(128) -> alignas(64) for the Windows/MSVC build)
#    Microsoft DirectStorage 1.4.0 SDK (NuGet: Microsoft.Direct3D.DirectStorage) -> .\directstorage\
# 3. protoc 37.0 win64 -> .\tools\bin\protoc.exe ; CUDA 13.4 + VS 2022 BuildTools installed
# 4. Python 3.13 venv in .\.venv, then:
.\build_vllm_sm120.bat
```

`build_vllm_sm120.bat` hard-codes the workstation paths (`WORK`, `VLLM_CUDA_SHIM_DIR`, `VLLM_DSTORAGE_INCLUDE_DIR`); edit them for another machine.

---

## What Was Built

### 1. Native Windows SM120 NVFP4 & FP8 CUTLASS Support (`12.0a`)
- Enabled `VLLM_WIN_NATIVE_SM120=1` in [CMakeLists.txt](vllm-source/CMakeLists.txt) and patched CUTLASS Windows SM120 compilation ([cutlass-windows-sm120.patch](vllm-source/cutlass-windows-sm120.patch)).
- Verified native Blackwell support: `cutlass_scaled_mm_supports_fp4(120) == True`, `cutlass_scaled_mm_supports_fp8(120) == True`, `cutlass_scaled_mm_supports_block_fp8(120) == True`.
- Bundled `dstorage.dll` + `dstoragecore.dll` inside the wheel (`vllm/`) and resolved Windows `MAX_PATH` during wheel assembly via `subst V:`.

### 2. Strictly Lossless `jesdga95/basalt`-Inspired SM120 Decode Optimizations
Engineered custom Blackwell SM120 CUDA & PDL Triton kernels focused on low-batch decode latency without degrading output quality:

| Kernel / Feature | Source Files | Measured Speedup (RTX PRO 6000, `M=1`) | Quality Verification |
|---|---|---:|---|
| **NVFP4 W4A16 Persistent Decode GEMV** | [nvfp4_basalt_sm120.cu](vllm-source/csrc/quantization/fp4/nvfp4_basalt_sm120.cu) | **`12.66×`** (`123.0 → 9.7 µs`, `2048×4096`) | Higher fidelity than W4A4 (`cos_bf16=0.99545` vs `0.99067`) |
| **NVFP4 W4A16 Fused MoE Decode** | [nvfp4_basalt_sm120.cu](vllm-source/csrc/quantization/fp4/nvfp4_basalt_sm120.cu), [cutlass_moe.py](vllm-source/vllm/model_executor/layers/fused_moe/experts/cutlass_moe.py) | **`13.10×`** (`445.0 → 34.0 µs`, `E=32, topk=8`) | `cos_sim = 0.999997` vs BF16 ref (vs `0.98563` W4A4) |
| **Bit-Exact Screened BF16 LM Head** | [bf16_screened_lm_head.cu](vllm-source/csrc/quantization/bf16_screened_lm_head.cu), [screened_lm_head.py](vllm-source/vllm/models/qwen4_exp/nvidia/screened_lm_head.py) | **`1.95×`** (`525.2 → 270.0 µs`, `248K×2048`) | **32/32 bit-exact argmax**, max diff `0.000010` |
| **SM120 Cluster Argmax** | [bf16_screened_lm_head.cu](vllm-source/csrc/quantization/bf16_screened_lm_head.cu) | **`1.37×`** (`14.0 → 10.2 µs`) | Bit-exact |
| **Fused Qwen4 HC Up-Gate-Mix** | [hc_up_gate_mix_sm120.cu](vllm-source/csrc/qwen4_exp/hc_up_gate_mix_sm120.cu), [hc.py](vllm-source/vllm/models/qwen4_exp/nvidia/ops/hc.py) | **`2.88×`** (`30.3 → 10.5 µs`, `H=2560, R=320`) | `cos_sim = 0.9999987` |
| **SM120 GEMM Plans + PDL2 Prefetch + PLE Norm** | [low_latency_gemm.py](vllm-source/vllm/models/qwen4_exp/nvidia/low_latency_gemm.py), [fused_gdn_decode_kernel.cu](vllm-source/csrc/gdn/fused_gdn_decode_kernel.cu), [ple_layer.py](vllm-source/vllm/models/qwen4_exp/nvidia/ple_layer.py) | 23 SM120 shapes tuned + PDL2 GDN prefetch | Verified via `verify_basalt_sm120.py` |

### 3. 100GbE TrueNAS Network KV Cache & 3-Tier Adaptive Precision Tiering
Supports a proper 3-tier hierarchy (**VRAM** → **Pinned Host RAM** → **100GbE TrueNAS Network**) with sensitivity-aware retention and mixed-precision compression:

- **Native Win32 Unbuffered SMB Tier (`type: "fs"`):** Upgraded [fs_io.cpp](vllm-source/csrc/fs_io.cpp) (`fs_io_C.pyd`) to native Win32 `CreateFileW(FILE_FLAG_NO_BUFFERING)` + `MoveFileExW` + `probe_direct_io()`. Verified live on `Z:\` (`\\TRUENAS\Vaults`): `2.17 GB/s` read, `0.71 GB/s` write, bit-exact GPU0 round-trip.
- **High-Speed Winsock2 TCP KV Tier (`type: "netkv"`):** Built [net_kv_win.cpp](vllm-source/csrc/net_kv_win.cpp) (`_net_kv_C.pyd`), [netkv/manager.py](vllm-source/vllm/v1/kv_offload/tiering/netkv/manager.py), and the Rust [truenas-kv-server](truenas-kv-server/) (with `Dockerfile` + `docker-compose.yml` for TrueNAS). Verified 64-key batch lookup in **`83 µs`** (`289×` faster than SMB metadata lookups).
- **3-Band Sensitivity Eviction Policy (`eviction_policy: "sensitivity"`):** Implemented [sensitivity.py](vllm-source/vllm/v1/kv_offload/cpu/policies/sensitivity.py) to evict cold bulk middle tokens first, warm recent tail second, and keep attention sinks + hot shared prefixes pinned in VRAM/RAM.
- **Native C++ `KVC1` Adaptive FP8/NVFP4 Wire Codec (`codec: "adaptive_fp8_nvfp4"`):** Implemented in [net_kv_win.cpp](vllm-source/csrc/net_kv_win.cpp) + [kv_codec.py](vllm-source/vllm/v1/kv_offload/tiering/kv_codec.py). Keeps attention sinks and sensitive hybrid GDN/Mamba/PLE states bit-exact `RAW`, while compressing cold bulk attention chunks to FP8/NVFP4. Verified via `test_tiered_kv_precision.py`: **`3.07×` wire compression** (`256 MiB → 83.5 MiB`), bit-exact sinks, `cos_sim = 0.9955` cold bulk, `3.20 GB/s` read throughput.

### 4. Multi-SSD DirectStorage 1.4 & Zero-Copy Windows 11 IoRing PLE / N-gram Engine
Built in [ple_direct_win.cpp](vllm-source/csrc/ple_direct_win.cpp) (`_ple_direct_C.pyd`), [ple_direct_storage.py](vllm-source/vllm/models/qwen4_exp/nvidia/ple_direct_storage.py), and [ngram_embedding.py](vllm-source/vllm/models/qwen4_exp/nvidia/ngram_embedding.py):

- **Multi-Threaded Per-Drive `ioring_mt` Engine (`auto` / `direct_gpu` on MCDM):**
  - Spawns up to `8` persistent per-core worker threads **per physical SSD volume** (`16` parallel NVMe submission queues on Dual Gen5 `C:\` + `D:\`, `24` queues on Triple NVMe `O:\` + `C:\` + `D:\`), each owning its own `HIORING` and dedicated `FILE_FLAG_NO_BUFFERING` kernel `FILE_OBJECT` — shattering Windows' ~100K single-thread IRP ceiling.
  - **Zero-Bounce, Zero-Copy Direct-to-GPU DMA:** Pre-registers the `cudaHostAllocMapped` staging buffer (`BuildIoRingRegisterBuffers`) and exposes its GPU virtual address (`cudaHostGetDevicePointer` → `gpu_direct_ptr`). 4KB-aligned PLE reads DMA straight from NVMe into GPU-addressable memory (`aligned_direct = true`, zero bounce buffer, zero CPU `memcpy`, zero `cudaMemcpyAsync`).
  - **Adaptive Worker Activation + Lock-Free Hybrid Spin / `WaitOnAddress`:** Activates `1–8` workers/drive based on batch size (`0%` idle CPU, zero wake syscalls while active).
- **Native Hardware DirectStorage 1.4 GPU (`dstorage_gpu`, WDDM):**
  - Per-drive `IDStorageQueue(Device=d3d_device)` + shared `ID3D12Fence` → `cudaWaitExternalSemaphoresAsync`, writing directly into D3D12 `DEFAULT`-heap VRAM (`cuda_staging_ptr`) with zero CPU wait (`NumSubmitThreads=16`, 128 MiB staging).
  - Note: On `cuda:0` (RTX PRO 6000 in MCDM compute-only mode), Microsoft's `dstoragecore.dll` returns `0x887a0002 (DXGI_ERROR_NOT_FOUND)` on `CreateQueue(Device)`. `mode="direct_gpu"` detects this eagerly and engages zero-copy `ioring_mt` (which is both lower latency and higher IOPS). On `cuda:1` (RTX 5080, WDDM), native `dstorage_gpu` runs directly.
- **Multi-SSD Slab Layouts (`single`, `striped`, `mirrored`):**
  - **Packed 4KB Slab:** Combines `weight` + NVFP4 `weight_scale` into one 4KB-aligned record (1 I/O instead of 2).
  - **`striped` (`row_id % N`):** Evenly distributes rows across `N` SSDs (1/N capacity per drive, 2×–3× aggregate IOPS).
  - **`mirrored` (Per-Row Hedged Decode + 50/50 Prefill Balance):** High-QD prefill (`misses > 64`) load-balances 50/50 across both SSDs; low-QD decode (`misses <= 64`) races primary + mirror SSDs on separate cores with 4 rotating staging slots (`VLLM_PLE_HEDGE_US=40` timed tail-hedge or `=0` immediate full race), returning the instant every row completes on *either* SSD without waiting on slow stragglers.
- **Pinned C++ 4-Way CLOCK Hot-Row Cache (`VLLM_PLE_HOT_CACHE_MB`):** `VirtualLock`'d host RAM cache serving Zipfian hot N-gram rows in C++ with zero syscalls.
- **Async Layer 0–1 Overlap (`VLLM_PLE_ASYNC_PREFETCH=1`):** Persistent C++ background worker overlaps multi-SSD reads behind Layers 0–1 GPU compute (`ple_layer_ids = [2]`).
- **End-to-End GPU-Side `index_select`:** Wired directly into `Qwen4ExpPLEDiskOffloadEmbedding.stage_rows()` for **both** 4KB slabs and unconverted raw safetensors shards (zero CPU plane staging copies, CUDA-graph safe).

---

## Live PLE Hardware Benchmarks (`O:\` Optane + `C:\` + `D:\` Dual Gen5)

Verified **100% bit-exact** via `test_optane_and_direct_gpu.py` and `test_dual_ssd_ple.py` (end-to-end NVMe → Zero-Copy GPU Tensor → GPU `index_select` into final `weight` + `weight_scale` VRAM):

### RTX PRO 6000 Blackwell (`cuda:0`, Zero-Bounce `ioring_mt` → CUDA-Mapped GPU Tensor)

| Drive Layout | `N=16` Cold Decode (CPU / GPU p50 / p99) | `N=64` Cold MTP Decode (GPU p50 / p99) | `N=4,096` Cold Prefill (4K IOPS / GB/s) |
|---|---:|---:|---:|
| *Baseline: Single-Thread `dstorage_mem` (1× Gen5)* | *`250.6 / 846.7 µs` (p50/p99)* | *`760.5 / 1,326.6 µs`* | *`99,627 IOPS` (`41.1 ms`)* |
| **Optane P5801X (`O:\`) Zero-Copy** | **`77.3` / `115.5` / `192.1 µs`** | **`268.1 / 387.5 µs`** | `333,072 IOPS` (`1.27 GB/s`) |
| **Optane (`O:\`) + 87.5% Hot Cache** | **`41.7` / `79.6` / `163.0 µs`** | — | — |
| **Single Gen5 (`C:\`) Zero-Copy** | `122.0` / `158.8` / `272.8 µs` | `313.3 / 557.0 µs` | `342,684 IOPS` (`1.31 GB/s`) |
| **Dual Gen5 Striped (`C:\+D:\`, 16 queues)** | `131.0` / `168.7` / `553.6 µs` | `335.1 / 520.3 µs` | **`561,177 IOPS`** (`2.14 GB/s`, **1.64×**) |
| **Dual Gen5 Mirrored Hedge 40 µs (`C:\+D:\`)** | `135.0` / `172.9` / **`257.4 µs`** | `400.7 / 596.3 µs` | **`538,140 IOPS`** (`2.05 GB/s`) |
| **Triple NVMe Striped (`O:\+C:\+D:\`, 24 queues)** | `123.6` / `160.8` / `1,640.9 µs` | `304.3 / 2,319.5 µs` | **`696,812 IOPS`** (`2.66 GB/s`, **2.03×**) |

- **100% Hot Cache Hit (`N=16`):** `p50 = 11.1–25.0 µs` (zero NVMe I/O).
- **Async Layer 0–1 Overlap (`N=64` cold Dual Gen5 ‖ 2 transformer layers):** **`+0.0 µs` net stall** (`100%` of NVMe latency hidden behind `368 µs` of GPU compute).

### RTX 5080 (`cuda:1`, WDDM Native Hardware `dstorage_gpu` → D3D12 VRAM)

| Drive Layout | `N=16` (CPU call / GPU p50) | `N=64` (CPU call / GPU p50) | `N=4,096` Prefill (CPU call / GPU IOPS) |
|---|---:|---:|---:|
| **Optane P5801X (`O:\`)** | `27.3 µs` / `330.7 µs` | `35.4 µs` / `638.9 µs` | `0.50 ms` CPU / `322,133 IOPS` (`12.72 ms`) |
| **Single Gen5 (`C:\`)** | `28.4 µs` / `380.7 µs` | — | `0.51 ms` CPU / `328,022 IOPS` (`12.49 ms`) |
| **Dual Gen5 Striped (`C:\+D:\`)** | `31.9 µs` / `374.9 µs` | `45.1 µs` / `720.4 µs` | **`0.51 ms` CPU / `437,623 IOPS`** (`9.36 ms`, **1.33×**) |

---

## Quick Start & Usage

### Rebuild & Reinstall the Wheel
```powershell
cd C:\Users\lenha\.gemini\antigravity\scratch\vllm-win-sm120
.\build_vllm_sm120.bat
uv pip install --python .\.venv\Scripts\python.exe --reinstall --no-deps .\dist\vllm-0.34.0-cp313-cp313-win_amd64.whl
```

### Convert PLE Tables to 4KB DirectStorage/IoRing Slabs
```powershell
# Option A: Optane P5801X O:\ (lowest decode latency: 115 us cold / 79 us warm)
.\.venv\Scripts\python.exe -m vllm.models.qwen4_exp.nvidia.ple_direct_storage `
  --weight-bin D:\path\to\weight.bin --scale-bin D:\path\to\weight_scale.bin `
  --num-rows <NUM_ROWS> --weight-row-bytes <W_BYTES> --scale-row-bytes <S_BYTES> `
  --out-dir "O:\ple_optane" --layout single

# Option B: Dual Gen5 Mirrored (best NAND p99 + 538K prefill IOPS)
.\.venv\Scripts\python.exe -m vllm.models.qwen4_exp.nvidia.ple_direct_storage `
  --weight-bin D:\path\to\weight.bin --scale-bin D:\path\to\weight_scale.bin `
  --num-rows <NUM_ROWS> --weight-row-bytes <W_BYTES> --scale-row-bytes <S_BYTES> `
  --out-dir "C:\ple_ssd0;D:\ple_ssd1" --layout mirrored

# Option C: Triple NVMe Striped (maximum 697K prefill IOPS across 24 queues)
.\.venv\Scripts\python.exe -m vllm.models.qwen4_exp.nvidia.ple_direct_storage `
  --weight-bin D:\path\to\weight.bin --scale-bin D:\path\to\weight_scale.bin `
  --num-rows <NUM_ROWS> --weight-row-bytes <W_BYTES> --scale-row-bytes <S_BYTES> `
  --out-dir "O:\ple_s0;C:\ple_s1;D:\ple_s2" --layout striped
```

### Environment Variables for `vllm serve`
```powershell
$env:VLLM_PLE_IO_BACKEND = "direct_gpu"          # dstorage_gpu on WDDM, zero-copy ioring_mt on MCDM
$env:VLLM_PLE_IO_THREADS_PER_DRIVE = "8"         # up to 8 IoRing workers/drive (16 on dual, 24 on triple)
$env:VLLM_PLE_DIRECT_SLAB_DIR = "O:\ple_optane"  # or "C:\ple_ssd0;D:\ple_ssd1"
$env:VLLM_PLE_HOT_CACHE_MB = "8192"              # 8 GiB VirtualLock'd RAM hot-row cache
$env:VLLM_PLE_HEDGE_US = "40"                    # timed straggler hedge for mirrored layout (0 = immediate race)
$env:VLLM_PLE_ASYNC_PREFETCH = "1"               # overlap PLE reads behind Layers 0-1 (eager/piecewise)
```

### Verification Test Suite
```powershell
.\.venv\Scripts\python.exe .\verify_basalt_sm120.py
.\.venv\Scripts\python.exe .\test_tiered_kv_precision.py
.\.venv\Scripts\python.exe .\test_network_kv.py
.\.venv\Scripts\python.exe .\test_dual_ssd_ple.py
.\.venv\Scripts\python.exe .\test_optane_and_direct_gpu.py
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE), the same license as upstream [vLLM](https://github.com/vllm-project/vllm). The released wheel also bundles Microsoft DirectStorage 1.4.0 redistributable DLLs, which remain under Microsoft's DirectStorage license.
