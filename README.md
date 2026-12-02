# diffusion.gguf

Native lock-free asynchronous sparse random-block diffusion inference engine for causal & hybrid language models on GGML / GGUF runtimes.

---

## 1. Architecture & Inference Engine Design

`diffusion.gguf` replaces sequential token-by-token autoregressive decoding with **Lock-Free Whole-Output Asynchronous Sparse Random-Block Diffusion**. Instead of committing tokens irreversibly one at a time, the engine maintains a live mutable token canvas `[0, L)` and updates sparse micro-blocks in parallel using GPU Tensor Parallelism, in-VRAM Marlin Tensor Core kernels, and Async Sparse DeltaLog state replay.

### 1.1 Core Invariants

- **Zero Token Locking**: There are no `SOFT_LOCKED` or `HARD_LOCKED` token states. Every slot on the canvas `[0, L)` remains 100% overwritable across diffusion passes until global approximate fast-exit equilibrium is reached.
- **Zero Autoregressive Collapse**: Never falls back to sequential `B=1` decoding (`--debug-ar-oracle` is strictly off by default and reserved for unit testing).
- **Zero Speculative Draft Models & Zero MTP**: Operates purely on the unmodified target base model without auxiliary draft models or multi-token prediction (`MTP`) heads.
- **Unmodified GGUF Compatibility**: Reads standard GGUF files directly; all weight repacking (Marlin Tensor Core tiles) happens strictly in-VRAM on model load with **0 MB net VRAM overhead**.

![Parallel Wave Diffusion Pipeline](docs/images/wave_diffusion_pipeline.png)

---

### 1.2 Lock-Free Asynchronous Sparse Random-Block Scheduler

1. **Boltzmann / Gibbs Free-Energy Block Sampling (`Gumbel-top-k`)**:
   At each pass, `k` micro-blocks of size `b` (`W_sparse = k * b`) are sampled without replacement using Boltzmann weights `P(m) ∝ exp(β · F_m) + ε_floor`:
   - `F_m` combines unvisited prior, fixed-point flip residual `fp_resid`, causal `staleness` debt, mean Shannon entropy, wavefront proximity, and block age.
   - Non-zero `ε_floor` (default `0.02`) ensures even previously settled blocks can be revisited and overwritten if context shifts.
2. **On-Manifold Soft-Thinking Top-4 Superposition**:
   Uncertain slots evaluate a continuous L2-norm-preserved Top-4 embedding mixture (`e1, e2, e3, e4`) whose temperature `τ` anneals smoothly with `stable_streak` and re-heats automatically when upstream overwrites inject `staleness`. When all active tokens are sharp, the scheduler switches to a zero-overhead discrete path.
3. **Bidirectional Causal Ripples & Live `ContextTrie(12)` Seeding**:
   - **Forward Ripple**: Token flips inject exponential `staleness` into downstream blocks (`m_dn > m`) and invalidate downstream DeltaLog checkpoints.
   - **Backward Continuation Ripple**: Perplexity spikes on fresh downstream passes nudge upstream blocks (`m - 1`) for re-evaluation.
   - **Virgin Slot Seeding**: Unvisited slots (`visits == 0`) are seeded/re-seeded from an in-flight `ContextTrie(12)` + n-gram transition table without ever overwriting visited neural slots.
4. **Global Approximate Fast-Exit Equilibrium**:
   Terminates when all active blocks `[0, M_active)` have been visited, `mean(fp_resid) <= eq_err_thresh`, `max(fp_resid) <= 0.25`, `max(staleness) <= 0.15`, and rolling flip rate settles (or soft EOG horizon converges).

---

### 1.3 Multi-GPU Tensor Parallelism & CUDA Kernel Stack

- **Tensor Parallelism (`-sm tensor`) & BF16 AllReduce** ([allreduce.cu](third_party/llama.cpp/ggml/src/ggml-cuda/allreduce.cu), [ggml-backend-meta.cpp](third_party/llama.cpp/ggml/src/ggml-backend-meta.cpp)):
  Splits weights across GPUs (`-sm tensor`), uses BF16 wire-type AllReduce, and fixes `ggml-backend-meta` host-RAM over-allocation so 27B+ models run 100% GPU-resident with zero CPU layer offloading.
- **Sharded Multi-GPU Logits Reduction** ([reduce_logits_cuda.cu](src/kernels/reduce_logits_cuda.cu)):
  Runs Split-K Top-4 + online softmax/entropy reduction directly on each GPU's vocab shard and merges only the 4-element partial structs on host, eliminating full-vocab (`248k+` floats/token) D2H copies.
- **Async Sparse DeltaLog & dKV-Cache** ([deltalog.cu](third_party/llama.cpp/ggml/src/ggml-cuda/deltalog.cu), [gated_delta_net.cu](third_party/llama.cpp/ggml/src/ggml-cuda/gated_delta_net.cu), [llama-kv-cache.cpp](third_party/llama.cpp/src/llama-kv-cache.cpp)):
  - **Hybrid / Recurrent Models (e.g. Qwen3.5 / GatedDeltaNet)**: Eliminates `n_rs_seq` state snapshots. Logs Q8_0 `(k, Δ, conv_in)` + FP16 decay `g` per token and caches up to 16 FP16 LRU checkpoints, materializing arbitrary sparse block states in **1 batched kernel launch per GPU** (6 WDDM API calls/pass vs 384).
  - **Attention Layers (dKV-Cache)**: Selectively invalidates only overwritten block ranges via `kv_rm_range` while keeping unselected blocks cached, with 256-aligned `min_n_kv` static padding for stable graph shapes.
- **In-VRAM Marlin Weight Repacker & Fused Sublayers** ([marlin_repack.cu](third_party/llama.cpp/ggml/src/ggml-cuda/marlin_repack.cu), [fused_sublayer.cu](third_party/llama.cpp/ggml/src/ggml-cuda/fused_sublayer.cu)):
  - Repacks `Q4_K`, `Q5_K`, `IQ4_XS`, `Q6_K`, `Q8_0`, and `Q4_0` weight shards in-VRAM at load time (`~110–250 ms`, `0 MB` net VRAM).
  - Dispatches double-buffered SMEM-B 64-row Ampere Tensor Core GEMM (`mma.m16n8k16`) and template-specialized Fused `Gate+Up+GLU` kernels, plus fused `ADD -> RMS_NORM -> MUL` and 2 MB Ampere L2 cache persistence windows.

---

### 1.4 Streaming UI & System Auto-Tuning

- **`diffusion-cli`** ([render_live.cpp](tools/cli/render_live.cpp)): Live 30 Hz UTF-8-aware scrolling ANSI canvas on TTY (highlighting active diffs); clean finalized equilibrium output when piped.
- **`diffusion-server`** ([main.cpp](tools/server/main.cpp)): OpenAI-compatible `/v1/chat/completions` and `/v1/completions` that buffer until global equilibrium with 500 ms SSE keep-alive comments (`: diffusing pass=...`) so overwritten draft tokens never leak.
- **System Auto-Tuner** ([system_tuner.cpp](src/os/system_tuner.cpp)): Probes CPU, RAM, and per-device CUDA VRAM to auto-configure `-sm tensor`, flash attention, `n_ubatch`, and context budgets without OOMs.

---

## 2. Benchmark Results

### 2.1 Hardware Testbed
- **GPUs**: 2x NVIDIA GeForce RTX 3060 12GB (CC 8.6, Total 24 GB VRAM; GPU0 PCIe x16, GPU1 PCIe 3.0 x4).
- **System**: 16 CPU Threads / 47 GB RAM / Windows 11 x64 / CUDA 13.1 / MSVC 2022.
- **Configuration**: Greedy (`temp = 0.0`), zero draft models, zero MTP, unmodified GGUF weights.

### 2.2 Qwen3.8-27B-UD-Q4_K_M (27.3B Hybrid GatedDeltaNet + Attention)
*65 Layers (48 GatedDeltaNet + 16 Full Attention + LM Head) | `-c 16000` | Tensor Parallel (`-sm tensor`)*

| Engine / Workload | Context / Tokens | In-VRAM Repack | Pass Latency | `tok/iter` | Speed (tok/s) | Speedup vs `llama.cpp` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `llama.cpp` (`llama-cli`) | 16000 / 4096 | — | 91.7 ms | 1.00 | 10.90 | 1.00× |
| `diffusion.gguf` (Prose, EOG @ 2267) | 16000 / 2267 | 108.7 ms (0 MB) | **54.8 ms** | **1.29** | **23.52** | **2.16×** |
| `diffusion.gguf` (C++17 Code) | 16000 / 1024 | 242.8 ms (0 MB) | **53.9 ms** | **1.42** | **26.41** | **2.42×** |

### 2.3 Gemma 4 E4B (7.5B Pure Attention)
*Context: 8,192 | 100% GPU Offload (43/43 layers)*

| Engine | Mode | Tokens | Time (s) | Speed (tok/s) | Tokens / Iteration | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `llama.cpp` (`llama-bench`) | Autoregressive (B=1) | 32 | 0.48 | 66.26 | 1.00 | 1.00× |
| `diffusion.gguf` | Native Wave (`W=8`) | 32 | 0.58 | 54.36 | **3.56** | Peak Wave Rate |
| `diffusion.gguf` | Peak Sustained | 256 | 3.12 | **82.05** | 1.13–3.56 | **1.24×** |

---

## 3. Getting Started (Windows + CUDA)

### Prerequisites
- Windows 10/11 x64
- NVIDIA GPU with Compute Capability >= 6.0 (Marlin Tensor Core kernels require Ampere CC >= 8.0)
- CUDA Toolkit 12.x or 13.x
- Visual Studio 2022 (MSVC v143+) with C++17 support
- CMake 3.18+ & Ninja

### Building from Source

```powershell
# Clone repository
git clone https://github.com/razoring/diffusion.gguf.git
cd diffusion.gguf

# Apply ordered upstream llama.cpp patches (if starting from clean submodule)
.\scripts\apply_patches.ps1

# Configure and compile with Ninja + CUDA
cmake -B build-ninja-cuda -G Ninja -DGGML_CUDA=ON -DLLAMA_OPENSSL=OFF -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
cmake --build build-ninja-cuda -j 16

# Run test suite
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\x64;$env:PATH"
ctest --test-dir build-ninja-cuda --output-on-failure
```

---

## 4. Usage

See [deploy.txt](deploy.txt) for quick-start Windows 11 launch commands.

### Interactive & Batch CLI (`diffusion-cli`)

```powershell
.\build-ninja-cuda\bin\diffusion-cli.exe `
    -m "models\Qwen3.8-27B-UD-Q4_K_M.gguf" `
    -c 16000 `
    -n 2048 `
    -temp 0.0 `
    -p "Write a concise history of Computer Science."
```

Key arguments:
- `-m, --model <path>`: Path to unmodified GGUF model file.
- `-p, --prompt <text>`: Single-turn prompt (omit for interactive REPL).
- `-c, --ctx-size <n>`: Context window size (auto-tuned if omitted).
- `-n, --n-predict <n>`: Maximum tokens to generate.
- `-temp <float>`: Sampling temperature (`0.0` for greedy).
- `--block-size <n>`: Micro-block size `b` (default: `4`).
- `--sparse-blocks <n>`: Sparse blocks `k` sampled per pass (default: `1`, `W_sparse = k * b`).
- `--boltzmann-beta <f>`, `--boltzmann-floor <f>`: Boltzmann block sampling inverse temperature & revisit floor.
- `--no-eog-trim`: Disable dynamic soft EOG horizon trimming.
- `--stats`: Print JSON diffusion throughput & convergence metrics.

### OpenAI-Compatible HTTP Server (`diffusion-server`)

```powershell
.\build-ninja-cuda\bin\diffusion-server.exe `
    -m "models\Qwen3.8-27B-UD-Q4_K_M.gguf" `
    -c 16000 `
    --host 0.0.0.0 `
    --port 8080
```

---

## 5. Acknowledgements

This project builds on top of [llama.cpp](https://github.com/ggerganov/llama.cpp) and the GGML tensor library. We express our gratitude to Georgi Gerganov and the entire llama.cpp open-source community.
