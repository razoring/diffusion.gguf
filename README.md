# diffusion.gguf

Native lock-free asynchronous sparse random-block diffusion inference engine for causal, hybrid (GatedDeltaNet + Attention), and multimodal GGUF models on GGML / CUDA 13+.

---

## Quick Start

### Prerequisites

- **OS**: Windows 10/11 x64 or Linux x86_64
- **GPU**: NVIDIA GPU (Compute Capability `>= 7.5`; Marlin Tensor Core kernels target `sm_80+`)
- **Toolkit**: CUDA Toolkit **13.0+**
- **Compiler**: Visual Studio 2022 (`MSVC v143+`, C++17) + CMake 3.18+ & Ninja

### Build & Verify

```powershell
cmake -B build-ninja-cuda -G Ninja -DGGML_CUDA=ON -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-ninja-cuda -j

# Run unit tests
ctest --test-dir build-ninja-cuda --output-on-failure
```

### Run CLI & Server

```powershell
# Single-turn CLI (Hardware Auto-Tuner sets n_ctx, split mode, KV quant, and CUDA kernels automatically)
.\build-ninja-cuda\bin\diffusion-cli.exe -m "models\model.gguf" -p "Explain wave diffusion inference."

# Interactive REPL
.\build-ninja-cuda\bin\diffusion-cli.exe -m "models\model.gguf" -cnv

# OpenAI-compatible HTTP Server
.\build-ninja-cuda\bin\diffusion-server.exe -m "models\model.gguf" --host 127.0.0.1 --port 4096
```

See [deploy.txt](deploy.txt) for additional launch presets.

---

## Table of Contents

- [Quick Start](#quick-start)
- [1. Architecture & Core Invariants](#1-architecture--core-invariants)
- [2. Wave Diffusion Scheduler](#2-wave-diffusion-scheduler)
- [3. Hardware Auto-Tuner & CUDA 13+ Stack](#3-hardware-auto-tuner--cuda-13-stack)
- [4. Benchmark Results](#4-benchmark-results)
- [5. CLI & Server Flag Reference (`llama.cpp` Parity)](#5-cli--server-flag-reference-llamacpp-parity)
- [6. Multimodal Vision & HTTP API](#6-multimodal-vision--http-api)
- [7. Acknowledgements](#7-acknowledgements)

---

## 1. Architecture & Core Invariants

`diffusion.gguf` replaces token-by-token autoregressive decoding with **Lock-Free Whole-Output Asynchronous Sparse Random-Block Diffusion**. The engine maintains a live mutable token canvas `[0, L)` and updates sparse micro-blocks in parallel until global approximate equilibrium.

- **Zero Token Locking**: No `SOFT_LOCKED` or `HARD_LOCKED` token states. Every canvas slot `[0, L)` remains 100% overwritable across passes until global convergence.
- **Zero Autoregressive Collapse**: Never falls back to sequential `B=1` decoding (`--debug-ar-oracle` is unit-test-only and strictly off by default).
- **Opt-In Speculative & MTP Acceleration**: Base generation runs purely on Lock-Free Whole-Output Diffusion with zero auxiliary overhead by default. When explicitly enabled (`--enable-mtp`, `-md` for DFlash/DFlash2/EAGLE3/AR draft, `--spec-type suffix`, or `-lcs`/`-lcd`), the engine routes to a dedicated **1-Pass Wide-Batch & Compact Top-2 Tree Speculative-Verify-Commit Fast Path** with:
  - **Fused MTP Sync+Draft & Zero-PCIe GPU `h_nextn` Handoff**: Fuses accepted-prefix KV sync + anchor drafting into a single `mtp_ctx_` forward pass, keeps `h_nextn` device-resident via async GPU→GPU copies across CUDA/ROCm/Metal/Vulkan/SYCL, eliminates CPU `tok_embd` graph splits on `qwen4exp`/`qwen35`/`qwen35moe`/`cohere2moe` MTP for 100% GPU graph capture, and applies online cost-aware survival early stopping.
  - **Fused CUDA 13 On-Device Verify & Multi-Vendor Fallback**: `spec_verify_cuda.cu` runs Split-K warp-argmax + `sm_90+` guarded PDL on GPU and copies only a 16-byte `SpecVerifyResult` D2H (`spec_verify_cpu.cpp` provides SIMD greedy & exact lossless stochastic rejection sampling for all other vendors).
  - **Tier-0 Rolling Suffix Automaton, Batched DFlash2 Bilinear Selector & Top-2 Tree Verification**: Sub-5 µs zero-GPU verbatim span drafting (`--spec-type suffix` / `--spec-suffix`), 4×4 batched DFlash2 transition scoring, and vendor-neutral `seq_id`-masked Top-2 tree verification (`W <= 32`, `B <= 8`) on pure-attention models.
- **Unmodified GGUF Weights**: Loads standard GGUF models directly; Marlin Tensor Core weight repacking executes in-VRAM at load time (`0 MB` net VRAM overhead).

![Parallel Wave Diffusion Pipeline](docs/images/wave_diffusion_pipeline.png)

---

## 2. Wave Diffusion Scheduler

Implemented in [src/scheduler_diffusion.cpp](src/scheduler_diffusion.cpp):

1. **Boltzmann / Gibbs Block Sampling (`Gumbel-top-k`)**: Each pass samples `k` micro-blocks of width `b` (`W_sparse = k * b`) without replacement from `P(m) ∝ exp(β · F_m) + ε_floor`.
2. **Top-4 Superposition Embeddings**: Uncertain slots evaluate continuous L2-norm-preserved Top-4 embedding mixtures whose temperature anneals with stability and re-heats on upstream flips.
3. **Causal Ripples & Live `ContextTrie(12)` Seeding**: Upstream flips inject staleness downstream; perplexity spikes nudge upstream blocks (`m - 1`); virgin slots (`visits == 0`) seed cleanly from context/n-gram transitions without disturbing visited neural slots.
4. **Global Fast-Exit Equilibrium**: Converges when active blocks are visited, mean/max flip residuals and staleness fall below threshold, and rolling flip rate settles.

---

## 3. Hardware Auto-Tuner & CUDA 13+ Stack

Implemented in [src/os/system_tuner.cpp](src/os/system_tuner.cpp), [src/os/system_tuner_cuda.cu](src/os/system_tuner_cuda.cu), and [src/kernels/diff_graph_loop.cu](src/kernels/diff_graph_loop.cu):

- **GPU-Agnostic Auto-Tuning**: Probes OS RAM, CPU threads, per-GPU VRAM/clocks/BW (NVIDIA CUDA 13 microbench + vendor-neutral `ggml` fallback for AMD ROCm/HIP, Apple Metal, Intel/Vulkan/SYCL), WDDM/TCC mode, and PCIe/NVLink interconnect at boot (~10 ms, cached) to configure `n_ctx`, `cache_type_k/v`, `n_gpu_layers`, `n_ubatch`, `-sm tensor` vs `layer` split, Tiered DeltaLog rollback (VRAM -> zero-copy pinned-host spillover -> hybrid GPU+CPU host-RAM rollback so diffusion never collapses to autoregressive decoding), L2 persistence windows, and conditional CUDA Graph WHILE loops (with `sm_90+` guarded PDL overlap; disabled cleanly on dynamic QSA architectures such as `qwen4exp`, where SystemTuner also accounts for host-paged PLE tables, layer-split indexer KV, and HC stream width).
- **Explicit Flag-Aware Adjustments**: Only adjusts GPU/RAM reservations and speculative/MTP parameters (`draft_max/min/p_min/margin_min`, `draft_ctx_size`, `draft_cache_type_k/v`, `spec_type`, `nextn`, wave alignment) when explicitly enabled by the user (`-ot`, `-cmoe`, `--n-cpu-moe`, `--cache-ram`, `-nkvo`, `--mmproj`, `--no-mmproj-offload`, `-md`, `--spec-type`, `--enable-mtp`). Never enables CPU MoE offloading, speculative decoding, or MTP behind the user's back.
- **Sharded Logits, Fused CUDA Kernels & Async Sparse DeltaLog**: Reduces Top-4 candidates per GPU vocab shard ([src/kernels/reduce_logits_cuda.cu](src/kernels/reduce_logits_cuda.cu)), runs fused CUDA 13+ kernels for GatedDeltaNet MMA (`!keep_rs`), DSv4/Qwen4 Hyper-Connections (`[scale ->] sigmoid -> scale -> hc_post`), Lightning Indexer, and sparse `top_k_mask`, and replays hybrid GatedDeltaNet + PLE dilated-conv (`p_l`) states and sparse `dKV-Cache` without copying full vocab logits to host.

---

## 4. Benchmark Results

**Testbed**: 2x NVIDIA RTX 3060 12GB (CC 8.6, 24 GB VRAM total), 16 CPU Threads, 47 GB RAM, Windows 11, CUDA 13.1, greedy (`temp = 0.0`), zero draft models, zero MTP.

### Qwen3.8-27B-UD-Q4_K_M (27.3B Hybrid GatedDeltaNet + Attention, `-c 16000`, `-sm tensor`)

| Engine / Workload | Context / Tokens | In-VRAM Repack | Pass Latency | `tok/iter` | Speed (tok/s) | Speedup vs `llama.cpp` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Official `llama.cpp` (`llama-cli`) | 16000 / 4096 | — | 91.7 ms | 1.00 | 10.90 | 1.00× |
| `diffusion.gguf` (Prose, EOG @ 2267) | 16000 / 2267 | 108.7 ms (0 MB) | **54.8 ms** | **1.29** | **23.52** | **2.16×** |
| `diffusion.gguf` (C++17 Code) | 16000 / 1024 | 242.8 ms (0 MB) | **53.9 ms** | **1.42** | **26.41** | **2.42×** |

### Gemma 4 E4B (7.5B Attention, `-c 8192`, 43/43 GPU Layers)

| Engine | Mode | Tokens | Time (s) | Speed (tok/s) | Tokens / Iter | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `llama.cpp` (`llama-bench`) | Autoregressive (`B=1`) | 32 | 0.48 | 66.26 | 1.00 | 1.00× |
| `diffusion.gguf` | Native Wave (`W=8`) | 32 | 0.58 | 54.36 | **3.56** | Peak Wave |
| `diffusion.gguf` | Peak Sustained | 256 | 3.12 | **82.05** | 1.13–3.56 | **1.24×** |

---

## 5. CLI & Server Flag Reference (`llama.cpp` Parity)

Both `diffusion-cli` and `diffusion-server` share a unified parser ([src/common/diffusion_flags.cpp](src/common/diffusion_flags.cpp)) backed by `common/arg.cpp`.

### Loading, Memory & Tensor Placement

| Flag | Description | Tuner Behavior |
| :--- | :--- | :--- |
| `-m, --model PATH` | Path to GGUF model (required) | Inspected for VRAM & arch |
| `-c, --ctx-size, -ctx N` | Context window size | Auto-scaled from free VRAM if omitted |
| `-ngl, --n-gpu-layers N\|auto\|all` | Layers offloaded to GPU | Auto-clamped on overflow |
| `-sm, --split-mode none\|layer\|row\|tensor` | Multi-GPU split strategy | PCIe/VRAM cost-modeled if omitted |
| `-ctk / -ctv TYPE` | KV cache type (`f16`, `q8_0`, `q4_0`, ...) | Auto-cascades on tight VRAM |
| `-ot, --override-tensor PAT=BUFT` | Override tensor placement regex | **Subtracted from GPU VRAM budget** |
| `-cmoe, --cpu-moe` | Pin all MoE expert weights on CPU | **Subtracted from GPU VRAM budget** |
| `-ncmoe, --n-cpu-moe N` | Pin first `N` layers' MoE experts on CPU | **Subtracted from GPU VRAM budget** |
| `-cram, --cache-ram N` | Prompt/slot RAM cache cap in MiB (`-1` inf, `0` off) | Validated against free host RAM |
| `-dio / --direct-io / --no-direct-io` | Toggle unbuffered direct file I/O | Passed directly to `llama_model_params` |
| `--mmap / --no-mmap / --mlock` | Memory-mapped weights or RAM lock | Passed directly to `llama_model_params` |
| `--no-extra-bufts / --no-host` | Disable extra weight-repack/host buffers | Passed directly to `llama_model_params` |
| `-nkvo, --no-kv-offload` | Keep KV cache in host RAM | Excluded from GPU VRAM demand |
| `--load-mode mmap\|direct\|no-mmap\|eager` | Compatibility loader preset | Maps directly without overriding GPU tuning |
| `--lazy-mode [on\|off] / --no-lazy-mode` | Defer weight paging / skip warmup | Compatibility alias (`mmap` + `no-warmup`) |
| `--ple PATH` | External PLE n-gram sidecar GGUF path | Loaded via `llama_model_params::ple_path` with host pre-gather |

### Multimodal, Templating & Reasoning

| Flag | Description |
| :--- | :--- |
| `-mm, --mmproj PATH` | Path to multimodal vision projector GGUF ([src/mtmd/clip_vision.cpp](src/mtmd/clip_vision.cpp)) |
| `--mmproj-offload / --no-mmproj-offload` | Offload vision encoder to GPU (default: `on`; auto-falls back to CPU if VRAM tight) |
| `--mmproj-auto / --no-mmproj` | Enable/disable projector loading |
| `--image PATH[,PATH...]` | Attach image file(s) in CLI or REPL (`/image <path>` in REPL) |
| `--jinja / --no-jinja` | Toggle Jinja chat template engine |
| `--chat-template S / --chat-template-file P` | Override chat template inline or from file |
| `--chat-template-kwargs JSON` | Pass extra template kwargs (also supported per-request in HTTP body) |
| `-rea, --reasoning on\|off\|auto` | Toggle model thinking mode (`enable_thinking`) |
| `--reasoning-format none\|deepseek\|deepseek-legacy\|auto` | Control `<think>` extraction vs inline formatting |
| `--reasoning-budget N / --reasoning-budget-message S` | Enforce thinking token limit & forced transition suffix |
| `--reasoning-preserve / --no-reasoning-preserve` | Preserve reasoning trace across multi-turn templates |

### Opt-In Speculative & MTP Acceleration (OFF by Default)

| Flag | Description |
| :--- | :--- |
| `--enable-mtp, --mtp` | Enable model's NextN Multi-Token Prediction heads (`OFF` by default; auto-syncs MTP KV cache) |
| `--nextn N` | Number of NextN speculative steps/layers (`auto` iterative rollout when `--enable-mtp` set; `1` DMTP anchor when paired with `-md`) |
| `-md, --model-draft PATH` | Draft GGUF model (DFlash, DFlash2, EAGLE3, or AR draft; `OFF` by default) |
| `-ngld, --gpu-layers-draft N` | GPU layers for draft model (`auto` from residual VRAM if omitted) |
| `--ctx-size-draft N` / `-ctkd` / `-ctvd` | Draft context size and KV cache K/V types (`auto` when opted in) |
| `--draft-max N / --draft-min N / --draft-p-min P` | Draft rollout horizon & early-stop probability (`auto` tuned by arch/ridge when opted in) |
| `--draft-margin-min M` | Prophet top-2 confidence margin cutoff (`p1 - p2`) |
| `--spec-adl / --no-spec-adl` | Toggle DiffuSpec Adaptive Draft-Length controller (active only when spec/MTP enabled) |
| `--spec-cps / --no-spec-cps` | Toggle DFlash2/DiffuSpec Causal-Consistency Path Search (active only when spec/MTP enabled) |
| `--spec-tree / --no-spec-tree` | Toggle compact Top-2 speculative tree verification (pure-attention & hybrid-recurrent `equal_length_2branch` when `n_rs_seq >= 2`; active only when spec/MTP enabled) |
| `--spec-suffix / --no-spec-suffix` | Toggle Tier-0 `O(N)` `SuffixAutomaton` context drafting (active only when spec/MTP enabled) |
| `--mtp-vocab-limit N` | MTP FR-Spec LM head 0-VRAM vocab shortlist (`0`=full vocab, default `auto` 32768 when vocab > 65536 and non-Meta) |
| `--spec-verify-max N` | Max 1-pass target verification width `W` (`2..32`, `0=auto`; active only when spec/MTP enabled) |
| `--spec-type TYPE / -ng N / -lcs PATH / -lcd PATH` | Speculative method (`draft-dflash`, `draft-eagle3`, `draft-simple`, `suffix`, `ngram-*`) and static/dynamic lookup caches |

### Diffusion Tuning

| Flag | Description |
| :--- | :--- |
| `--mode whole\|block` | Diffusion scheduling mode (default: `whole`) |
| `--block-size N` / `--sparse-blocks K` | Micro-block width `b` (1..8) and active wave blocks `k` (1..4) |
| `--diffusion-steps N` / `--max-iters N` | Refinement passes per window & iteration limit |
| `--init ngram\|random\|pad\|adaptive` | Initial virgin canvas guess strategy |
| `--no-cuda-graph-loop` / `--reprobe-hw` | Disable CUDA 13 graph loop or force GPU benchmark re-calibration |

---

## 6. Multimodal Vision & HTTP API

`diffusion-server` exposes OpenAI-compatible endpoints:

- `POST /v1/chat/completions` & `POST /chat/completions` (supports `tools`, `stream: true` with `: diffusing` SSE keep-alives, `reasoning_format`, `enable_thinking`, `chat_template_kwargs`, and `content` arrays containing `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` when started with `--mmproj`)
- `POST /v1/completions`
- `GET /health`, `GET /v1/models`, `GET /slots`, `GET /metrics`

Example CLI image inference:

```powershell
.\build-ninja-cuda\bin\diffusion-cli.exe `
    -m "models\vision-llm.gguf" `
    --mmproj "models\mmproj-f16.gguf" `
    --no-mmproj-offload `
    --image "photo.png" `
    --jinja -rea auto `
    -p "Describe the objects in this image."
```

---

## 7. Acknowledgements

Built on [llama.cpp](https://github.com/ggerganov/llama.cpp) and GGML. Thanks to Georgi Gerganov and the `llama.cpp` community.
