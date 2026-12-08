# MoE / Qwen4 & Hybrid Speculative Decoding & MTP Engineering Report

## Implemented Optimizations

1. **Base Decode & Partial-MoE Offload (`Phase 0 & Phase 1`)**
   - **External PLE sidecar & Host Pre-Gather**: Added `--ple <path.gguf>` (`llama_model_loader::add_sidecar_gguf`, `llm_graph_input_qwen4exp_ple`, and `host_pregather` in `build_inp_embd()`) to gather CPU-resident token/PLE rows before graph dispatch so target forward graphs stay single-split (`n_splits = 1` under full GPU offload).
   - **MoE CUDA Graphs & 3D Marlin TensorCore Kernels**: Unlocked CUDA Graph capture for `GGML_OP_MUL_MAT_ID` (`ggml_cuda_graph_check_compability()`), implemented slice-by-slice 3D repack (`ggml_cuda_marlin_repack_tensor_3d`, ~1–2 MB scratch), `marlin_mmid_w1_kernel` (`W = 1`), `__ballot_sync` active-expert compaction (`marlin_compact_active_experts_kernel`), and double-buffered SMEM `marlin_mmid_batch_kernel` (`W >= 2`) across `Q4_K, Q5_K, IQ4_XS, Q6_K, Q8_0, Q4_0`.
   - **Zero-Sync Recurrent State Rollback**: Fixed `gated_delta_net.cu` (`target_slot < K`) so `n_accepted == 0` writes snapshot slot `n_tokens - 1`, gated `keep_rs` snapshots in `delta-net-base.cpp` to `n_seq_tokens <= 32` to preserve chunked `gdn_mma` prefill speed, wired `rs_idx` copy in `llama_memory_recurrent::seq_cp()`, and enabled `n_rs_seq` auto-sizing in `SystemTuner`.
   - **MoE Cost Model & CPU Thread Scaling**: Extracted `n_expert`, `n_expert_used`, and `moe_exps_bytes` from GGUF in `SystemTuner`; switched `-sm tensor` vs `layer` estimation to active MoE weight bytes `B_active(W)`; prevented `n_gpu_layers >= 999` from clamping CPU threads to `<= 8` when `-ncmoe` / `-cmoe` / `-ot` CPU expert offload is active; removed dummy MoE token padding (`fallback_tok`) for `W_eval <= 16`.

2. **MTP 2x Acceleration (`Phase 2`)**
   - **FR-Spec 0-VRAM LM Head Shortlist**: Added `--mtp-vocab-limit N` (auto `32768` when `n_vocab > 65536` on non-Meta backends) via zero-copy `ggml_view_2d` in `llm_graph_context::build_mtp_output_head()` across `qwen4exp`, `qwen35`, `qwen35moe`, `step35`, `hy-v3`, and `cohere2moe`, plus fixed downstream host/CUDA logit reduction bounds via `llama_get_logits_vocab_count()`.
   - **Device `h` Handoff & Meta Unwrapping**: Updated `copy_nextn_h_to_tensor()` to resolve `Meta(` shards via `ggml_backend_meta_get_tensor_all_devs`.

3. **Speculative Decoding 4x Stack (`Phase 3`)**
   - **Tier-0 `O(N)` `SuffixAutomaton`**: Replaced multi-map hashing with unified `SuffixAutomaton` (`src/spec/suffix_automaton.h/.cpp`) tracking `last_pos` and `prev_pos`, integrated into both `DiffusionSpeculator` and MTP loops.
   - **Zero-PCIe GPU Feature Gather & Encode->Decode Handoff**: Added `spec_feature_gather_cuda` (`src/kernels/spec_feature_gather_cuda.cu`) and `llama_get_layer_inp_device_ptrs` / `llama_set_embd_device_input` / `llama_set_skip_host_layer_inp_copy` so DFlash/DFlash2/EAGLE3 gather target hidden states and run `encode -> decode` without host roundtrips when all extracted layers reside on the same CUDA device.
   - **GPU Stochastic Verify & Hybrid 2-Branch Trees**: Added `spec_verify_stochastic_cuda` and `spec_verify_stochastic_cuda_shards` (Split-K online LogSumExp + Gumbel-Max exact residual resampling) and added `equal_length_2branch` tree batching for hybrid-recurrent models (`n_seq_max >= 2`).

## Verification Results (2x NVIDIA RTX 3060 12GB, Windows 11, CUDA 13.1)

### Unit Test Suite (`ctest --test-dir build-ninja-cuda -j1`)
- **13 / 13 CTest suites passed (100%, 13.62 s)**:
  - `test_marlin_and_sharded_logits`: Sharded logits Top-4 parity across 2 GPUs, 2D Marlin GEMM (`cos > 0.9995`), 3D Marlin MoE (`E=16, W={1,4}`, `cos > 0.9990`) + CUDA Graph stats on `MUL_MAT_ID`, GPU stochastic speculative verify (single GPU + sharded + residual + all-accept bonus), and `spec_feature_gather_cuda` parity.
  - `test_qwen4exp_ops`: 7/7 CPU vs CUDA parity checks including `gated_delta_net_rs_k4` (`K = 4, T = 4`) exercising `n_accepted == 0` rollback slot capture.
  - `test_phase_optimizations`: `SuffixAutomaton` `O(N)` matching and `prev_pos` resolution, `--ple` / `--lazy-mode [on|off]` / `--mtp-vocab-limit` flag parsing, and `SystemTuner` MoE thread scaling + FR-Spec `32768` defaults with strict opt-in invariants.
  - All other existing tests (`test_utf8`, `test_diff_device`, `test_cuda13_graph_loop`, `test_diffusion_mock`, `test_pos_remapping`, `test_system_tuner`, `test_cli_server_flags`, `test_mtmd_clip`, `test_chat_template`, `test_deltalog_tiered`) passed.

### Live Model Benchmarks (`models/Qwen3.8-27B-UD-Q4_K_M.gguf`, 16.56 GB, `DIFFUSION_PROFILE_SPEC=1`)

| Mode / Command Highlights | GPUs / Split | Rollback | `marlin_repacked` | `n_splits` | CUDA Graph Hits/Misses | Measured Decode Speed |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Base AR (`--block-size 1 --diff-steps 1`, `n=64`) | 2x 3060 (`tensor`) | DeltaLog | 774 | 1 | — | **23 tok/s** (`64 tok / 2759 ms`) |
| `--enable-mtp` (`n=128`, `f16` KV) | 2x 3060 (`tensor`, `nextn=3`) | Native RS (`n_rs_seq=5`, `0.3ms`) | 789 | 1 | `13152 / 594` (95.7%) | **37.02 tok/s** (accept `78/145`, 53.8%) |
| `--enable-mtp --lazy-mode on -ctk q4_0 -ctv q4_0` (`n=256`) | 2x 3060 (`tensor`, `nextn=3`) | Native RS (`n_rs_seq=5`, `0.7ms`) | 789 | 1 | `27610 / 638` (97.7%) | **36.86 tok/s** (accept `152/288`, 52.8%) |
| `-sm none -ngl 38 --enable-mtp` (single-GPU + CPU offload, `n=64`) | 1x 3060 + 8 CPU threads | Native RS (`n_rs_seq=5`, `0.2ms`) | 232 | 58 | `828 / 65` (92.7%) | **4.52 tok/s** (`cost_ratio=0.010`, FR-Spec `t_dft=212.5ms`) |
| `--spec-type suffix -sm tensor --reasoning off` (code refactor `n=308`) | 2x 3060 (`tensor`) | Native RS (`n_rs_seq=8`, `0.3ms`) | 774 | 1 | `47730 / 1548` (96.9%) | **27.98 tok/s** (accept `116/256`, 45.3%) |
