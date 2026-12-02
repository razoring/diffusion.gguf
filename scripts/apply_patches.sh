#!/bin/bash
set -e
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR/third_party/llama.cpp"

echo "Applying patches to third_party/llama.cpp..."
for patch in \
    "llama_context_mrope_update.patch" \
    "ggml_cuda_multibucket_graph.patch" \
    "01_tp_allreduce_graph_bf16.patch" \
    "02_async_deltalog_and_dkv.patch" \
    "03_marlin_in_vram_repacker.patch" \
    "04_persistent_sublayer_and_l2.patch" \
    "05_cuda_graphs_and_superpos_hook.patch"; do
    git apply --check "$ROOT_DIR/patches/$patch" 2>/dev/null && git apply "$ROOT_DIR/patches/$patch" || echo "$patch already applied or conflict."
done
echo "Patches applied successfully."
