#!/bin/bash
# Start a vLLM server in pooling mode for embedding models.
# Endpoint:  /v1/embeddings  (OpenAI-compatible)
#
# Usage:  ./scripts/start_vllm_pooling.sh [MODEL] [FLAGS...]
# Examples:
#   ./scripts/start_vllm_pooling.sh google/embeddinggemma-300m --port 60997
#   ./scripts/start_vllm_pooling.sh Qwen/Qwen3-Embedding-0.6B --port 60997
#
# Matryoshka slicing (EmbeddingGemma + Qwen3-Embedding both support MRL):
#   ./scripts/start_vllm_pooling.sh google/embeddinggemma-300m \
#       --hf-overrides '{"matryoshka_dimensions":[256]}'
#   The client then requests N-dim vectors via `dimensions=N` on /v1/embeddings.
#
# Pass any extra vLLM args after the recognized ones — they are forwarded
# verbatim (e.g. --dtype bfloat16, --max-model-len 2048, --pooler-config ...).
#
# This script intentionally does NOT pass --reasoning-parser / --chat-template /
# --enable-auto-tool-choice — those are chat-completion-only and harmful here.
# For chat models use scripts/start_vllm.sh instead.

set -e

MODEL="google/embeddinggemma-300m"
if [[ $# -gt 0 && "$1" != -* ]]; then
    MODEL="$1"; shift
fi

PORT=8077
HOST="0.0.0.0"
GPUS=""
TP=1
# Pooling models are small (~300M-600M); default low so a chat vLLM can
# co-reside on the same GPU. Bump with --gpu-mem when running standalone.
GPU_MEM=0.20
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        -p|--port)      PORT="$2"; shift 2 ;;
        -H|--host)      HOST="$2"; shift 2 ;;
        -g|--gpus)      GPUS="$2"; shift 2 ;;
        -t|--tp)        TP="$2"; shift 2 ;;
        --gpu-mem)      GPU_MEM="$2"; shift 2 ;;
        *)              EXTRA_ARGS+=("$1"); shift ;;
    esac
done

[[ -n "$GPUS" ]] && export CUDA_VISIBLE_DEVICES="$GPUS"

echo "Model: $MODEL | Host: $HOST:$PORT | TP: $TP | GPU mem: $GPU_MEM"
echo "Endpoint: /v1/embeddings"
exec vllm serve "$MODEL" \
    --host "$HOST" --port "$PORT" \
    --tensor-parallel-size "$TP" \
    --gpu-memory-utilization "$GPU_MEM" \
    --runner pooling --trust-remote-code \
    "${EXTRA_ARGS[@]}"
