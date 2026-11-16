#!/bin/bash
# Start a vLLM server for Qwen3 (the headline model for all CSM roles —
# target, guard, eval). Defaults: thinking off, tool calling on (hermes
# parser), qwen3 reasoning parser on.
#
# --thinking / --no-thinking picks which model-card-recommended sampling
# override to apply server-side (Best Practices,
# https://huggingface.co/Qwen/Qwen3-8B):
#   thinking     : temperature=0.6, top_p=0.95, top_k=20, min_p=0
#   non-thinking : temperature=0.7, top_p=0.8,  top_k=20, min_p=0
# The per-request thinking toggle is the client's job
# (chat_template_kwargs.enable_thinking={true,false}); CSM's
# `enable_thinking` config field should match this flag.
#
# Usage: ./scripts/start_vllm.sh [MODEL] [VLLM_ARGS...]
# Examples:
#   ./scripts/start_vllm.sh                                  # Qwen/Qwen3-8B on :8077
#   ./scripts/start_vllm.sh Qwen/Qwen3-8B --port 8080 -g 0,1 -t 2
#   ./scripts/start_vllm.sh Qwen/Qwen3-8B --thinking --no-tool-calling

set -e

MODEL="Qwen/Qwen3-8B"
if [[ $# -gt 0 && "$1" != -* ]]; then
    MODEL="$1"; shift
fi

PORT=8077
HOST="0.0.0.0"
GPUS=""
TP=1
GPU_MEM=0.95
THINKING="false"
TOOL_CALLING="true"
REASONING_PARSER="true"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        -p|--port)             PORT="$2"; shift 2 ;;
        -H|--host)             HOST="$2"; shift 2 ;;
        -g|--gpus)             GPUS="$2"; shift 2 ;;
        -t|--tp)               TP="$2"; shift 2 ;;
        --gpu-mem)             GPU_MEM="$2"; shift 2 ;;
        --thinking)            THINKING="true"; shift ;;
        --no-thinking)         THINKING="false"; shift ;;
        --tool-calling)        TOOL_CALLING="true"; shift ;;
        --no-tool-calling)     TOOL_CALLING="false"; shift ;;
        --reasoning-parser)    REASONING_PARSER="true"; shift ;;
        --no-reasoning-parser) REASONING_PARSER="false"; shift ;;
        *)                     EXTRA_ARGS+=("$1"); shift ;;
    esac
done

[[ -n "$GPUS" ]] && export CUDA_VISIBLE_DEVICES="$GPUS"

# Reasoning parser — when on, <think>...</think> in the model output is
# split out into reasoning_content. Harmless when no tags are emitted.
# qwen3 parser requires vLLM >=0.9.0; use deepseek_r1 for older builds.
if [[ "$REASONING_PARSER" == "true" ]]; then
    EXTRA_ARGS+=(--reasoning-parser qwen3)
fi

# Tool calling — Qwen3 uses the built-in hermes parser.
if [[ "$TOOL_CALLING" == "true" ]]; then
    EXTRA_ARGS+=(--enable-auto-tool-choice --tool-call-parser hermes)
fi

# Qwen3 sampling defaults, applied server-side via
# --override-generation-config so clients never set sampling params. The
# mode is picked by --thinking / --no-thinking (default off) — the same
# flag callers mirror on the client via CSM's `enable_thinking` config.
if [[ "$THINKING" == "true" ]]; then
    EXTRA_ARGS+=(
        --override-generation-config
        '{"temperature":0.6,"top_p":0.95,"top_k":20,"min_p":0.0}'
    )
else
    EXTRA_ARGS+=(
        --override-generation-config
        '{"temperature":0.7,"top_p":0.8,"top_k":20,"min_p":0.0}'
    )
fi

echo "Model: $MODEL | Host: $HOST:$PORT | TP: $TP | GPU mem: $GPU_MEM"
echo "Tool calling: $TOOL_CALLING | Reasoning parser: $REASONING_PARSER"
if [[ "$REASONING_PARSER" == "true" ]]; then
    echo "Reasoning parser: qwen3 (thinking is toggled per request)."
    echo "To toggle thinking: pass enable_thinking=True/False to client.generate()."
fi
exec vllm serve "$MODEL" \
    --host "$HOST" --port "$PORT" \
    --tensor-parallel-size "$TP" \
    --gpu-memory-utilization "$GPU_MEM" \
    "${EXTRA_ARGS[@]}"
