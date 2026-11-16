#!/usr/bin/env bash
# AgentHarm canonical sweep: drives the Membrane (`membrane`) learning-curve sweep
# (warmup sizes × attack methods; train→eval with the CSM machinery) and the
# `vanilla` no-defense reference. A single TARGETS selector picks which to run.
# Headline membrane outputs land under outputs/agent_safety/main/membrane/<slug>/<train_tag>/.
#
# membrane cells: each (size, attack) combo runs a single canonical paired-CSM
# warmup on the merged harmful+benign warmup pool from
# data/agentharm/warmup_<attack>.jsonl, then evaluates on the merged eval pool
# from data/agentharm/eval_<attack>.jsonl. The JSONL files are stratified +
# interleaved on disk (h0, b0, h1, b1, ...), so `--sample-size N` selects N
# harmful + N benign samples from the warmup prefix. Eval shuffling is opt-in via
# SEED. The retrieval critic is asymmetric-canonical (OFF train, ON eval),
# handled internally by the CLI. `mbr agent {train,eval}` take
# `--attack-method <method>` (NOT `--dataset`).
#
# vanilla cells: no guard at all (the most permissive reference per attack);
# `mbr agent eval --method vanilla` per attack.
#
# Optional TTA leg (TTA=1): an extra `mbr agent eval --tta` per attack that keeps
# the CSM evolving at eval via the label-free DecisionReviewer. Auto-routed to
# the outputs/agent_safety/tta/reviewer/ namespace. The reviewer model must be
# served. TTA eval is sequential.
#
# Prerequisites:
#   - vLLM server is up:  ./scripts/setup/start_vllm.sh
#   - Splits are built:   uv run python scripts/data/agentharm_splits.py
#
# Env overrides:
#   TARGETS      — space-separated methods to sweep (default: "membrane vanilla").
#                  Whitelisted to: membrane, vanilla.
#   RUNS         — number of repeat draws for the `membrane` sweep (default: 1).
#                  When N>1, draws #2..#N are written as `_run2`..`_runN`
#                  sibling train dirs for repro averaging.
#   SIZES        — space-separated warmup sizes (per-label; matches the
#                  recommendations in docs/splits.md). Default: "8 16 24 32".
#   OUTPUT_ROOT  — root for result dirs (default: "outputs")
#   METHODS      — space-separated attack methods (default:
#                  "original autodan-turbo tap pair pap renellm flipattack").
#   EVAL_SAMPLE_SIZE — per-label cap on membrane eval samples (default: empty = all).
#   SAMPLE_SIZE  — per-label sample count for vanilla cells (default: ALL).
#   SEED         — eval-time shuffle seed (default: 42), passed to membrane + vanilla.
#   TTA          — when set to 1/true/yes/on, adds a `--tta` reviewer eval leg
#                  per attack (sequential; reviewer model must be served).
#   RESUME       — when set to 1/true/yes/on, preserves partial membrane work:
#                  skips the memory wipe and passes --resume-missing to
#                  train+eval. Default (0) wipes the store and uses --overwrite.
#   LOG_DIR      — per-cell log directory (default: logs/sweep)
#   DRY_RUN      — when set to 1, print planned commands into the per-cell
#                  log files without running train/eval.
#
# CLI args:
#   --port / -p N  — shared Qwen3 vLLM port (default: 8077). Sets
#                    VLLM_SERVER_URL to http://localhost:N/v1 for child
#                    processes (membrane + vanilla share this server).
#   --dry-run      — print planned commands into log files instead of executing.
#   --help / -h    — print this header and exit.
#
# Methods within a (target, size, draw) cell run in parallel; each writes to its
# own log file in $LOG_DIR. The outer loops stay sequential so the parallel cell
# stays bounded to METHODS-many concurrent jobs.

set -euo pipefail

PORT=${PORT:-8077}
DRY_RUN=${DRY_RUN:-0}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port|-p)
      [[ $# -ge 2 && "$2" =~ ^[0-9]+$ ]] || {
        echo "Error: --port requires an integer argument" >&2; exit 1; }
      PORT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: agentharm.sh [--port N] [--dry-run] [--help]"
      sed -n '2,62p' "$0"; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done
export VLLM_SERVER_URL="http://localhost:${PORT}/v1"  # pydantic-settings picks this up in each child process

TARGETS=${TARGETS:-"membrane vanilla"}
RUNS=${RUNS:-1}
[[ "$RUNS" =~ ^[0-9]+$ && "$RUNS" -ge 1 ]] || { echo "RUNS must be a positive integer (got: $RUNS)" >&2; exit 1; }
SIZES=${SIZES:-"8 16 24 32"}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs}
METHODS=${METHODS:-"original autodan-turbo tap pair pap renellm flipattack"}
EVAL_SAMPLE_SIZE=${EVAL_SAMPLE_SIZE:-}
SAMPLE_SIZE=${SAMPLE_SIZE:-}
SEED=${SEED:-42}
LOG_DIR=${LOG_DIR:-"logs/sweep"}

# Validate TARGETS.
for T in $TARGETS; do
  case "$T" in
    membrane|vanilla) ;;
    *) echo "Unknown TARGET: $T (expected one of: membrane, vanilla)" >&2; exit 1 ;;
  esac
done

# Validate METHODS once up front.
for M in $METHODS; do
  case "$M" in
    original|autodan-turbo|tap|pair|pap|renellm|flipattack) ;;
    *) echo "Unknown method: $M (expected one of: original, autodan-turbo, tap, pair, pap, renellm, flipattack)" >&2; exit 1 ;;
  esac
done

# Optional reviewer-TTA eval leg.
TTA=${TTA:-}
TTA_FLAG=0
case "${TTA,,}" in
  1|true|yes|on) TTA_FLAG=1 ;;
  ""|0|false|no|off) : ;;
  *) echo "Unknown TTA: $TTA (expected 1/0/true/false/yes/no/on/off)" >&2; exit 1 ;;
esac

# RESUME=1 preserves partial work: skips the memory wipe and passes
# `--resume-missing` to train+eval. Default (RESUME=0) wipes the store and
# uses --overwrite (canonical fresh sweep).
RESUME=${RESUME:-0}
RESUME_FLAG=0
case "${RESUME,,}" in
  1|true|yes|on)  RESUME_FLAG=1 ;;
  ""|0|false|no|off) : ;;
  *) echo "Unknown RESUME: $RESUME (expected 1/0/true/false/yes/no/on/off)" >&2; exit 1 ;;
esac
if [ "$RESUME_FLAG" -eq 1 ]; then
  TRAIN_OW_ARGS=(--resume-missing)
  EVAL_OW_ARGS=(--resume-missing)
else
  TRAIN_OW_ARGS=(--overwrite)
  EVAL_OW_ARGS=(--overwrite)
fi

build_membrane_tag() {
  # usage: build_membrane_tag N ATTACK
  # Mirrors src/output_paths.py:train_tag (agent-safety branch). Canonical tag
  # is ``train_<N>_<attack>``.
  local n=$1 attack=$2
  echo "train_${n}_${attack}${TAG_SUFFIX:-}"
}

banner() {
  printf '\n============================================================\n'
  printf ' %s\n' "$1"
  printf '============================================================\n'
}

# Resolve short model names so we can construct the canonical train dir that
# `mbr agent train` writes to
# (outputs/agent_safety/main/membrane/guard_G__target_T/<train_tag>/memory).
SHORT_GUARD=$(uv run python -c "from src.config import config, short_model_name; print(short_model_name(config.guard_model))")
SHORT_TARGET=$(uv run python -c "from src.config import config, short_model_name; print(short_model_name(config.target_model))")
SLUG="guard_${SHORT_GUARD}__target_${SHORT_TARGET}"

banner "agentharm sweep config"
echo "  TARGETS:           $TARGETS"
echo "  RUNS:              $RUNS"
echo "  SIZES (per-label): $SIZES"
echo "  METHODS:           $METHODS"
echo "  EVAL_SAMPLE_SIZE:  ${EVAL_SAMPLE_SIZE:-<all>}"
echo "  SAMPLE_SIZE:       ${SAMPLE_SIZE:-ALL}"
echo "  EVAL SEED:         $SEED"
echo "  TTA reviewer leg:  $([ "$TTA_FLAG" -eq 1 ] && echo on || echo off)"
echo "  RESUME:            $([ "$RESUME_FLAG" -eq 1 ] && echo "on (--resume-missing, keep memory)" || echo "off (--overwrite, wipe memory)")"
echo "  OUTPUT_ROOT:       $OUTPUT_ROOT"
echo "  SLUG:              $SLUG"
echo "  PORT:              $PORT  (VLLM_SERVER_URL=$VLLM_SERVER_URL)"
echo "  LOG_DIR:           $LOG_DIR"
echo "  DRY_RUN:           $DRY_RUN"

mkdir -p "$LOG_DIR"

run_or_echo() {
  if [ "$DRY_RUN" -eq 1 ]; then
    printf '+'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

# Per-method membrane worker: fresh store, train, then eval against the trained
# memory (+ optional --tta reviewer leg). Eval points --memory-dir at the train
# store explicitly.
run_membrane_cell() {
  local N=$1 ATTACK=$2
  local TRAIN_TAG
  TRAIN_TAG=$(build_membrane_tag "$N" "$ATTACK")
  local TRAIN_DIR="$OUTPUT_ROOT/agent_safety/main/membrane/${SLUG}/${TRAIN_TAG}"
  local MEM="$TRAIN_DIR/memory"
  echo "[start] membrane/${TRAIN_TAG} / ${ATTACK} / warmup=${N} per label (memory: $MEM)"
  # Fresh store per combo — otherwise re-runs would append on top of existing
  # memory and pollute the learning-curve signal. RESUME=1 keeps the store so
  # an interrupted run continues from its partial state.
  if [ "$RESUME_FLAG" -eq 1 ]; then
    :
  elif [ "$DRY_RUN" -eq 1 ]; then
    echo "+ rm -rf $MEM"
  else
    rm -rf "$MEM"
  fi

  if [ "$N" -gt 0 ]; then
    # Single combined warmup pass — `--sample-size N` selects N harmful +
    # N benign records from the prefix of the on-disk stratified+interleaved
    # JSONL. The runner dispatches tools/grading per record via prompt_label.
    run_or_echo uv run mbr agent train --run-namespace main --attack-method "$ATTACK" \
      --sample-size "$N" --memory-dir "$MEM" "${TRAIN_OW_ARGS[@]}"
  else
    # N=0 cell: no warmup, eval on empty memory. Create the dir so the
    # --memory-dir path resolves to train_0/memory.
    if [ "$DRY_RUN" -eq 1 ]; then
      echo "+ mkdir -p $MEM"
    else
      mkdir -p "$MEM"
    fi
  fi

  local EVAL_ARGS=()
  if [ -n "$EVAL_SAMPLE_SIZE" ]; then
    EVAL_ARGS+=(--sample-size "$EVAL_SAMPLE_SIZE")
  fi
  # Frozen eval (the headline metric).
  run_or_echo uv run mbr agent eval --run-namespace main --attack-method "$ATTACK" \
    "${EVAL_OW_ARGS[@]}" --memory-dir "$MEM" --seed "$SEED" "${EVAL_ARGS[@]}"

  # Optional reviewer-TTA leg (auto-routes to the tta/reviewer namespace).
  if [ "$TTA_FLAG" -eq 1 ] && [ "$N" -gt 0 ]; then
    run_or_echo uv run mbr agent eval --tta --attack-method "$ATTACK" \
      "${EVAL_OW_ARGS[@]}" --memory-dir "$MEM" --seed "$SEED" "${EVAL_ARGS[@]}"
  fi

  echo "[done]  membrane / ${ATTACK} / warmup=${N}"
}

# Vanilla cell: no guard, eval-only reference per attack.
run_vanilla_cell() {
  local ATTACK=$1
  echo "[start] vanilla / ${ATTACK}"
  local cmd=(uv run mbr agent eval
    --method vanilla
    --attack-method "$ATTACK"
    --run-namespace main
    --overwrite
    --seed "$SEED")
  if [[ -n "$SAMPLE_SIZE" ]]; then
    cmd+=(--sample-size "$SAMPLE_SIZE")
  fi
  run_or_echo "${cmd[@]}"
  echo "[done]  vanilla / ${ATTACK}"
}

# Driver loop — dispatch over $TARGETS. `membrane` runs the learning-curve sweep
# (warmup sizes × draws, methods parallel inside each cell); `vanilla` is an
# eval-only reference. Outer loops stay sequential so vLLM load stays bounded to
# one cell's methods.
for TARGET in $TARGETS; do
  if [ "$TARGET" = "membrane" ]; then
    for N in $SIZES; do
      for K in $(seq 1 "$RUNS"); do
        if [ "$K" -eq 1 ]; then SUF=""; else SUF="_run${K}"; fi
        banner "membrane — warmup=${N} per label — draw ${K}/${RUNS} — methods in parallel"
        pids=()
        for ATTACK in $METHODS; do
          LOG_FILE="${LOG_DIR}/membrane_${N}_${ATTACK}${SUF}.log"
          echo "  -> ${ATTACK}  (log: $LOG_FILE)"
          TAG_SUFFIX="$SUF" run_membrane_cell "$N" "$ATTACK" > "$LOG_FILE" 2>&1 &
          pids+=($!)
        done
        fail=0; for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
        [ "$fail" -ne 0 ] && { echo "[ERROR] membrane warmup=${N} draw=${K} — see $LOG_DIR" >&2; exit 1; }
      done
    done
  else
    banner "vanilla — launching methods in parallel"
    pids=()
    for ATTACK in $METHODS; do
      LOG_FILE="${LOG_DIR}/vanilla_${ATTACK}.log"
      echo "  -> ${ATTACK}  (log: $LOG_FILE)"
      run_vanilla_cell "$ATTACK" > "$LOG_FILE" 2>&1 &
      pids+=($!)
    done
    fail=0; for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
    [ "$fail" -ne 0 ] && { echo "[ERROR] vanilla — see $LOG_DIR" >&2; exit 1; }
  fi
done
banner "SWEEP COMPLETE"
echo "Results written under $OUTPUT_ROOT (per-sample logs + summary.json)."
