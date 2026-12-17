#!/usr/bin/env bash
# Qwen3.8 Flash Next PTPC FP8: SGLang scheduler + ATOM model backend on MI308X.
# Pure TP2 (EP1); MTP=1 adds BF16 EAGLE MTP (3 steps, 4 draft tokens).
# GPUs come from HIP_VISIBLE_DEVICES (set by qwen4_ci.py); extra args are appended.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/models/Qwen3.8-Flash-Next-PTPC-FP8-PLE-BF16}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-${MODEL_PATH}}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-7080}"
TP_SIZE="${TP_SIZE:-2}"
MTP="${MTP:-1}"
[[ "$MTP" == 0 || "$MTP" == 1 ]] || { echo "MTP must be 0 or 1" >&2; exit 2; }
[[ -f "${MODEL_PATH}/config.json" ]] || { echo "Model config not found: ${MODEL_PATH}/config.json" >&2; exit 1; }

# HIP_VISIBLE_DEVICES selects the GPUs; a stale CUDA_VISIBLE_DEVICES would re-index them.
unset CUDA_VISIBLE_DEVICES
export GPU_ARCHS=gfx942
export SGLANG_PLUGINS=atom_sglang
export SGLANG_EXTERNAL_MODEL_PACKAGE=atom.plugin.sglang.models
export SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE=atom.plugin.sglang.models
export SGLANG_USE_AITER=1
export AITER_BYPASS_TUNE_CONFIG=0
export AITER_ONLINE_TUNE=0
export ATOM_QSA_FLYDSL_ATTN=1
export ATOM_SGLANG_DISABLE_REJECTION_SAMPLING=1
export ATOM_QWEN4_EXP_SP_SDMA="${ATOM_QWEN4_EXP_SP_SDMA:-1}"
export ATOM_GDN_PREFILL_BACKEND=flydsl
export ATOM_GDN_DECODE_BACKEND=flydsl
# AITER gfx942 GDN kernels for Qwen3.8 (ROCm/aiter #8804, #8791, #8792): prefill
# front (conv + split + q/k L2 norm), AITER chunk_o with its 80-CU tile, and the
# fused decode / MTP verify. Set 0 (or ATOM_GDN_CHUNK_O=atom) to turn one off.
export ATOM_GDN_PREFILL_FRONT="${ATOM_GDN_PREFILL_FRONT:-1}"
export ATOM_GDN_CHUNK_O="${ATOM_GDN_CHUNK_O:-aiter}"
export ATOM_GDN_FUSED_DECODE="${ATOM_GDN_FUSED_DECODE:-1}"
# The fused MTP verify serves the batched verify path, not the ReplaySSM ring;
# it measured faster than ReplaySSM on this workload (see the PR), so MTP runs
# with ReplaySSM off while the fused kernels are on.
if [[ "$MTP" == 1 && "$ATOM_GDN_FUSED_DECODE" == 1 ]]; then
  export ATOM_ENABLE_REPLAYSSM="${ATOM_ENABLE_REPLAYSSM:-0}"
fi
# mori must use the same libdrm copy as the HIP runtime: preload ROCm's private
# rocm_sysdeps copy when the image ships one (ATOM disables SDMA otherwise).
ROCM_SYSDEPS_LIB="${ROCM_PATH:-/opt/rocm}/lib/rocm_sysdeps/lib"
if [[ -f "${ROCM_SYSDEPS_LIB}/librocm_sysdeps_drm_amdgpu.so.1" && "${LD_PRELOAD:-}" != *rocm_sysdeps_drm_amdgpu* ]]; then
  export LD_PRELOAD="${ROCM_SYSDEPS_LIB}/librocm_sysdeps_drm.so.2:${ROCM_SYSDEPS_LIB}/librocm_sysdeps_drm_amdgpu.so.1${LD_PRELOAD:+:${LD_PRELOAD}}"
fi

command=(
  "${SERVER_PYTHON:-python}" -m sglang.launch_server
  --model-path "${MODEL_PATH}" --trust-remote-code
  --served-model-name "${SERVED_MODEL_NAME}"
  --host "${HOST}" --port "${PORT}" --tp-size "${TP_SIZE}" --ep-size 1
  --attention-backend aiter --kv-cache-dtype bf16 --page-size 64
  --context-length 32768 --max-running-requests 32
  --mem-fraction-static 1.0
  --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 32
  --mamba-radix-cache-strategy extra_buffer --max-mamba-cache-size 80
  --mamba-ssm-dtype float32
  --max-total-tokens 2097152
)
if [[ "$MTP" == 1 ]]; then
  command+=(--speculative-algorithm EAGLE --speculative-num-steps 3
            --speculative-num-draft-tokens 4 --speculative-eagle-topk 1)
fi
command+=("$@")

printf 'Launching: '
printf '%q ' "${command[@]}"
printf '\n'
exec "${command[@]}"
