#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_DIR:?Set MODEL_DIR to the downloaded pinned checkpoint directory}"
MODEL_DIR="$(cd "$MODEL_DIR" && pwd)"
IMAGE="lmsysorg/sglang@sha256:1a2931d9cb1e2815cc08b05b9c92a83a0e319ccf9519514dc31ccb2affc8165f"
GPU_PAIR="${GPU_PAIR:-0,1}"
PORT="${PORT:-8010}"
base_args=(--context-length 262144)
slots=4
case "${PROFILE:-256k}" in
    256k) ;;
    1m) base_args=(--context-length 1048576 --max-total-tokens 2293760) ;;
    decode16) base_args=(--context-length 262144 --max-total-tokens 1048576); slots=16 ;;
    decode48) base_args=(--context-length 262144 --max-total-tokens 1048576 --max-mamba-cache-size 256); slots=48 ;;
    *) printf '%s\n' 'PROFILE must be 256k, 1m, decode16 or decode48' >&2; exit 2 ;;
esac
args=()
case "${MTP:-on}" in
    on) args+=(--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4) ;;
    off) ;;
    *) printf '%s\n' 'MTP must be on or off' >&2; exit 2 ;;
esac
docker run --rm --platform linux/amd64 --gpus "\"device=$GPU_PAIR\"" --ipc=host \
    -e NCCL_P2P_DISABLE=1 -p "127.0.0.1:$PORT:30000" -v "$MODEL_DIR:/model:ro" \
    --entrypoint python3 "$IMAGE" -m sglang.launch_server \
    --model-path /model --served-model-name Qwen4-35B --host 0.0.0.0 --port 30000 \
    --trust-remote-code --tp 2 "${base_args[@]}" --ple-offload-embedding \
    --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer \
    --linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16 \
    --reasoning-parser qwen4 --tool-call-parser qwen4 \
    --mem-fraction-static 0.88 --chunked-prefill-size 2048 --max-running-requests "$slots" \
    --disable-custom-all-reduce --disable-flashinfer-autotune --cuda-graph-max-bs-decode "$slots" \
    "${args[@]}"
