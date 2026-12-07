#!/usr/bin/env bash
# serve.sh <config>: run one server in the foreground on 127.0.0.1:8000.
# Flags follow the vendors' recipes (docs/RESEARCH.md); each config changes one thing from its neighbour.
set -euo pipefail
ROOT=${ROOT:-/content/q4}; cd "$ROOT"; M=$ROOT/models; CTX=${CTX:-40960}; SEQS=${SEQS:-32}
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1 PATH="$HOME/.cargo/bin:$PATH"
cfg=$1
vllm_() { # weights kv draft_tokens
  local spec=(); [ "$3" -gt 0 ] && spec=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$3,\"index_share_for_mtp_iteration\":true}")
  exec vllm/bin/vllm serve "$M/$1" --served-model-name qwen4 --host 127.0.0.1 --port 8000 --trust-remote-code \
    --max-model-len "$CTX" --max-num-seqs "$SEQS" --gpu-memory-utilization "${GMU:-0.90}" --enable-prefix-caching \
    --language-model-only --kv-cache-dtype "$2" --attention-config.indexer_kv_dtype "${IDX:-fp8}" \
    --reasoning-parser qwen4 "${spec[@]}" ${EXTRA:-}; }
sgl_() { # extra args
  export PATH="$ROOT/sglang/bin:$PATH"  # ninja
  exec sglang/bin/python -m sglang.launch_server --model-path "$M/nvfp4" --served-model-name qwen4 --host 127.0.0.1 --port 8000 \
    --trust-remote-code --context-length "$CTX" --max-running-requests "$SEQS" --mem-fraction-static 0.85 --chunked-prefill-size 8192 \
    --no-ple-offload-embedding --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer \
    --linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16 --reasoning-parser qwen4 "$@" ${EXTRA:-}; }
bas_() { exec basalt-src/bin/basalt serve "$M/basalt/Qwen4-35B-A3B-NVFP4.basalt" --port 8000 --kv "${KV:-int8}" --ple-io ram \
    --max-context "$CTX" --max-running "$SEQS" "$@" ${EXTRA:-}; }
gguf_() { exec llama-src/build/bin/llama-server -m "$(ls "$M"/gguf/UD-Q4_K_XL/*00001-of*.gguf)" --host 127.0.0.1 --port 8000 -ngl 999 \
    -c "$((CTX * ${NP:-1}))" -np "${NP:-1}" --jinja "$@" ${EXTRA:-}; }
case "$cfg" in
  vllm-fp8-mtp[0-5])   vllm_ fp8   "${KV:-fp8}" "${cfg: -1}" ;;
  vllm-nvfp4-mtp[0-5]) vllm_ nvfp4 "${KV:-fp8}" "${cfg: -1}" ;;
  sglang-nvfp4-none)    sgl_ ;;
  sglang-nvfp4-mtp3)    sgl_ --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 ;;
  sglang-nvfp4-dflash2) sgl_ --speculative-algorithm DFLASH --speculative-draft-model-path "$M/dflash2" --speculative-dflash-block-size 8 \
                          --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification ;;
  basalt-none)    bas_ --spec 0 ;;
  basalt-mtp)     bas_ --drafter mtp ;;
  basalt-dflash2) bas_ --drafter dflash2 ;;
  llamacpp-q4-none) gguf_ ;;
  llamacpp-q4-mtp2) gguf_ --spec-type draft-mtp --spec-draft-n-max 2 ;;
  *) echo "unknown config $cfg" >&2; exit 2 ;;
esac
