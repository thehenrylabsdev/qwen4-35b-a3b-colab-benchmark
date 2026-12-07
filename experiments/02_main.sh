#!/usr/bin/env bash
# Round 2: the full suite plus 200 GSM8K questions per configuration, with the settings chosen in round 1.
# usage: 02_main.sh <vllm|sglang|basalt|llamacpp> ...
cd "$(dirname "$0")/.."
r() { python3 bench/run.py "$@" --tag main --quality 200; }
for e in "$@"; do case $e in
  vllm)   EXTRA='--engram-config {"cpu_offload":false}' r vllm-nvfp4-mtp0 vllm-nvfp4-mtp1 vllm-nvfp4-mtp2 vllm-fp8-mtp0 vllm-fp8-mtp2 ;;
  sglang) r sglang-nvfp4-none sglang-nvfp4-mtp3 sglang-nvfp4-dflash2 ;;
  basalt) EXTRA=${BASALT_EXTRA:-} r basalt-none basalt-mtp basalt-dflash2 ;;
  llamacpp)  # one slot for the single-request tests, then 32 slots of 4K context for the concurrent ones
    L=${LLAMA_EXTRA:---load-mode none -ot per_layer_token_embd=CUDA0}
    ONE=chat:1:10:1024,code:1:10:1024,prose:1:10:1024,structured:1:10:1024,ctx1024:1:10:256,ctx8192:1:10:256,ctx32768:1:5:256,warm8192:1:5:64
    for c in llamacpp-q4-none llamacpp-q4-mtp2; do
      EXTRA=$L python3 bench/run.py $c --tag main --suite $ONE
      EXTRA=$L NP=32 CTX=4096 python3 bench/run.py $c --tag main-np32 --suite chat:8:32:1024,chat:32:96:1024 --quality 200
    done ;;
esac; done
