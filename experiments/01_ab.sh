#!/usr/bin/env bash
# Round 1: short A/B runs. One setting changes at a time; each tag is compared with `ab-base`.
cd "$(dirname "$0")/.."; S=chat:1:10:512,structured:1:5:512,ctx1024:1:5:64,ctx8192:1:5:64
r() { python3 bench/run.py "${@:2}" --tag "$1" --suite "$S"; }
r ab-base vllm-nvfp4-mtp3 basalt-dflash2 sglang-nvfp4-dflash2
# vLLM: n-gram table on the GPU instead of host RAM; then more or fewer drafts
export EXTRA='--engram-config {"cpu_offload":false}'
r ab-gputable vllm-nvfp4-mtp3 vllm-nvfp4-mtp2 vllm-nvfp4-mtp5 vllm-fp8-mtp3
# Basalt: read short prompts as a batch instead of through the decode windows
EXTRA='--short-read 0' r ab-shortread0 basalt-dflash2
EXTRA='--short-read 16' r ab-shortread16 basalt-dflash2
# SGLang: FP4 activations for the experts (cookbook: faster long-prompt TTFT)
EXTRA='--moe-runner-backend flashinfer_cutlass' r ab-cutlass sglang-nvfp4-dflash2
# llama.cpp: the default memory-maps the n-gram table, so its rows page in from disk and the first prompts are very slow
EXTRA='--load-mode none' r ab-ram llamacpp-q4-mtp2
EXTRA='--load-mode none -ot per_layer_token_embd=CUDA0' r ab-gputable llamacpp-q4-mtp2
EXTRA='--load-mode none -ot per_layer_token_embd=CUDA0 -b 4096 -ub 4096' r ab-gputable-ub4096 llamacpp-q4-mtp2
