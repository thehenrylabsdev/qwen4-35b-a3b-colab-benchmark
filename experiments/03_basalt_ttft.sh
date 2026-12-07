#!/usr/bin/env bash
# Round 3: where does Basalt's fixed cost of about 45 ms per prompt come from? One change at a time from `--short-read 16`.
cd "$(dirname "$0")/.."; S=chat:1:20:256,ctx1024:1:20:64,ctx8192:1:10:64
r() { EXTRA="$2" python3 bench/run.py basalt-dflash2 --tag "$1" --suite "$S"; }
r ttft-default ''
r ttft-short16 '--short-read 16'
r ttft-nocheckpoint '--short-read 16 --prompt-cache 0'
SEQS=1 r ttft-oneslot '--short-read 16'
KV=fp16 r ttft-kvfp16 '--short-read 16 --kv fp16'
r ttft-default-again ''   # drift check
