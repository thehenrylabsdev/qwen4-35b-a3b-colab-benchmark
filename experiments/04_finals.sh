#!/usr/bin/env bash
# Round 4: finalists. Three restarts with new prompts, in a different order each time, then realistic request settings.
cd "$(dirname "$0")/.."
B='--short-read 16'; V='--engram-config {"cpu_offload":false}'
S=chat:1:10:1024,code:1:10:1024,prose:1:10:1024,structured:1:10:1024,ctx1024:1:10:256,ctx8192:1:10:256,ctx32768:1:5:256,chat:8:32:1024,chat:32:96:1024
one() { case $1 in basalt*) EXTRA=$B python3 bench/run.py "$@";; vllm*) EXTRA=$V python3 bench/run.py "$@";; *) python3 bench/run.py "$@";; esac; }
F=(basalt-dflash2 sglang-nvfp4-dflash2 vllm-nvfp4-mtp2)
for k in 1 2 3; do
  for j in 0 1 2; do one "${F[(j + k) % 3]}" --tag "rep$k" --seed "$k" --suite "$S"; done
done
T=chat:1:10:1024,code:1:10:1024,prose:1:10:1024,structured:1:10:1024,chat:8:32:1024
for c in "${F[@]}"; do
  # model card: non-thinking T=0.7, top_p 0.8, top_k 20, presence 1.5; thinking T=1.0, top_p 0.95, top_k 20
  one "$c" --tag sampled --suite "$T" --temperature 0.7 --request '{"top_p":0.8,"top_k":20,"presence_penalty":1.5}'
  one "$c" --tag thinking --suite "$T" --temperature 1.0 --request '{"top_p":0.95,"top_k":20,"chat_template_kwargs":{"enable_thinking":true}}'
done
