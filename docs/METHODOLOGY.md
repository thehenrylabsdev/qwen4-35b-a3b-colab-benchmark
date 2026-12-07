# Methodology

## Question
On one Colab G4 runtime, which engine and settings give Qwen4-35B-A3B the lowest time to first token (TTFT)
and the highest tokens per second (TPS), without damaging the output?

## Metrics

| Name | Definition |
|---|---|
| TTFT | request sent → first chunk that carries generated text. Includes HTTP, tokenisation, queueing and prefill. Role-only chunks don't count. |
| Decode TPS | (completion tokens − 1) / (last text chunk − first text chunk), per request |
| Aggregate TPS | all completion tokens / wall time of the batch, including ramp-up and tail |

- **Tokens come from the server's `usage` field, never from counting chunks.** With speculative decoding one chunk carries
  several tokens, so chunk counting under-reports speed. `tests/test_client.py` checks this against a mock server.
- With speculative decoding the first chunk can also hold several tokens. Decode TPS then reads slightly high:
  at most 7 extra tokens in an answer of several hundred.
- The client runs on the same machine, so network latency is excluded.

## Workloads (`bench/workloads.py`)

| Name | What it tests |
|---|---|
| chat, code, prose, structured | Decode speed on different text. Drafts are easier to guess in code and JSON than in prose, so one number would mislead. |
| ctx1024, ctx8192, ctx32768 | Cold TTFT by prompt length |
| warm8192 | TTFT when the long prefix is already cached |
| chat at concurrency 8 and 32 | Throughput under load |

## Controls
- **No accidental cache hits.** Each prompt starts with a unique nonce. Warm-up uses a different seed from the timed requests.
- **Warm-up before every workload**, at the same concurrency, so kernel compilation isn't timed.
- **Thinking off**, so the text matches its workload. Greedy decoding unless a run says otherwise.
- **One server at a time**, stopped and restarted between configurations.
- **Pinned inputs**: engine commits and checkpoint revisions are in `engines/versions.env`; resolved packages are in `results/environment/`.
- **Quality check**: the first GSM8K test questions through the same server (`bench/quality.py`). It detects damage; it isn't a leaderboard score.

## Limits
- One rented VM, one GPU. Another G4 host may differ in CPU, power or temperature.
- The engines don't use identical weights. Each runs the checkpoint its developers recommend, so this compares
  complete serving setups, not only kernels.
- Output lengths differ between engines because the model decides when to stop.
- The synthetic long documents are random common words. They measure prefill, not comprehension.
