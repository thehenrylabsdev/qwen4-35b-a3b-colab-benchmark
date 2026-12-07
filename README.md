# Qwen4-35B-A3B on one Colab GPU: which server is fastest?

**Status: benchmarks in progress. No results yet.**

A reproducible comparison of vLLM, SGLang, Basalt and llama.cpp serving
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on the Colab G4 runtime
(NVIDIA RTX PRO 6000 Blackwell, 96 GB), measuring time to first token and tokens per second.

- `engines/versions.env`: every engine commit and checkpoint revision, pinned
- `engines/install.sh`, `engines/serve.sh`: install an engine, start one configuration
- `bench/run.py`, `bench/client.py`: run the configurations, measure them
- `tests/`: checks the load generator against a mock server with known timing

Code: Apache-2.0. Engines and model weights keep their own licences.
