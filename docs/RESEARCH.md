# Research log

Read between the model's release and 2026-12-07. Labels: **[V]** checked in a primary source (model card, config, source code, or our own
measurement) · **[S]** published by a vendor or third party, not reproduced here · **[U]** unverified.

## The model
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), Apache-2.0, commit `849378c8`.

- **[V]** 35B parameters with 3B active, plus a 20B n-gram embedding table and a 2B MTP drafter. The BF16 checkpoint is 113.7 GB.
- **[V]** 40 layers: 30 Gated DeltaNet (a fixed-size recurrent state) and 10 sparse attention. 256 experts, 8 routed plus 1 shared.
- **[V]** Context of 1,048,576 tokens. Thinking is on by default.

What that means for serving:
- BF16 doesn't fit in 96 GB, so the candidates are FP8 and 4-bit.
- With only 3B active parameters, per-step overhead matters as much as arithmetic. That makes speculative decoding worth testing.
- The n-gram table is large but only a few rows are read per token. Where it lives is a setting worth testing.

## Hardware choice
Colab offered G4, A100, L4 and T4 on this plan; H100 was greyed out **[V]**. G4 was chosen:
- NVFP4 arithmetic and SGLang's FP8 indexer need newer GPU generations than the A100 **[V, source]**.
- Basalt supports only Blackwell (sm_120) **[V, source]**.
- 96 GB holds the 4-bit model, its table and the KV cache at once **[V, measured]**.

Getting one took several attempts. Colab returned `AssignFailure [4]`, as
[others reported](https://github.com/googlecolab/colabtools/issues/6379) **[S]**; a capacity shortage is the likely cause **[U]**.

## Engines

| Engine | Version tested | Why this version |
|---|---|---|
| [vLLM](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) | nightly `15fc3d2d` | Qwen4 support (#71659) merged after release 0.34.0 **[V]** |
| [SGLang](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B) | [PR #55182](https://github.com/sgl-project/sglang/pull/55182) at `1aa4540d` | The PR was still open **[V]** |
| [Basalt](https://github.com/jesdga95/basalt) | v0.7.1 | Its changelog reports faster Qwen4 decoding than 0.7.0 **[V]** |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | b13042 | Contains Qwen4 support (#33626) **[V]** |

Not tested: [NInfer](https://github.com/Neroued/ninfer), which targets the RTX 5090, and TokenSpeed.

## Checkpoints

| Checkpoint | Size | Used by |
|---|---|---|
| [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 46.9 GB | vLLM, SGLang |
| [Qwen FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | 60.2 GB | vLLM |
| [RadixArk DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | 0.8 GB | SGLang (Basalt's pack includes its own copy). No licence is stated in its metadata **[V]**: check before commercial use. |
| [Basalt pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) | 34.4 GB | Basalt |
| [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) UD-Q4_K_XL | about 36.2 GB | llama.cpp |

## Published speeds, for comparison
None of these use our prompts or settings, so they are a plausibility check and not a target.

| Source | Setup | Result |
|---|---|---|
| SGLang cookbook **[S]** | RTX PRO 6000, NVFP4 + DFlash2, ShareGPT, T=0.6 | 320 tok/s at c=1, 1,168 at c=8, 1,757 at c=32 |
| SGLang cookbook **[S]** | RTX PRO 6000, NVFP4 + MTP, 8K in / 1K out | 401 tok/s median decode, 2.1 s TTFT |
| Basalt docs **[S]** | RTX 5090 at 400 W, DFlash2 | 445 tok/s conversation, 1,080 structured, 369 prose |
| [Hugging Face blog](https://huggingface.co/blog/qwen4) **[S]** | H200, BF16 | vLLM about 330 tok/s, SGLang about 260 tok/s |
