#!/usr/bin/env bash
# install.sh <base|vllm|sglang|basalt|llamacpp|weights-NAME>: one isolated environment per engine under $ROOT.
# Run `base` first; the other targets may then run in parallel. The machine is assumed to be disposable.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); source "$HERE/versions.env"
ROOT=${ROOT:-/content/q4}; mkdir -p "$ROOT"; cd "$ROOT"
export HF_HUB_DISABLE_TELEMETRY=1 UV_LINK_MODE=hardlink PATH="$HOME/.cargo/bin:$PATH"
FROZEN=$HERE/../results/environment; mkdir -p "$FROZEN"
dl() { client/bin/hf download "$@" >/dev/null; }
freeze() { uv pip freeze --python "$1/bin/python" > "$FROZEN/$1.freeze.txt"; }
case "$1" in
  base)
    command -v uv >/dev/null || pip install -q uv
    [ -d client ] || { uv venv -q client --python 3.12; uv pip install -q --python client/bin/python aiohttp huggingface_hub hf_xet; }
    freeze client ;;
  vllm)
    uv venv -q --clear vllm --python 3.12
    uv pip install -q --python vllm/bin/python "vllm==$VLLM_VERSION" --prerelease=allow \
      --extra-index-url "https://wheels.vllm.ai/$VLLM_COMMIT" \
      --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match  # torchaudio 2.11.1 is only on PyPI
    freeze vllm ;;
  sglang)  # follows docker/Dockerfile at the pinned commit; setup builds Rust extensions
    command -v protoc >/dev/null || { apt-get update -qq; apt-get install -y -qq protobuf-compiler libnuma-dev >/dev/null; }
    command -v cargo >/dev/null || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y -q --no-modify-path --profile minimal
    uv venv -q --clear sglang --python 3.12
    [ -d sglang-src ] || git clone -q --filter=blob:none --no-checkout https://github.com/sgl-project/sglang.git sglang-src
    git -C sglang-src fetch -q origin "$SGLANG_COMMIT"; git -C sglang-src checkout -q --detach "$SGLANG_COMMIT"
    uv pip install -q --python sglang/bin/python -e sglang-src/python --prerelease=allow \
      --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
    uv pip install -q --python sglang/bin/python ninja  # SGLang compiles kernels at first start
    uv pip install -q --python sglang/bin/python --no-deps "flashinfer-jit-cache==$SGLANG_FLASHINFER" --index-url https://flashinfer.ai/whl/cu130
    freeze sglang ;;
  basalt)  # third-party engine, built from tagged source; its launcher looks for .venv in the source tree
    [ -d basalt-src ] || git clone -q --depth 1 -b "$BASALT_TAG" https://github.com/jesdga95/basalt basalt-src
    uv venv -q --clear basalt-src/.venv --python 3.12
    uv pip install -q --python basalt-src/.venv/bin/python -r basalt-src/requirements.txt
    cmake -S basalt-src -B basalt-src/build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp
    cmake --build basalt-src/build -j"$(nproc)" ;;
  llamacpp)
    [ -d llama-src ] || git clone -q --depth 1 -b "$LLAMACPP_TAG" https://github.com/ggml-org/llama.cpp llama-src
    cmake -S llama-src -B llama-src/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=OFF
    cmake --build llama-src/build -j"$(nproc)" --target llama-server ;;
  weights-nvfp4)   dl RadixArk/Qwen4-35B-A3B-NVFP4 --revision "$REV_NVFP4" --local-dir models/nvfp4 ;;
  weights-fp8)     dl Qwen/Qwen4-35B-A3B-FP8 --revision "$REV_FP8" --local-dir models/fp8 ;;
  weights-dflash2) dl RadixArk/Qwen4-35B-A3B-Dflash2 --revision "$REV_DFLASH2" --local-dir models/dflash2 ;;
  weights-basalt)  dl jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models/basalt
                   echo "$SHA_BASALT_PACK  models/basalt/Qwen4-35B-A3B-NVFP4.basalt" | sha256sum -c ;;
  weights-gguf)    dl unsloth/Qwen4-35B-A3B-GGUF --revision "$REV_GGUF" --include 'UD-Q4_K_XL/*' --local-dir models/gguf ;;
  *) echo "unknown target $1" >&2; exit 2 ;;
esac
echo "INSTALLED $1 in ${SECONDS}s"
