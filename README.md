# astra-glimmer

A single-GPU text inference server for [Muse Glimmer 1.5 30B NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4). It serves one request at a time and reuses the previous request's matching KV prefix.

## Build and run

Use Linux x86-64, uv, a C++ compiler and an NVIDIA GPU with SM 120a support. The development setup used an RTX PRO 5000 72 GB and CUDA Toolkit 13.5. Put `nvcc` on PATH. The build installs Python 3.12 and pinned dependencies in `.venv`, then compiles `kernels.so`.

Set the paths to local checkpoint directories. The optional [DFlash-2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) enables tree speculation. Unset `DRAFT_MODEL_DIR` to use history matching instead.

```sh
export MODEL_DIR="$PWD/weights/Muse-Glimmer-1.5-30B-NVFP4"
export DRAFT_MODEL_DIR="$MODEL_DIR-assistant"
./build
./serve --model "$MODEL_DIR" --port 8000
```

The server binds to loopback. Use the model directory's basename as the API model ID. In a second terminal with the same environment, run

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsSN http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Muse-Glimmer-1.5-30B-NVFP4","messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

## Checks and replay

Run from the repository root. The HTTP smoke test uses a running server. Set `PORT` if it listens on a different port.

```sh
uv run python -m checks.smoke
```

The optional Kaze submodule supplies the replay client and public session data. The prompt check compares incremental tokenization with rendering the entire conversation.

```sh
git submodule update --init kaze
uv run python -m checks.test_chat
uv run python -m checks.test_prompt
uv run kaze/bench/bench.py http://127.0.0.1:8000 \
  --model "$(basename "$MODEL_DIR")" --clients 1 --sessions 1 --no-delay
```

Stop the server before running standalone GPU checks to avoid competing for memory. The paired check compares single-token and speculative generation with the same random seed.

```sh
export TRITON_DEFAULT_FP_FUSION=1
uv run python -m checks.test_tree
uv run python -m checks.paired
```

## Code

- `server.py`, `chat.py` and `tool_calls.py` handle HTTP, prompt rendering and streaming.
- `engine.py`, `attention.py`, `fused.py`, `linear.py` and `kernels.cu` implement the model, KV cache and GPU kernels.
- `draft.py`, `tree.py` and `sampling.py` build and verify candidate trees with position-indexed sampling.
- `checks/` contains standalone validation and profiling scripts.
