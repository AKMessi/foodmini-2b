# llama.cpp Runtime Contract

## Verified version and build

The exact verified llama.cpp commit is:

```text
272700b360944e40816a7ea13da8cd723119000a
```

The desktop CUDA reference build used:

```bash
git checkout 272700b360944e40816a7ea13da8cd723119000a
cmake -S . -B build-cuda -G Ninja \
  -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DLLAMA_CURL=OFF \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cuda --target llama-mtmd-cli llama-server llama-quantize -j
```

## Tested server command

Run from the release directory:

```bash
/path/to/llama-server \
  -m FoodMini-2B-Mobile-Q4_K_M.gguf \
  --mmproj FoodMini-2B-Mobile-mmproj-F16.gguf \
  --gpu-layers 99 --ctx-size 4096 --parallel 1 \
  --host 127.0.0.1 --port 8091 \
  --jinja --chat-template-kwargs '{"enable_thinking":false}' \
  --no-cache-prompt --no-webui
```

The F16 projector is mandatory. Do not force `--image-min-tokens` or `--image-max-tokens`; the
verified path uses the projector's dynamic preprocessing. Submit exactly one image per request.

## Request contract

POST to `/v1/chat/completions`. Put the image first in the sole user content list as an
`image_url`; a `data:image/jpeg;base64,...` URI was tested. Put the exact contents of
`foodmini_mobile_v1.prompt.txt` in the following text item. Use:

```json
{
  "temperature": 0,
  "top_k": 1,
  "seed": 42,
  "max_tokens": 128,
  "cache_prompt": false,
  "chat_template_kwargs": {"enable_thinking": false},
  "json_schema": "the parsed foodmini_mobile_v1.schema.json object"
}
```

The tested Python reference is `scripts/run_foodmini_llamacpp.py`. It parses and semantically
validates the constrained response, retries at most once on semantic failure, and returns a
structured failure instead of exposing malformed text.

For iOS and Android, use llama.cpp as the only runtime and reproduce the same template, projector,
dynamic image preprocessing, schema grammar, decoding, and retry rules through the platform's
llama.cpp binding. MLX is not used.

## Known limitations

The reference measurements are desktop CUDA measurements, not phone speed or memory claims.
Single-image mass estimation has substantial relative error for tiny components, outputs can omit
visible components, and names require downstream normalization. User correction is expected.
