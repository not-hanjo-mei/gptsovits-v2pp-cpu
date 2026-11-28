# v2pp

User-facing command line tool for the gptsovits-v2pp-cpu engine.
It wraps `tts_host` (the engine's stdin/stdout JSON-lines host
process) so a single voice synthesis is one command, and adds an
OpenAI-compatible speech API server. Go, standard library only.

Build the engine host first, then the tool:

```sh
cmake -S engine -B build -DPOTATO_FREE_ONLY=ON
cmake --build build -j4 --target tts_host

cd cli && go build -o v2pp .
```

`v2pp` finds `tts_host` via `--host`, the `V2PP_TTS_HOST`
environment variable, `PATH`, or the `build/` directory next to
the repository root.

## say: one-shot synthesis

```sh
v2pp say --root /path/to/root --out out.wav --voice neutral1 --seed 42 \
  "This is a test of the runtime reference path."
```

Prints one summary line (output path, duration, tag used,
elapsed time) and writes the wav to `--out`. `--voice` is a
reference pack tag from the root's `host/refpacks/index.json`
(default `neutral1`); `--greedy` switches sampling to greedy.

To speak with a reference clip that has no pack yet, extract it
at runtime instead:

```sh
v2pp say --root /path/to/root --out out.wav \
  --ref-wav ref.wav --ref-text "欢迎来到梦神之城，我是这边的引路人，小樱。" \
  "今天天气很好，我们一起去公园散步吧。"
```

`--ref-lang` is `zh` by default; pass `--ref-lang en` for an
English reference transcript.

## serve: OpenAI-compatible speech API

```sh
v2pp serve --root /path/to/root --addr :8080
```

Endpoints:

- `POST /v1/audio/speech` with the OpenAI request shape. `input`
  is the text, `voice` is a reference pack tag (default
  `neutral1`), `model` is accepted and ignored, `speed` is
  accepted and ignored (the engine has no speed input).
  `response_format` supports `wav` (returns `audio/wav`) and
  `pcm` (raw s16le samples, `audio/L16`); anything else gets a
  400. Requests are serialized through the one resident host
  process.
- `GET /v1/models` returns one model, `gpt-sovits-v2pp`.
- `GET /healthz` returns `ok`.

```sh
curl -X POST http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"tts-1","input":"Hello world.","voice":"neutral1","response_format":"wav"}' \
  --output hello.wav
```

## root: assemble an engine root

```sh
v2pp root --from /path/to/converted-assets --out /path/to/root
```

Copies the converted assets into the layout the host reads:
`wo-packs/`, `host/packed_graphs/`, `host/data/`,
`host/refpacks/`, `host/refextract/` when present, and the one
graph template the default path reads from `work/`,
`work/wo_graphs/w4/t2s_encoder_fp32.onnx` (symlinks are
dereferenced, so the root is self-contained). The source may
use that same layout or a flat one with the pieces side by side.

With a reference clip, it also registers a voice: the host
extracts and saves the reference pack once, and the name is
added to `host/refpacks/index.json`, after which
`say --voice myvoice` and the API's `voice` field can use it.

```sh
v2pp root --from /path/to/converted-assets --out /path/to/root \
  --voice-name myvoice \
  --ref-wav ref.wav --ref-text "欢迎来到梦神之城，我是这边的引路人，小樱。"
```

## Scope

Converting a GPT-SoVITS `.ckpt`/`.pth` pair into the ONNX
graphs and packs this engine runs is **not** done here; use
[Genie-TTS](https://github.com/High-Logic/Genie-TTS)'s converter
for that step. This tool starts from the converted assets.
