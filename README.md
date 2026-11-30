# gptsovits-v2pp-cpu

CPU-only inference engine for [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS)
**v2ProPlus**, written in native C++ for x86-64. No Python in the hot
path, no ONNX Runtime, no GPU: the engine plans and runs the converted
graphs itself.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Release](https://img.shields.io/badge/release-v0.0.0-blue)](https://github.com/not-hanjo-mei/gptsovits-v2pp-cpu/releases)

## Highlights

- **AVX/AVX2 is the product baseline.** An AVX-512 tier exists as a
  runtime-dispatched bonus on CPUs that have it. Detection probes
  the instructions themselves ([ruapu](https://github.com/nihui/ruapu)):
  a tier only engages when a probe instruction actually executes,
  which covers OS register-state support and hypervisor CPUID
  masking alike.
- **Two precision tiers.** Standard fp32 graphs (optional fp16 weight
  storage), and a weight-only 4-bit (W4) tier: ~91 MB of weights,
  ~256 MB resident.
- **Small and fast.** On a shared 4-vCPU AMD EPYC box the W4 tier
  runs at RTF 0.56 with 256 MB RSS, against 0.49 at 5,395 MB for
  [Genie-TTS](https://github.com/High-Logic/Genie-TTS) and 0.97–0.99
  at 5,056 MB for upstream PyTorch (details below).
- **References two ways.** Precomputed reference packs, or runtime
  extraction from a wav file plus its transcript in the same request.
- **Streaming output** in chunks of decoded audio, bit-exact against
  one-shot synthesis at the default chunk context.

## Languages

**Chinese and English**, for both the target text and the reference
transcript. Both frontends are full ports of the upstream chains:
Chinese text normalization, segmentation, polyphone handling and
RoBERTa phone features; English normalization, POS tagging, the CMU
and name dictionaries, word segmentation for out-of-dictionary words
and a GRU fallback predictor. Text containing Chinese characters is
routed through the Chinese frontend as a whole. Other languages are
not supported; their characters are dropped.

## Performance

One English sentence producing ~3.2 s of audio, seed 42, 4 threads,
shared 4-vCPU AMD EPYC (run-to-run swing ±10–20%). RTF is wall time
divided by audio duration; lower is better.

| Configuration | RTF | Peak RSS |
| --- | ---: | ---: |
| Genie-TTS (ONNX Runtime, fp16) | 0.49 | 5,395 MB |
| This engine, W4, all dispatch tiers | 0.56 | 256 MB |
| This engine, W4, AVX2 only | 0.63 | 256 MB |
| This engine, fp32 | 0.84 | 2,621 MB |
| Upstream GPT-SoVITS (PyTorch 2.7 CPU) | 0.97–0.99 | 5,056 MB |

### Pack variants

The W4 packs come in two quantizations, and the conversion chain
can also promote tensors to W8. Measured on the same box in one
time window, blocks interleaved so load drift lands on all three:
`serve`, 4 threads, de-esser on, median of 6 rounds per cell, two
English sentences. Absolute RTF moves with the shared box's load;
the ratios are the comparable part.

| Packs | GPT tf | VITS corr | Wall (canon / Peter) | RTF (canon / Peter) | Serve peak RSS |
| --- | ---: | ---: | --- | --- | ---: |
| RTN W4 | 299/361 | 0.959881 | 2.38 s / 2.71 s | 1.07 / 0.92 | 531 MB |
| GPTQ W4 (shipped) | 320/361 | 0.963919 | 2.76 s / 3.13 s | 1.15 / 1.22 | 582 MB |
| W8-promoted | 352/361 | 0.968016 | 4.56 s / 5.01 s | 1.78 / 1.72 | 634 MB |

Per-step cost is identical across the three (same format, same
kernels; verified on fixed teacher-forced steps). The differences
come from the lengths each pack generates under sampling and, for
W8, from wider weight traffic: the GPTQ W4 packs run about 1.6×
faster than the W8 packs at a small quality cost.

Correctness is gated against the reference implementations: GPT
teacher-forced token agreement is 361/361 at fp32 and 320/361 on
the shipped W4 tier; VITS waveform correlation against the fp32
reference is 1.000000 (fp32) and 0.963919 (W4). The Chinese and English G2P
ports match their upstream oracles exactly on their test corpora
(98/98 and 36/36 texts, every stage). Design notes are in
[DESIGN.md](DESIGN.md).

## Quick start

Build:

```sh
cmake -S engine -B build
cmake --build build -j 4        # produces build/v2pp
```

`v2pp` is one binary with three subcommands: `say` (one-shot
synthesis), `serve` (an OpenAI-compatible speech API) and `root`
(assemble a runtime root, optionally registering a voice). All
three need a **root directory** holding the converted model
assets: the graph packs under `wo-packs/` and `host/packed_graphs/`,
frontend data under `host/data/`, reference packs under
`host/refpacks/`, and — only for runtime extraction — the assets
under `host/refextract/` (how to build those is in
[tools/REFEXTRACT_ASSETS.md](tools/REFEXTRACT_ASSETS.md)). No model
weights are distributed with this repository. To use your own
v2ProPlus `.ckpt`/`.pth` pair, first export it to ONNX graphs with
the [Genie-TTS](https://github.com/High-Logic/Genie-TTS) converter;
the script chain in [`tools/`](tools/) then turns the fp32 graphs
into the runtime layout above, including the W4 packs — see
[tools/CONVERT.md](tools/CONVERT.md).

```sh
# one-shot synthesis (a pack tag, or a runtime-extracted reference)
build/v2pp say --root /path/to/root --out out.wav "This is a test."
build/v2pp say --root /path/to/root --out out.wav --ref-wav ref.wav --ref-text "参考文本。" "要合成的文本。"

# OpenAI-compatible API: POST /v1/audio/speech, GET /v1/models, GET /healthz
build/v2pp serve --root /path/to/root --addr :8080

# assemble a root from converted assets; --voice-name also extracts
# the reference in-process and registers it under that name
build/v2pp root --from /path/to/assets --out /path/to/root
build/v2pp root --from /path/to/assets --out /path/to/root --voice-name myvoice --ref-wav ref.wav --ref-text "参考文本。"
```

## Synthesis controls

The `say` flags (the API takes the same controls in its request
body where OpenAI's shape has them):

| Flag | Default | Meaning |
| --- | --- | --- |
| `--voice` | (required) | Reference pack to speak with |
| `--seed` | 42 | Sampling seed |
| `--top-k` / `--top-p` / `--temperature` | 20 / 0.9 / 0.85 | Sampling controls |
| `--greedy` | off | Greedy decoding instead of sampling |
| `--stream` | off | Stream decoder chunks to `<out>.pcm` as they land |
| `--chunk-tokens` | 25 | Tokens per streaming chunk (with `--stream`) |
| `--chunk-ctx` | 8 | Context tokens on each side of a streaming chunk (with `--stream`) |
| `--ref-wav` + `--ref-text` | — | Extract the reference at runtime instead of using `--voice` |
| `--ref-lang` | `zh` | Prompt language for runtime extraction (`zh` or `en`) |
| `--ref-save` | off | Also save a runtime-extracted reference as a reusable pack |
| `--no-deess` / `--no-softclip` | — | Bypass the output-stage de-esser / soft clip |

Runtime-extracted references are cached by content hash. With
`--ref-save`, the pack lands in `host/refpacks/` and later runs
can use it as `--voice rt:<hash>`.

The output stage is a split-band de-esser (halved strength: slope
1.0, cap 5 dB) plus an air shelf and a soft clip. It can be bypassed
per request with `--no-deess`.

## License

[MIT](LICENSE). Model weights are not covered: none are distributed
here, and any weights you bring keep their own terms.
