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
  ~536 MB resident.
- **Small and fast.** On a shared 4-vCPU AMD EPYC box the W4 tier
  runs at RTF 0.74 (mean) with 536 MB RSS, against 0.62 at
  5,432 MB for [Genie-TTS](https://github.com/High-Logic/Genie-TTS)
  and 1.43 at 5,033 MB for upstream PyTorch (details below).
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

All rows measured on the same box in one time window, blocks
rotated across rows so load drift lands on every row: one English
sentence ("This is a test of the runtime reference path."), the
same reference audio, seed 42 where the engine exposes one, 4
threads, 12 rounds per row. Wall and RTF are given as
mean / median / P90 over the rounds; RSS is the process peak over
the whole run. This engine's rows are `serve` calls with the
de-esser on. RTF is wall time divided by audio duration; lower is
better. Absolute values move with the shared box's load (the
serve rows spread ±15% in this window); the ordering and the
within-engine ratios are the comparable part.

| Configuration | Wall (s) | Audio | RTF | Peak RSS |
| --- | --- | ---: | --- | ---: |
| Genie-TTS (ONNX Runtime, fp16) | 1.56 / 1.60 / 1.69 | 2.50 s | 0.62 / 0.63 / 0.65 | 5,432 MB |
| This engine, RTN W4 | 1.58 / 1.55 / 1.73 | 2.22 s | 0.72 / 0.70 / 0.78 | 478 MB |
| This engine, GPTQ W4 (shipped) | 1.78 / 1.79 / 1.88 | 2.41 s | 0.74 / 0.74 / 0.78 | 536 MB |
| This engine, GPTQ W4, AVX2 only | 1.96 / 1.98 / 2.05 | 2.41 s | 0.81 / 0.82 / 0.85 | 537 MB |
| This engine, fp32 | 2.69 / 2.59 / 2.96 | 2.51 s | 1.07 / 1.03 / 1.18 | 2,661 MB |
| This engine, W8-promoted packs | 3.15 / 3.09 / 3.40 | 2.57 s | 1.23 / 1.20 / 1.32 | 583 MB |
| Upstream GPT-SoVITS (PyTorch CPU) | 3.64 / 3.53 / 3.97 | 2.54 s | 1.43 / 1.39 / 1.56 | 5,033 MB |

Notes: Genie exposes no seed, so its generated length varies per
round and its RTF figures are statistics of per-round ratios.
Per-step cost is identical across this engine's pack
variants (same format, same kernels; verified on fixed
teacher-forced steps) — their wall and RTF differences come from
the lengths each pack generates under sampling and, for W8, from
wider weight traffic. Within this engine, GPTQ/RTN wall ratio is
×1.13 and GPTQ/W8 is ×0.57. AVX2-only trails all-tiers (RTF 0.81
vs 0.74); the two rows run the same binary and differ only in
tier dispatch.

Correctness is gated against the reference implementations: GPT
teacher-forced token agreement is 361/361 at fp32, 320/361 on the
shipped GPTQ W4 packs, 299/361 on RTN W4 and 352/361 on the
W8-promoted packs; VITS waveform correlation against the fp32
reference is 1.000000 (fp32), 0.963919 (GPTQ W4), 0.959881
(RTN W4) and 0.968016 (W8). The Chinese and English G2P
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

## Acknowledgments

Thank you to the authors and contributors of these projects:

- [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS), by RVC-Boss and its contributors, defines the v2ProPlus model and its checkpoint format. This engine reimplements inference for that model in C++.
- [Genie-TTS](https://github.com/High-Logic/Genie-TTS), by High-Logic, provides the converter that exports a checkpoint to ONNX graphs. The conversion chain in `tools/` starts from those graphs. Its frontend code and data were the reference for the C++ frontend ports.
- [ruapu](https://github.com/nihui/ruapu), by nihui, detects CPU features at runtime. The engine uses it to select an instruction tier.
- The Chinese frontend data comes from [g2pM](https://github.com/kakaobrain/g2pM), [jieba_fast](https://github.com/deepcs233/jieba_fast) and [pypinyin](https://github.com/mozillazg/python-pinyin). The export tools in this repo convert their data to the plain formats the engine reads.

## License

[MIT](LICENSE). Model weights are not covered: none are distributed
here, and any weights you bring keep their own terms.
