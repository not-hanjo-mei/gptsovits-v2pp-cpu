# Converting weights

Two halves:

- **Step 0** turns an upstream GPT-SoVITS **v2ProPlus** checkpoint
  pair (`.ckpt` + `.pth`) into fp32 ONNX graphs. It is done with the
  Genie-TTS converter and is *not* orchestrated by this repo; this
  document describes the exact call and the layout it produces.
- **Step 1** turns those fp32 assets into this engine's shipped W4
  root. It is one command, `tools/quantize_w4.py`, fully scripted
  here.

## Step 0: .ckpt/.pth -> ONNX (Genie-TTS, external)

Install Genie-TTS (the `genie_tts` Python package) and its data
directory (HuBERT, RoBERTa, speaker-verification models and the G2P
data; `GENIE_DATA_DIR` points at it). The converter is a single
function:

```python
from genie_tts.Converter.v2ProPlus.Converter import convert
convert("voice.ckpt", "voice.pth", "graphs_out/")
```

It loads the s1 checkpoint (`.ckpt`) and the s2/v2ProPlus weights
(`.pth`) with torch and exports five fp32-named graphs. The weights
travel as flat **fp16 external bins** next to the graphs:

```
graphs_out/
  t2s_encoder_fp32.onnx            + t2s_encoder_fp32.bin
  t2s_first_stage_decoder_fp32.onnx \
  t2s_stage_decoder_fp32.onnx       + t2s_shared_fp16.bin
  vits_fp32.onnx                   + vits_fp16.bin
  prompt_encoder_fp32.onnx         + prompt_encoder_fp16.bin
```

### Step 0.5: ONNX -> the fp32 root layout

The quantization chain consumes **self-contained fp32 graphs** (the
fp16 bins materialized into the fp32 external-data layout the graphs
declare). Per graph:

```
python3 tools/convert_fp16_external.py graphs_out/t2s_encoder_fp32.onnx \
        graphs_out/t2s_encoder_fp32.bin  fp32_full/
# ... same for the other four graphs (vits uses vits_fp16.bin,
# both decoders share t2s_shared_fp16.bin)
```

Two derived variants of the fp32 graphs are also part of the layout
(the fp32 gates need them; `quantize_w4.py` regenerates either one
into the output root if the input root does not carry it):

```
python3 tools/expose_logits.py      fp32_full/t2s_stage_decoder_fp32.onnx \
                                    fp32_full/t2s_stage_decoder_logits.onnx
python3 tools/make_noiseless_vits.py fp32_full/vits_fp32.onnx \
                                    fp32_full/vits_fp32_noiseless.onnx
```

A complete fp32 root then looks like:

```
root/
  work/fp32_full/    the five graphs above + the two variants
  graphs-fp32/       encoder, first, vits as-is; the stage decoder
                     file holds the *logits* variant's content
                     (the v2pp --fp32-graphs load path reads this directory)
  host/data/         symbols.txt, cmudict.tsv, namedict.tsv
                     (dumped from the Genie env's G2P data)
  host/refpacks/     <tag>.rpk + index.json, precomputed reference
                     features per voice tag
  host/refextract/   runtime-extraction assets (optional; see
                     REFEXTRACT_ASSETS.md)
```

`work/fp32_full/` is about 1.2 GB for a typical voice (vits 239 MB,
each GPT decoder 293 MB, prompt encoder 85 MB, encoder 11 MB).

## Step 1: fp32 root -> W4 root (this repo)

```
python3 tools/quantize_w4.py --fp32-root IN --out OUT
```

Requirements: `numpy` + `onnx` for every stage, plus `onnxruntime`
for the vits weight-norm fold. `--python` picks the interpreter;
`--skip-fold` reuses `IN/work/folded/` instead of regenerating it.

The pipeline (each stage is a `tools/` script, run as a subprocess;
the first failure stops the run and names the stage):

| stage | script | does |
|---|---|---|
| fold | `fold_transpose.py`, `wn_fold.py` | fold constant transposes (GPT graphs) and weight-norm closures (vits) -> `work/folded/`; the stage decoder's template is the **logits variant**, saved under the plain name, so the packed stage graph exposes `logits_penalized` (the host's sampler reads it) |
| quant_gpt | `quant_wo.py` | GPT W4 packs (group-64 asymmetric RTN) + `wo-packs/manifest.json` + baked graphs in `work/wo_graphs/w4/` |
| quant_vits | `vits_w4_hybrid.py` | vits hybrid pack + `manifest_vits_w4hybrid.json` + baked E graph; precision map: the hybrid's base map (enc_p + codebook at W8, rest W4) with dec and flow raised to W8, so every packed tensor ships at W8 (2026-11-29 quality pass; see `quantize_w4.py`) |
| pack_gpt | `make_packed_graphs.py` | rewrite the two decoder graphs to `v2pp::PackedMatMul` -> `host/packed_graphs/` + sidecars |
| pack_vits | `make_packed_vits.py` | rewrite vits to PackedConv/PackedConvTranspose/PackedGather -> `host/packed_graphs/vits_wnfold.onnx` + sidecar (+ noiseless probe pair in `work/memopt/`) |
| split_vits | `split_vits.py` | split the packed vits at the decoder boundary -> `vits_front.onnx` + `vits_dec.onnx` (streaming) |

`dequant_wo.py` is the shared pack-format library (used by
`make_packed_graphs.py`); `vits_w4_pack.py` is both the all-W4 vits
measurement packer and the function library `vits_w4_hybrid.py`
imports.

Carried from the input root into the output root unchanged:
`work/fp32_full/`, `graphs-fp32/`, `host/data/`, `host/refpacks/`,
`host/refextract/`, and the gate fixtures (`work/inputs.npz`,
`work/token_metrics.json`, `work/memopt/vits_feed.npz`,
`work/memopt/vits_fz.npy`). The fixtures are check-tool test data
tied to specific reference tags (neutral1/caring1), not conversion
products; the runtime does not need them, the gates do.

Manifest `pack_file` entries are bare file names; the engine
resolves them against `<root>/wo-packs/`, so a converted root can
be moved freely. (Roots converted by the original scripts recorded
absolute build-machine paths and break when moved.)

### Not in the chain

`gptq_pack.py` (GPTQ-calibrated "W4-plus" GPT packs) was an
experiment in the old tree and is deliberately not ported: the
shipped and gated W4 pack is the RTN pack from `quant_wo.py`, and
the packed graphs are built from it. The all-W4 vits pack
(`vits_w4_pack.py` standalone) is likewise a measurement artifact;
the shipped vits pack is the hybrid.

### Higher-precision GPT packs (optional)

`gpt_pack_promote.py` assembles a scratch root whose GPT side trades
size for teacher-forced agreement with the fp32 tier (299/361 for the
RTN W4 packs on the reference voice). Its default recipe --
all decoder MatMuls at W8 in the shared pack, the W8 encoder pack's
baked encoder graph, the audio embedding baked at fp32 -- measures
352/361 at ~80 MB of GPT packs, and its module docstring records the
full sensitivity ladder it was derived from. The reference root
ships this recipe. The output root loads
with the stock engine; nothing about the format changes.

### GPTQ vits W4 (optional, same pack format)

`vits_w4_hybrid.py --gptq dec_res --gptq-cal CAL` packs the dec
resblocks' W4 tensors with GPTQ error compensation instead of RTN,
using input Grams captured by `vits_cal_capture.py` from the gate
feed. Two rounds (recapture on the round-1 baked graph, rebuild)
take the hybrid pack's corr on the reference voice from 0.959881 to
0.963919 at identical size (43.5 MB). Do not extend it to dec_io or
flow; both measure worse (see `vits_gptq.py`).

### Sizes

For the reference voice used in validation: the promoted GPT packs
total 80.3 MB (shared decoder pack 77.4 MB, encoder pack 2.9 MB;
the RTN W4 packs are 47.4 MB), the vits hybrid pack
is 62.8 MB, and the packed graphs are ~2 MB each. A full output
root is several GB because it also carries the whole fp32 side
(fp32_full, folded graphs, baked graphs, gate probes); the part
the runtime loads in W4 mode is `wo-packs/` + `host/`.

## Verifying a converted root

With the check tools built (`cmake -S engine -B build`):

```
build/tf_check   --root OUT                    # tf_agree 352/361 (promoted packs; RTN W4: 299/361)
build/tf_check   --root OUT --mode fp32        # tf_agree 361/361
build/vits_check --root OUT                    # native_packed_vs_fp32 corr 0.968016
build/vits_check --root OUT --fp32 \
    --graph OUT/work/fp32_full/vits_fp32_noiseless.onnx   # corr 1.000000
```

The first and third lines gate the W4 tier against the fp32
reference; the second and fourth gate the fp32 tier itself, so a
conversion run proves both tiers on the new root.
