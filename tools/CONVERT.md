# Converting weights

This document describes the conversion of an upstream GPT-SoVITS v2ProPlus checkpoint pair into a runtime root for this engine. Step 0 uses the Genie-TTS converter. Steps 0.5 to 3 use `tools/convert.py`. Each stage is one subcommand. You can rerun each stage on its own.

Terms: a *graph* is an ONNX file. A *pack* is an `.npz` file with quantized weights. A *root* is the directory tree the engine loads.

## Step 0: checkpoint pair to fp32 graphs

Install Genie-TTS and its data directory. Set `GENIE_DATA_DIR` to the data directory. The data directory holds the HuBERT, RoBERTa, and G2P data.

Call the converter once:

```python
from genie_tts.Converter.v2ProPlus.Converter import convert
convert("voice.ckpt", "voice.pth", "graphs_out/")
```

The converter writes five graphs. The weights travel as flat fp16 external bins next to the graphs:

```
graphs_out/
  t2s_encoder_fp32.onnx              + t2s_encoder_fp32.bin
  t2s_first_stage_decoder_fp32.onnx \
  t2s_stage_decoder_fp32.onnx         + t2s_shared_fp16.bin
  vits_fp32.onnx                     + vits_fp16.bin
  prompt_encoder_fp32.onnx           + prompt_encoder_fp16.bin
```

## Step 0.5: fp32 graphs to the fp32 root layout

The chain reads self-contained fp32 graphs. Convert each graph in `graphs_out/`:

1. Run `python3 tools/convert.py prepare-fp32 convert graphs_out/t2s_encoder_fp32.onnx graphs_out/t2s_encoder_fp32.bin fp32_full/`.
2. Repeat step 1 for the other four graphs. Use `vits_fp16.bin` for the vits graph. Use `t2s_shared_fp16.bin` for both decoder graphs.
3. Run `python3 tools/convert.py prepare-fp32 expose-logits fp32_full/t2s_stage_decoder_fp32.onnx fp32_full/t2s_stage_decoder_logits.onnx`.
4. Run `python3 tools/convert.py prepare-fp32 noiseless fp32_full/vits_fp32.onnx fp32_full/vits_fp32_noiseless.onnx`.

Steps 3 and 4 make the two derived graphs. The fp32 gates read both graphs.

Put `fp32_full/` under `work/` in the root. Add these directories:

- `graphs-fp32/`: the encoder, first decoder, and vits graphs, plus the logits variant under the stage decoder name.
- `host/data/`: `symbols.txt`, `cmudict.tsv`, `namedict.tsv` from the Genie G2P data.
- `host/refpacks/`: one `.rpk` file per voice tag, plus `index.json`.
- `host/refextract/`: the runtime-extraction assets. See REFEXTRACT_ASSETS.md.

`work/fp32_full/` takes about 1.2 GB for a typical voice.

## Step 1: fold

1. Run `python3 tools/convert.py fold gpt fp32_full/t2s_encoder_fp32.onnx folded/t2s_encoder_fp32.onnx`.
2. Repeat step 1 for the first decoder graph and the prompt encoder graph.
3. Run `python3 tools/convert.py fold gpt fp32_full/t2s_stage_decoder_logits.onnx folded/t2s_stage_decoder_fp32.onnx`. The stage decoder template is the logits variant. The packed stage graph must expose `logits_penalized`.
4. Run `python3 tools/convert.py fold vits fp32_full/vits_fp32.onnx folded/vits_wnfold.onnx`.

Put the output under `work/folded/` in the root.

## Step 2: quantize

The shipped packs use GPTQ. The RTN stages make the fallback packs. The RTN stages also make the inputs for the GPTQ stages.

### GPT pack, RTN

Run:

```
python3 tools/convert.py quant-gpt-rtn --folded work/folded --packs wo-packs --baked work/wo_graphs
```

The stage writes the per-graph W4 packs and `wo-packs/manifest.json`. It also writes baked graphs under `work/wo_graphs/w4/`. Group width is 64. The scheme is asymmetric RTN. The RTN packs score 299/361 on the tf gate.

The shipped root uses one shared decoder pack, `gpt_decoder_shared_w4.npz`. The GPTQ stage below writes that pack.

### GPT pack, GPTQ (shipped)

Do the steps in order. The Hessian capture script reads its inputs from the data root hardcoded in `convert.py` (the `capture-hessians` section). Set that path before you run step 1.

1. Run `python3 tools/convert.py capture-hessians gpt_first`.
2. Run `python3 tools/convert.py capture-hessians gpt_stage`.
3. Run `python3 tools/convert.py quant-gpt-gptq --data-root ROOT --old-pack wo-packs/gpt_decoder_shared_w4.npz --out shared_fp32h.npz`. Use the RTN shared pack as `--old-pack`.
4. Bake `shared_fp32h.npz` into the folded graphs. Recapture the stage Hessian from the quantized model, with the same rollouts as step 2. Save it as `H_gpt_stage_q.npz`.
5. Run `python3 tools/convert.py quant-gpt-gptq --data-root ROOT --old-pack wo-packs/gpt_decoder_shared_w4.npz --out wo-packs/gpt_decoder_shared_w4.npz --alpha 4 --h-stage H_gpt_stage_q.npz`.

Step 5 is the shipped pack. It scores 320/361 on the tf gate. Its size is 45,284,276 bytes. The full GPT pack set is 47,451,020 bytes.

Warning: do not use `--act-order`. It drops the tf gate score to 168/361.
Warning: do not recapture the first Hessian from the quantized model. Keep the fp32 first Hessian from step 1. The self-calibrated first Hessian drops the score to 313/361.

### Vits pack, RTN

Run:

```
python3 tools/convert.py quant-vits --src work/folded/vits_wnfold.onnx --packs wo-packs --bake-out work/vits_w4_variants/vits_w4hybrid.onnx
```

The base map packs `enc_p` and the codebook at W8. It packs all other tensors at W4. The pack scores 0.959881 on the vits gate. The stage writes `wo-packs/sovits_vits_w4hybrid.npz` and `wo-packs/manifest_vits_w4hybrid.json`.

### Vits pack, GPTQ (shipped)

Do the steps in order. Steps 2 to 5 are two rounds. Round 2 recaptures the calibration on the round 1 baked graph.

1. Run `python3 tools/convert.py capture-vits-cal --src work/folded/vits_wnfold.onnx --manifest wo-packs/manifest_vits_w4hybrid.json --feed work/memopt/vits_feed.npz --out cal1.npz`.
2. Run `python3 tools/convert.py quant-vits --src work/folded/vits_wnfold.onnx --packs wo-packs --gptq dec_res --gptq-cal cal1.npz --bake-out work/vits_w4_variants/vits_w4hybrid.onnx`.
3. Run `python3 tools/convert.py capture-vits-cal --src work/vits_w4_variants/vits_w4hybrid.onnx --manifest wo-packs/manifest_vits_w4hybrid.json --feed work/memopt/vits_feed.npz --out cal2.npz`.
4. Repeat step 2 with `--gptq-cal cal2.npz`.

The round 2 pack is the shipped pack. It scores 0.963919 on the vits gate. Its size is 43,523,616 bytes. The size is equal to the RTN pack size.

Warning: do not apply GPTQ to `dec_io`. Its calibration Grams are rank-deficient. The gate score collapses.
Warning: do not apply GPTQ to `flow`. Its RTN error cancels part of the front-end error. Every measured change to `flow` lowers the gate score.

## Step 3: pack the graphs

1. Run `python3 tools/convert.py pack-gpt --folded work/folded --packs wo-packs --out host/packed_graphs`.
2. Run `python3 tools/convert.py pack-vits --src work/folded/vits_wnfold.onnx --packs wo-packs --out host/packed_graphs`.

Step 2 also splits the packed vits graph. It writes `vits_front.onnx` and `vits_dec.onnx` next to `vits_wnfold.onnx`. Pass `--no-split` to skip the split. Run `python3 tools/convert.py split-vits IN FRONT DEC` to split on its own.

## The one-command chain

`python3 tools/convert.py all --fp32-root IN --out OUT` runs steps 0.5 to 3 in order. It carries the fp32 side of the input root into the output root. It makes the derived graphs when the input root lacks them.

The `all` chain does not run the GPTQ stages. Its GPT packs are the RTN packs at 299/361. Its vits map raises `dec` and `flow` to W8. That vits pack scores 0.968016 and takes 62.8 MB. The shipped root does not use this output. To make the shipped root, run the GPTQ steps in step 2 after the `all` chain, or run the stages in order.

Manifest `pack_file` entries are bare file names. The engine resolves them against `<root>/wo-packs/`. You can move a converted root to any path.

## Sizes

The shipped GPT pack set is 47,451,020 bytes. The shipped vits pack is 43,523,616 bytes. Each packed graph is about 2 MB. A full root takes several GB. The root also carries the fp32 graphs, the folded graphs, and the baked graphs. The runtime loads only `wo-packs/` and `host/` in W4 mode.

## Verify a converted root

Build the check tools first: `cmake -S engine -B build`. Run the four gates:

```
build/tf_check   --root OUT
build/tf_check   --root OUT --mode fp32
build/vits_check --root OUT
build/vits_check --root OUT --fp32 --graph OUT/work/fp32_full/vits_fp32_noiseless.onnx
```

Expected results for the shipped packs: tf 320/361, tf fp32 361/361, vits 0.963919, vits fp32 1.000000.
