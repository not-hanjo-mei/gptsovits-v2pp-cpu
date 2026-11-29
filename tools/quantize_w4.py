#!/usr/bin/env python3
"""fp32 root -> W4 root: the one-command weight-quantization entry.

Takes a root whose fp32 assets are in place (work/fp32_full/ with the
self-contained fp32 graphs; see CONVERT.md for how those are made
from a .ckpt/.pth pair) and produces a complete runtime root whose
GPT and vits weights are the shipped W4 packs, with the fp32 side
carried over untouched so both precision tiers keep working:

    quantize_w4.py --fp32-root IN --out OUT [--python EXE] [--skip-fold]

Stages (each a tools/ script, run as a subprocess; the first failure
stops the pipeline and names the stage):
  1. fold        fold_transpose.py (GPT graphs) + wn_fold.py (vits)
                 -> OUT/work/folded/
  2. quant_gpt   quant_wo.py -> OUT/wo-packs/{gpt_*_w4.npz,manifest.json}
                 + baked graphs in OUT/work/wo_graphs/w4/
  3. quant_vits  vits_w4_hybrid.py (dec+flow raised to W8)
                 -> OUT/wo-packs/sovits_vits_w4hybrid.npz
                 + manifest_vits_w4hybrid.json + baked E graph
  4. pack_gpt    make_packed_graphs.py -> OUT/host/packed_graphs/ (GPT)
  5. pack_vits   make_packed_vits.py -> OUT/host/packed_graphs/vits_wnfold.onnx
                 (+ noiseless probe pair in OUT/work/memopt/ for the gates)
  6. split_vits  split_vits.py -> vits_front.onnx + vits_dec.onnx (streaming)

Carried over from the input root unchanged: work/fp32_full/,
graphs-fp32/ (rebuilt from fp32_full if absent, with the stage
decoder taken from the logits variant), host/data/, host/refpacks/,
host/refextract/ (when present), and the gate fixtures
work/inputs.npz, work/token_metrics.json, work/memopt/vits_feed.npz,
work/memopt/vits_fz.npy (when present; the check tools need them,
the runtime does not).

Python requirements: numpy + onnx for all stages, onnxruntime for
wn_fold.py. --python selects the interpreter (default: this one).
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

TOOLS = os.path.dirname(os.path.abspath(__file__))
GPT_GRAPHS = ["t2s_encoder_fp32.onnx", "t2s_first_stage_decoder_fp32.onnx",
              "t2s_stage_decoder_fp32.onnx"]


def run_stage(name, argv):
    print(f"\n=== stage {name}: {' '.join(argv[1:])}", flush=True)
    t0 = time.time()
    r = subprocess.run(argv)
    if r.returncode != 0:
        sys.exit(f"stage {name} FAILED (exit {r.returncode})")
    print(f"=== stage {name} done in {time.time() - t0:.0f}s", flush=True)


def copy_tree(src, dst):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=False)


def copy_file(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--skip-fold", action="store_true",
                    help="reuse <fp32-root>/work/folded instead of regenerating it")
    args = ap.parse_args()
    py = args.python
    src_root = os.path.abspath(args.fp32_root)
    out = os.path.abspath(args.out)

    fp32_full = os.path.join(src_root, "work", "fp32_full")
    for f in GPT_GRAPHS + ["vits_fp32.onnx"]:
        p = os.path.join(fp32_full, f)
        if not os.path.exists(p):
            sys.exit(f"input root is missing {p}; see CONVERT.md for the fp32 root layout")
    os.makedirs(out, exist_ok=True)

    # ---- carry the fp32 side over unchanged -------------------------
    print("=== stage carry: fp32 assets ->", out, flush=True)
    copy_tree(fp32_full, os.path.join(out, "work", "fp32_full"))
    # The fp32 gates need two derived variants; make any the input
    # root does not already carry (into the OUTPUT copy only).
    out_full = os.path.join(out, "work", "fp32_full")
    logits = os.path.join(out_full, "t2s_stage_decoder_logits.onnx")
    if not os.path.exists(logits):
        run_stage("fp32-variants", [py, os.path.join(TOOLS, "expose_logits.py"),
                                    os.path.join(out_full, "t2s_stage_decoder_fp32.onnx"), logits])
    noiseless = os.path.join(out_full, "vits_fp32_noiseless.onnx")
    if not os.path.exists(noiseless):
        run_stage("fp32-variants", [py, os.path.join(TOOLS, "make_noiseless_vits.py"),
                                    os.path.join(out_full, "vits_fp32.onnx"), noiseless])
    g32_src = os.path.join(src_root, "graphs-fp32")
    g32_dst = os.path.join(out, "graphs-fp32")
    if os.path.isdir(g32_src):
        copy_tree(g32_src, g32_dst)
    else:
        os.makedirs(g32_dst, exist_ok=True)
        for f in ["t2s_encoder_fp32.onnx", "t2s_first_stage_decoder_fp32.onnx", "vits_fp32.onnx"]:
            copy_file(os.path.join(fp32_full, f), os.path.join(g32_dst, f))
        # The variants step above guarantees the logits variant exists
        # in the output fp32_full; the host's --fp32-graphs wants it
        # under the plain stage-decoder name.
        copy_file(logits, os.path.join(g32_dst, "t2s_stage_decoder_fp32.onnx"))
        print("  graphs-fp32/ rebuilt from fp32_full (stage = logits variant)")
    for sub in ("host/data", "host/refpacks", "host/refextract"):
        s = os.path.join(src_root, sub)
        if os.path.isdir(s):
            copy_tree(s, os.path.join(out, sub))
        else:
            print(f"  note: {sub} not in input root, skipped")
    for rel in ("work/inputs.npz", "work/token_metrics.json",
                "work/memopt/vits_feed.npz", "work/memopt/vits_fz.npy"):
        s = os.path.join(src_root, rel)
        if os.path.exists(s):
            copy_file(s, os.path.join(out, rel))
        else:
            print(f"  note: gate fixture {rel} not in input root, skipped")

    # ---- stage 1: fold ----------------------------------------------
    # Fold from the OUTPUT copy of fp32_full: the variants step above
    # guarantees it is complete. The stage decoder's fold template is
    # the LOGITS variant (saved under the plain name): the packed
    # stage graph must expose logits_penalized, which both the host's
    # sampler and tf_check_free read.
    folded = os.path.join(out, "work", "folded")
    os.makedirs(folded, exist_ok=True)
    if args.skip_fold:
        src_folded = os.path.join(src_root, "work", "folded")
        if not os.path.isdir(src_folded):
            sys.exit("--skip-fold but input root has no work/folded")
        copy_tree(src_folded, folded)
        print("=== stage fold: copied existing work/folded (--skip-fold)", flush=True)
    else:
        for f in ["t2s_encoder_fp32.onnx", "t2s_first_stage_decoder_fp32.onnx"] + (
                ["prompt_encoder_fp32.onnx"]
                if os.path.exists(os.path.join(out_full, "prompt_encoder_fp32.onnx")) else []):
            run_stage("fold", [py, os.path.join(TOOLS, "fold_transpose.py"),
                               os.path.join(out_full, f), os.path.join(folded, f)])
        run_stage("fold", [py, os.path.join(TOOLS, "fold_transpose.py"),
                           os.path.join(out_full, "t2s_stage_decoder_logits.onnx"),
                           os.path.join(folded, "t2s_stage_decoder_fp32.onnx")])
        run_stage("fold", [py, os.path.join(TOOLS, "wn_fold.py"),
                           os.path.join(out_full, "vits_fp32.onnx"),
                           os.path.join(folded, "vits_wnfold.onnx")])

    packs = os.path.join(out, "wo-packs")
    packed_graphs = os.path.join(out, "host", "packed_graphs")
    os.makedirs(packed_graphs, exist_ok=True)
    vits_wnfold = os.path.join(folded, "vits_wnfold.onnx")
    baked_e = os.path.join(out, "work", "vits_w4_variants", "vits_w4hybrid.onnx")

    # ---- stages 2-6 --------------------------------------------------
    run_stage("quant_gpt", [py, os.path.join(TOOLS, "quant_wo.py"),
                            "--folded", folded, "--packs", packs,
                            "--baked", os.path.join(out, "work", "wo_graphs")])
    # Shipped vits precision map (2026-11-29 quality pass): the hybrid's
    # base map with dec and flow raised to W8, i.e. every packed vits
    # tensor at W8. vits packed corr 0.968016 vs 0.959881 for the base
    # map, at +18.4 MiB of pack. A leaner variant, --raise dec_res=w8
    # alone, measures 0.965138 at +9.4 MiB.
    run_stage("quant_vits", [py, os.path.join(TOOLS, "vits_w4_hybrid.py"),
                             "--src", vits_wnfold, "--packs", packs,
                             "--raise", "dec=w8", "--raise", "flow=w8",
                             "--bake-out", baked_e])
    run_stage("pack_gpt", [py, os.path.join(TOOLS, "make_packed_graphs.py"),
                           "--folded", folded, "--packs", packs,
                           "--out", packed_graphs])
    run_stage("pack_vits", [py, os.path.join(TOOLS, "make_packed_vits.py"),
                            "--src", vits_wnfold, "--packs", packs,
                            "--out", packed_graphs,
                            "--probes", os.path.join(out, "work", "memopt"),
                            "--baked-e", baked_e])
    run_stage("split_vits", [py, os.path.join(TOOLS, "split_vits.py"),
                             os.path.join(packed_graphs, "vits_wnfold.onnx"),
                             os.path.join(packed_graphs, "vits_front.onnx"),
                             os.path.join(packed_graphs, "vits_dec.onnx")])

    print(f"\nW4 root ready: {out}")
    for root, _dirs, files in os.walk(out):
        for f in sorted(files):
            p = os.path.join(root, f)
            print(f"  {os.path.relpath(p, out)}  {os.path.getsize(p) / 1048576:.1f} MB")
    print("\ngates:")
    print(f"  tf_check_free    --root {out}                      (expect tf_agree 299/361)")
    print(f"  tf_check_free    --root {out} --mode fp32          (expect 361/361)")
    print(f"  vits_check_free  --root {out}                      (expect corr 0.968016)")
    print(f"  vits_check_free  --root {out} --fp32 --graph {out}/work/fp32_full/vits_fp32_noiseless.onnx"
          f"  (expect corr 1.000000)")


if __name__ == "__main__":
    main()
