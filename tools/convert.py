#!/usr/bin/env python3
"""Weight conversion chain for the v2pp engine: fp32 graphs -> W4 root.

One file, subcommands per stage; every stage can be rerun on its own.
The shipped packs are the GPTQ ones; the RTN stages are the fallback
path and the starting point for GPTQ calibration. See CONVERT.md for
the full recipe and the order the stages run in.

Subcommands:
  prepare-fp32 convert|expose-logits|noiseless   step 0.5 graph surgery
  fold gpt|vits                                  constant / weight-norm fold
  quant-gpt-rtn                                  GPT W4 packs, RTN
  capture-hessians gpt_encoder|gpt_first|gpt_stage
  quant-gpt-gptq                                 GPT shared pack, GPTQ
  capture-vits-cal                               vits input Grams for GPTQ
  quant-vits [--gptq dec_res --gptq-cal FILE]    vits hybrid pack
  quant-vits-allw4                               vits all-W4 measurement pack
  pack-gpt                                       packed GPT graphs
  pack-vits [--no-split]                         packed vits graph + split
  split-vits IN FRONT DEC                        vits split only
  check-dequant [--check DIR]                    pack restore check
  all --fp32-root IN --out OUT                   the one-command chain

Requirements: numpy + onnx for all stages, onnxruntime for the vits
fold, the Hessian capture and the vits calibration capture, scipy
for vits GPTQ.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

GROUP = 64



# ====================================================================
# prepare-fp32 convert  (from convert_fp16_external.py)
# ====================================================================
"""Convert a Genie-style fp16 external weight bin to the fp32
external data file an ONNX graph declares.

Some Genie exports ship their weights as one flat fp16 bin while
the graph declares fp32 external tensors (fp32 offsets/lengths,
tensors laid out consecutively in graph order). Genie's own
loader converts the whole bin to fp32 in memory and patches the
tensors back in; this tool materializes the same conversion on
disk so a stock loader can read the graph unchanged:

    convert_fp16_external.py GRAPH.onnx FP16.bin OUTDIR

Copies GRAPH.onnx into OUTDIR and writes the converted fp32 bin
next to it under the location name the graph references. All
external tensors must share one location.
"""



def main_prepare_convert():
    src, fp16_path, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
    m = onnx.load(src, load_external_data=False)
    locations = set()
    total = 0
    for t in m.graph.initializer:
        if t.data_location != onnx.TensorProto.EXTERNAL:
            continue
        kv = {e.key: e.value for e in t.external_data}
        locations.add(kv["location"])
        total = max(total, int(kv["offset"]) + int(kv["length"]))
    if len(locations) != 1:
        sys.exit(f"expected exactly one external location, got {locations}")
    fp16 = np.fromfile(fp16_path, dtype=np.float16)
    if fp16.size * 4 != total:
        sys.exit(f"size mismatch: fp16 bin holds {fp16.size} elements "
                 f"({fp16.size * 4} fp32 bytes), graph expects {total}")
    os.makedirs(outdir, exist_ok=True)
    shutil.copy(src, os.path.join(outdir, os.path.basename(src)))
    out = os.path.join(outdir, locations.pop())
    fp16.astype(np.float32).tofile(out)
    print(f"{out}: {total} bytes fp32 from {fp16_path}")




# ====================================================================
# prepare-fp32 expose-logits  (from expose_logits.py)
# ====================================================================
# """Add the penalized-logits tensor as an extra output of the stage decoder graph,
# so token consistency can be measured on the reproducible greedy path."""
def main_prepare_expose_logits():
    src, dst = sys.argv[1], sys.argv[2]
    m = onnx.load(src)
    g = m.graph
    target = '/Div_1_output_0'
    assert any(target in n.output for n in g.node), 'logits tensor not found'
    if not any(o.name == 'logits_penalized' for o in g.output):
        g.output.add().name = 'logits_penalized'
        # wire via identity-free rename: add an Identity node
        node = g.node.add()
        node.op_type = 'Identity'
        node.input.append(target)
        node.output.append('logits_penalized')
        node.name = 'expose_logits'
    onnx.save(m, dst)
    print('saved', dst)


# ====================================================================
# prepare-fp32 noiseless  (from make_noiseless_vits.py)
# ====================================================================
"""Make the noiseless variant of a vits fp32 graph: zero the noise
scale Constant (the one producing /vq_model/Constant_7_output_0), so
runs are deterministic and comparable across engines. Used for the
fp32 vits gate (vits_check_free --fp32 --graph).

Usage: make_noiseless_vits.py IN.onnx OUT.onnx
"""


NOISE_OUT = "/vq_model/Constant_7_output_0"


def main_prepare_noiseless():
    src, dst = sys.argv[1], sys.argv[2]
    m = onnx.load(src)
    patched = False
    for n in m.graph.node:
        if n.op_type == "Constant" and NOISE_OUT in list(n.output):
            for attr in n.attribute:
                if attr.name == "value":
                    t = numpy_helper.to_array(attr.t)
                    attr.t.CopyFrom(numpy_helper.from_array(np.zeros_like(t)))
                    patched = True
    if not patched:
        sys.exit(f"noise Constant ({NOISE_OUT}) not found in {src}")
    onnx.save(m, dst)
    print(f"{dst}: noise scale zeroed")




# ====================================================================
# fold gpt  (from fold_transpose.py)
# ====================================================================
"""Fold Transpose(initializer|Constant) into a new initializer; rewire consumers.
Semantics-preserving: a transpose of a constant tensor is itself constant."""

def fold(src, dst):
    m = onnx.load(src)
    g = m.graph
    init_map = {t.name: t for t in g.initializer}
    const_map = {}
    for n in g.node:
        if n.op_type == 'Constant':
            for a in n.attribute:
                if a.name == 'value':
                    const_map[n.output[0]] = a.t
    graph_outputs = {o.name for o in g.output}
    producer = {}
    for n in g.node:
        for o in n.output:
            producer[o] = n
    folded = 0
    remove_nodes = set()
    renames = {}
    for n in list(g.node):
        if n.op_type != 'Transpose' or not n.input:
            continue
        inp, out = n.input[0], n.output[0]
        if out in graph_outputs:
            continue
        t = init_map.get(inp) or const_map.get(inp)
        if t is None:
            continue
        arr = numpy_helper.to_array(t)
        perm = None
        for a in n.attribute:
            if a.name == 'perm':
                perm = list(a.ints)
        arr = np.transpose(arr, axes=perm) if perm else np.transpose(arr)
        new_name = out + '_folded'
        g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(arr), name=new_name))
        renames[out] = new_name
        remove_nodes.add(id(n))
        folded += 1
    if renames:
        for n in g.node:
            for i, inp in enumerate(n.input):
                if inp in renames:
                    n.input[i] = renames[inp]
        keep = [n for n in g.node if id(n) not in remove_nodes]
        del g.node[:]
        g.node.extend(keep)
    used = set()
    for n in g.node:
        used.update(n.input)
    used.update(o.name for o in g.output)
    kept = [t for t in g.initializer if t.name in used]
    if len(kept) != len(g.initializer):
        print('  pruned', len(g.initializer) - len(kept), 'unused initializers')
        del g.initializer[:]
        g.initializer.extend(kept)
    onnx.save(m, dst)
    print(os.path.basename(src), 'folded', folded, 'transposes')



def main_fold_gpt():
    fold(sys.argv[1], sys.argv[2])


# ====================================================================
# fold vits  (from wn_fold.py)
# ====================================================================
# Needs onnxruntime (it evaluates the static closures with it).
"""Fold weight-norm subgraphs (g/v -> effective weight) feeding Conv/ConvTranspose.
Each static ancestor closure is evaluated exactly with a mini ORT session."""

def fold_wn(src, dst):
    import onnxruntime as ort
    m = onnx.load(src)
    g = m.graph
    init_names = {t.name for t in g.initializer}
    producer = {}
    for n in g.node:
        for o in n.output:
            producer[o] = n
    consumers = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)

    def static_closure(tname):
        """Return (nodes topo-sorted, needed initializers) if tname is fully static."""
        nodes, seen, inits = [], set(), set()
        stack = [tname]
        while stack:
            t = stack.pop()
            if t in init_names:
                inits.add(t); continue
            n = producer.get(t)
            if n is None:
                return None
            if id(n) in seen:
                continue
            seen.add(id(n)); nodes.append(n)
            stack.extend(n.input)
        nodes.reverse()
        return nodes, inits

    folded = 0
    for n in list(g.node):
        if n.op_type not in ('Conv', 'ConvTranspose') or len(n.input) < 2:
            continue
        w = n.input[1]
        if w in init_names:
            continue
        cl = static_closure(w)
        if cl is None:
            continue
        nodes, inits = cl
        sub = helper.make_graph(nodes, 'wn_sub',
                                [], [helper.make_tensor_value_info(w, TensorProto.FLOAT, None)])
        sub.initializer.extend([t for t in g.initializer if t.name in inits])
        subm = helper.make_model(sub, producer_name='wn_fold')
        subm.ir_version = 8
        del subm.opset_import[:]
        subm.opset_import.extend(m.opset_import)
        so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        arr = ort.InferenceSession(subm.SerializeToString(), sess_options=so, providers=['CPUExecutionProvider']).run(None, {})[0]
        new_name = w + '_wnfold'
        g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(arr), name=new_name))
        n.input[1] = new_name
        folded += 1
    # prune dead nodes: reachability from graph outputs
    live = set(o.name for o in g.output)
    changed = True
    keep_nodes = set()
    while changed:
        changed = False
        for n in g.node:
            if any(o in live for o in n.output) and id(n) not in keep_nodes:
                keep_nodes.add(id(n)); live.update(n.input); changed = True
    before = len(g.node)
    keep = [n for n in g.node if id(n) in keep_nodes]
    del g.node[:]; g.node.extend(keep)
    used = set()
    for n in g.node: used.update(n.input)
    used.update(o.name for o in g.output)
    kept_inits = [t for t in g.initializer if t.name in used]
    dropped_inits = len(g.initializer) - len(kept_inits)
    del g.initializer[:]; g.initializer.extend(kept_inits)
    onnx.save(m, dst)
    print(os.path.basename(src), 'wn-folded convs:', folded, '| nodes', before, '->', len(keep),
          '| inits dropped:', dropped_inits, '| size', os.path.getsize(dst))



def main_fold_vits():
    fold_wn(sys.argv[1], sys.argv[2])


# ====================================================================
# check-dequant library + standalone  (from dequant_wo.py)
# ====================================================================
# Imported as a library by make_packed_graphs.py (restore());
# run standalone only for --check.
"""Reference dequantizer for the weight-only packs in this directory.

Reads manifest.json + the .npz packs, restores fp32 weights, and (with --check)
compares them against the source fp32 graphs to prove the only error in a pack
is the quantization itself. Usage:
    python dequant_wo.py --check <dir-of-folded-fp32-graphs>
"""


def dequant_w8(q, scale):
    flat = q.reshape(q.shape[0], -1).astype(np.float32)
    return (flat * scale[:, None]).reshape(q.shape)

def dequant_w4(packed, scale, zero, shape):
    rows, cols = shape
    q = np.empty((rows, cols // GROUP, GROUP), dtype=np.uint8)
    q[:, :, 0::2] = packed >> 4
    q[:, :, 1::2] = packed & 0xF
    return ((q.astype(np.float32) - zero[:, :, None].astype(np.float32)) * scale[:, :, None]).reshape(shape)

def restore(pack_npz, manifest_entries):
    store = np.load(pack_npz)
    out = {}
    for e in manifest_entries:
        name = e['name']
        if e['scheme'] == 'fp32-residual':
            out[name] = store[name]
        elif e['scheme'].startswith('w8'):
            out[name] = dequant_w8(store[name], store[name + '@scale'])
        elif e['scheme'].startswith('w4'):
            out[name] = dequant_w4(store[name], store[name + '@scale'], store[name + '@zero'], e['shape'])
    return out

def main_check_dequant():
    here = os.path.dirname(os.path.abspath(__file__))
    manifest = json.load(open(os.path.join(here, 'manifest.json')))
    src_dir = sys.argv[sys.argv.index('--check') + 1] if '--check' in sys.argv else None
    import onnx
    from onnx import numpy_helper
    for tag, schemes in manifest.items():
        for scheme, info in schemes.items():
            restored = restore(info['pack_file'], info['manifest'])
            if src_dir:
                src_name = {'gpt_encoder': 't2s_encoder_fp32.onnx', 'gpt_first': 't2s_first_stage_decoder_fp32.onnx',
                            'gpt_stage': 't2s_stage_decoder_fp32.onnx', 'sovits_vits': 'vits_wnfold.onnx'}[tag]
                m = onnx.load(os.path.join(src_dir, src_name))
                worst = 0.0
                for t in m.graph.initializer:
                    if t.name in restored:
                        worst = max(worst, float(np.max(np.abs(restored[t.name] - numpy_helper.to_array(t)))))
                print(f'{tag} {scheme}: restored {len(restored)} tensors, max err vs source = {worst:.6g}')
            else:
                print(f'{tag} {scheme}: restored {len(restored)} tensors')


# ====================================================================
# quant-gpt-rtn  (from quant_wo.py)
# ====================================================================
# The scheme set is selectable (the shipped chain needs only w4
# for the GPT graphs; the vits graph is packed by vits_w4_hybrid.py
# instead).
"""Weight-only packs for the GPT graphs: W4 (group 64, asymmetric,
nibble-packed) and optionally W8 (per-channel symmetric).

Reads the folded fp32 graphs, emits per-graph .npz packs plus a
manifest.json into the packs dir, and bakes dequantized measurement
graphs (the pack values restored into a plain fp32 graph) under
<baked>/<scheme>/ -- the tf_check_free "baked" mode consumes those.

Usage:
    quant_wo.py --folded DIR --packs DIR --baked DIR [--schemes w4[,w8]]
"""




def pack_w8(w):
    """per-output-channel symmetric int8."""
    flat = w.reshape(w.shape[0], -1)
    scale = np.max(np.abs(flat), axis=1) / 127.0
    scale = np.where(scale == 0, 1.0, scale)
    q = np.round(flat / scale[:, None]).clip(-127, 127).astype(np.int8).reshape(w.shape)
    return q, scale.astype(np.float32)



def pack_w4(w):
    """group-wise asymmetric along axis 1, group=64; nibble-packed along last axis."""
    assert w.ndim == 2, 'W4 group packing defined for 2D weights'
    rows, cols = w.shape
    assert cols % GROUP == 0, f'cols {cols} not divisible by group {GROUP}'
    wg = w.reshape(rows, cols // GROUP, GROUP)
    mn = wg.min(axis=2)
    mx = wg.max(axis=2)
    scale = np.where(mx > mn, (mx - mn) / 15.0, 1.0).astype(np.float32)
    zero = np.round(-mn / scale).clip(0, 15).astype(np.uint8)
    q = np.round(wg / scale[:, :, None] + zero[:, :, None].astype(np.float32)).clip(0, 15).astype(np.uint8)
    packed = (q[:, :, 0::2] << 4) | q[:, :, 1::2]
    return packed, scale, zero



def bake(graph_path, restored, out_path):
    m = onnx.load(graph_path)
    repl = 0
    for t in m.graph.initializer:
        if t.name in restored:
            arr = restored[t.name]
            t.CopyFrom(numpy_helper.from_array(arr, name=t.name))
            repl += 1
    onnx.save(m, out_path)
    return repl


def process(graph_path, tag, schemes, pack_dir, baked_root):
    m = onnx.load(graph_path)
    weights = {}
    residuals = {}
    for t in m.graph.initializer:
        arr = numpy_helper.to_array(t)
        if arr.dtype == np.float32 and arr.ndim >= 2:
            weights[t.name] = arr
        elif arr.dtype == np.float32:
            residuals[t.name] = arr
    out = {}
    for scheme in schemes:
        store, manifest, restored = {}, [], {}
        max_err = 0.0
        for name, w in weights.items():
            if scheme == 'w8':
                q, scale = pack_w8(w)
                store[name] = q
                store[name + '@scale'] = scale
                rec = dequant_w8(q, scale)
                manifest.append({'name': name, 'shape': list(w.shape), 'scheme': 'w8-per-channel-symmetric'})
            else:
                if w.ndim == 2 and w.shape[1] % GROUP == 0:
                    packed, scale, zero = pack_w4(w)
                    store[name] = packed
                    store[name + '@scale'] = scale
                    store[name + '@zero'] = zero
                    rec = dequant_w4(packed, scale, zero, w.shape)
                    manifest.append({'name': name, 'shape': list(w.shape), 'scheme': f'w4-group{GROUP}-asymmetric'})
                else:
                    q, scale = pack_w8(w)
                    store[name] = q
                    store[name + '@scale'] = scale
                    rec = dequant_w8(q, scale)
                    manifest.append({'name': name, 'shape': list(w.shape), 'scheme': 'w8-fallback (shape not W4-packable)'})
            restored[name] = rec
            max_err = max(max_err, float(np.max(np.abs(rec - w))))
        for name, w in residuals.items():
            store[name] = w
            restored[name] = w
            manifest.append({'name': name, 'shape': list(w.shape), 'scheme': 'fp32-residual'})
        pack_file = os.path.join(pack_dir, f'{tag}_{scheme}.npz')
        np.savez(pack_file, **store)
        gdir = os.path.join(baked_root, scheme)
        os.makedirs(gdir, exist_ok=True)
        out_file = os.path.join(gdir, os.path.basename(graph_path))
        repl = bake(graph_path, restored, out_file)
        # pack_file is recorded as a bare file name: the engine resolves
        # relative pack paths against <root>/wo-packs/, which keeps the
        # manifest valid wherever the root is moved. (The original wrote
        # absolute build-machine paths.)
        out[scheme] = {'pack_file': os.path.basename(pack_file), 'pack_bytes': os.path.getsize(pack_file),
                       'graph_file': out_file, 'graph_bytes': os.path.getsize(out_file),
                       'max_restore_err': max_err, 'tensors_packed': len(weights),
                       'tensors_residual': len(residuals), 'baked': repl, 'manifest': manifest}
        print(tag, scheme, 'pack', out[scheme]['pack_bytes'], 'restore max err', max_err, flush=True)
    return out


def main_quant_gpt_rtn():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folded', required=True, help='dir with the folded fp32 graphs')
    ap.add_argument('--packs', required=True, help='output dir for .npz packs + manifest.json')
    ap.add_argument('--baked', required=True, help='output root for baked measurement graphs (<baked>/<scheme>/)')
    ap.add_argument('--schemes', default='w4', help='comma list, subset of w4,w8 (default w4)')
    args = ap.parse_args()
    schemes = [s.strip() for s in args.schemes.split(',') if s.strip()]
    assert schemes and all(s in ('w4', 'w8') for s in schemes), schemes
    os.makedirs(args.packs, exist_ok=True)

    report = {}
    gpt = [('gpt_encoder', 't2s_encoder_fp32.onnx'),
           ('gpt_first', 't2s_first_stage_decoder_fp32.onnx'),
           ('gpt_stage', 't2s_stage_decoder_fp32.onnx')]
    for tag, fname in gpt:
        report[tag] = process(os.path.join(args.folded, fname), tag, schemes, args.packs, args.baked)
    json.dump(report, open(os.path.join(args.packs, 'manifest.json'), 'w'), indent=1)
    print('WO_DONE')




# ====================================================================
# quant-gpt-gptq  (from gptq_shared_pack.py)
# ====================================================================
"""Shared-pack GPTQ for the GPT decoder: W4 quality work that stays W4.

The shipped W4 pack (gpt_decoder_shared_w4.npz, one pack serving both the
first and the stage decoder graphs) is plain group-64 RTN and scores
299/361 teacher-forced agreement. The historical per-graph GPTQ packs
(work/gptq_pack.py in the data root, "w4plus") score 315 but duplicate the
decoder (2x ~45 MB). This tool GPTQ-quantizes the 96 decoder MatMul/Gemm
weights ONCE, against a combined Hessian H = H_first + alpha * H_stage
captured from the fp32 graphs (work/capture_hessians.py), and writes a
single shared pack in the stock format (group-64 asymmetric, nibble
packed). Everything else in the pack (audio embedding, the w8-fallback
tensor, fp32 residuals) is copied verbatim from the old shared pack.

Measured results (2026-11-30, tf_check on the backup W4 root layout;
all packs 45,284,276 B, total GPT W4 set 47,451,020 B vs RTN 47,441,300):
  RTN shared pack (shipped W4)                       299
  this tool, fp32 Hessians, alpha 1 / 4 / 9.55       315 / 313 / 316
  + self-calibrated stage Hessian, alpha 9.55 / 4    317 / 320  <- best
  + self-calibrated stage Hessian, alpha 2 / 6       307 / 309
  + self-calibrated FIRST Hessian too, alpha 4       313 (hurts; the
    prompt-position mass drags the shared weights off generation)
Self-calibration: bake the GPTQ pack into the folded graphs, re-capture
the stage Hessian from the quantized model's own rollouts (same 82
rollouts as work/capture_hessians.py), rebuild. One round gained
316 -> 320 at the alpha peak. The tf landscape across nearby variants
is jagged (+-7 tokens), so single-point wins near the peak should not
be over-read; the robust gains are RTN 299 -> GPTQ 315 -> self-cal 320.

Options beyond the historical implementation:
  --alpha     weight of the stage-graph Hessian. The tf gate scores only
              stage-graph steps, but the shared weights also serve the
              first graph (prompt processing / KV), so alpha is a real
              trade-off, not a formality.
  --h-first / --h-stage
              override the Hessian files (e.g. self-calibrated captures).
  --act-order quantize in descending diag(H) order (GPTQ's activation
              ordering). Case A (rows) permutes freely; case B permutes
              whole 64-column groups, the only permutation the packed
              group format can represent. MEASURED DEAD END on this
              model (2026-11-30): proxy error improves ~30% but tf
              collapses 316 -> 168 -- the error-feedback compensation
              is tuned to the fp32 calibration manifold and the
              quantized model's own hidden states live off it. Kept
              only for the record; do not use.
  --damp      Hessian dampening as a fraction of mean diag(H).

Usage:
    gptq_shared_pack.py --data-root DIR --old-pack NPZ --out NPZ
                        [--alpha 1.0] [--act-order] [--damp 0.01]
Expects under --data-root: work/folded/t2s_first_stage_decoder_fp32.onnx,
work/ptqplus/{H_gpt_first,H_gpt_stage}.npz and targets_gpt_first.json.
"""


SHRINKS = np.round(np.arange(1.0, 0.49, -0.025), 4)  # 1.00 .. 0.50


def clip_search(block, wts):
    """block: (..., 64); wts: (64,) per-position weights or None.
    Returns scale, zero shaped block.shape[:-1] minimizing weighted MSE
    over a shrink grid of the [min, max] range. (From work/gptq_pack.py.)"""
    mn = block.min(axis=-1)
    mx = block.max(axis=-1)
    rng = mx - mn
    best_err = np.full(mn.shape, np.inf)
    best_scale = np.ones(mn.shape)
    best_zero = np.zeros(mn.shape)
    for f in SHRINKS:
        lo = mn + (1 - f) / 2 * rng
        hi = mx - (1 - f) / 2 * rng
        scale = np.where(hi > lo, (hi - lo) / 15.0, 1.0)
        zero = np.clip(np.round(-lo / scale), 0, 15)
        q = np.clip(np.round(block / scale[..., None] + zero[..., None]), 0, 15)
        rec = (q - zero[..., None]) * scale[..., None]
        err = (block - rec) ** 2
        if wts is not None:
            err = err * wts
        err = err.sum(axis=-1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_scale = np.where(better, scale, best_scale)
        best_zero = np.where(better, zero, best_zero)
    return best_scale, best_zero


def hinv_of(H, damp_frac):
    H = (H + H.T) / 2
    dead = np.diag(H) == 0
    damp = damp_frac * float(np.mean(np.diag(H)[~dead])) if (~dead).any() else 1.0
    H = H.copy()
    H[np.diag_indices_from(H)] += damp
    Hinv = np.linalg.cholesky(np.linalg.inv(H)).T  # upper; inv(H) = Hinv^T Hinv
    return Hinv, dead, damp


def gptq_caseB(Wm, H, damp_frac, act_order):
    """Wm stored (out, in); standard GPTQ along axis 1. With act_order,
    64-column groups are processed in descending mean-diag(H) order and
    un-permuted at the end (scales stay attached to their own group)."""
    out, inn = Wm.shape
    ng = inn // GROUP
    W = Wm.astype(np.float64).copy()
    H = H.copy()
    if act_order:
        gmean = np.diag(H).reshape(ng, GROUP).mean(axis=1)
        gperm = np.argsort(-gmean)                       # group order
        colperm = (gperm[:, None] * GROUP + np.arange(GROUP)[None, :]).ravel()
        W = W[:, colperm]
        H = H[np.ix_(colperm, colperm)]
    Hinv, dead, damp = hinv_of(H, damp_frac)
    if dead.any():
        W[:, dead] = 0
    diagH = np.maximum(np.diag(H), 0)
    qint = np.zeros((out, inn), dtype=np.uint8)
    scales = np.zeros((out, ng), dtype=np.float64)
    zeros_ = np.zeros((out, ng), dtype=np.float64)
    for i in range(inn):
        if i % GROUP == 0:
            s, z = clip_search(W[:, i:i + GROUP], diagH[i:i + GROUP])
            scales[:, i // GROUP] = s
            zeros_[:, i // GROUP] = z
        s = scales[:, i // GROUP]
        z = zeros_[:, i // GROUP]
        q = np.clip(np.round(W[:, i] / s + z), 0, 15)
        qint[:, i] = q.astype(np.uint8)
        qv = (q - z) * s
        err = (W[:, i] - qv) / Hinv[i, i]
        if i + 1 < inn:
            W[:, i + 1:] -= np.outer(err, Hinv[i, i + 1:])
    if act_order:
        inv = np.empty(inn, dtype=np.int64)
        inv[colperm] = np.arange(inn)
        qint = qint[:, inv]
        ginv = np.empty(ng, dtype=np.int64)
        ginv[gperm] = np.arange(ng)
        scales = scales[:, ginv]
        zeros_ = zeros_[:, ginv]
    return qint, scales, zeros_, damp


def gptq_caseA(Wm, H, damp_frac, act_order):
    """Wm stored (in, out); GPTQ along axis 0 (input rows). Row order is
    free (scales are per-row), so act_order is a full row permutation."""
    inn, out = Wm.shape
    W = Wm.astype(np.float64).copy()
    H = H.copy()
    if act_order:
        perm = np.argsort(-np.diag(H))
        W = W[perm]
        H = H[np.ix_(perm, perm)]
    Hinv, dead, damp = hinv_of(H, damp_frac)
    if dead.any():
        W[dead, :] = 0
    qint = np.zeros((inn, out), dtype=np.uint8)
    scales = np.zeros((inn, out // GROUP), dtype=np.float64)
    zeros_ = np.zeros((inn, out // GROUP), dtype=np.float64)
    for i in range(inn):
        row = W[i]
        s, z = clip_search(row.reshape(out // GROUP, GROUP), None)
        scales[i] = s
        zeros_[i] = z
        sfull = np.repeat(s, GROUP)
        zfull = np.repeat(z, GROUP)
        q = np.clip(np.round(row / sfull + zfull), 0, 15)
        qint[i] = q.astype(np.uint8)
        qv = (q - zfull) * sfull
        err = (row - qv) / Hinv[i, i]
        if i + 1 < inn:
            W[i + 1:, :] -= Hinv[i, i + 1:][:, None] * err[None, :]
    if act_order:
        inv = np.empty(inn, dtype=np.int64)
        inv[perm] = np.arange(inn)
        qint = qint[inv]
        scales = scales[inv]
        zeros_ = zeros_[inv]
    return qint, scales, zeros_, damp


def pack_q(qint):
    rows, cols = qint.shape
    q = qint.reshape(rows, cols // GROUP, GROUP)
    return ((q[:, :, 0::2] << 4) | q[:, :, 1::2]).astype(np.uint8)



def stage_key(name):
    """The stage folded graph names the fused attention in-proj tensors
    Transpose_output_0_folded where the first graph has
    Transpose_1_output_0_folded; same weights, captured under both names."""
    return name.replace('Transpose_1_output_0_folded', 'Transpose_output_0_folded')


def layer_err(dW, H, case):
    """tr(dW H dW^T) for case B (out,in); tr(dW^T H dW) for case A (in,out).
    Both equal sum(dW * (dW @ H)) / sum(dW * (H @ dW)) respectively."""
    if case == 'B':
        return float(np.sum(dW * (dW @ H)))
    return float(np.sum(dW * (H @ dW)))


def main_quant_gpt_gptq():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--old-pack', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--alpha', type=float, default=1.0)
    ap.add_argument('--act-order', action='store_true')
    ap.add_argument('--damp', type=float, default=0.01)
    ap.add_argument('--h-first', default=None,
                    help='alternate H_gpt_first.npz (default: work/ptqplus/)')
    ap.add_argument('--h-stage', default=None,
                    help='alternate H_gpt_stage.npz, e.g. a self-calibrated '
                         'capture from the quantized model')
    args = ap.parse_args()

    W = os.path.join(args.data_root, 'work')
    t0 = time.time()
    m = onnx.load(os.path.join(W, 'folded', 't2s_first_stage_decoder_fp32.onnx'))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    del m
    targets = json.load(open(os.path.join(W, 'ptqplus', 'targets_gpt_first.json')))
    info = targets['info']
    Hf = np.load(args.h_first or os.path.join(W, 'ptqplus', 'H_gpt_first.npz'))
    Hs = np.load(args.h_stage or os.path.join(W, 'ptqplus', 'H_gpt_stage.npz'))
    old = np.load(args.old_pack)

    store = {}
    err_stage = err_first = 0.0
    stats = {'A': 0, 'B': 0}
    for name in sorted(info):
        case = info[name]['case']
        w = inits[name]
        H = Hf[name] + args.alpha * Hs[stage_key(name)]
        if case == 'B':
            qint, s, z, damp = gptq_caseB(w, H, args.damp, args.act_order)
        else:
            qint, s, z, damp = gptq_caseA(w, H, args.damp, args.act_order)
        stats[case] += 1
        store[name] = pack_q(qint)
        store[name + '@scale'] = s.astype(np.float32)
        store[name + '@zero'] = z.astype(np.uint8)
        rec = dequant_w4(store[name], store[name + '@scale'], store[name + '@zero'],
                         list(w.shape)).astype(np.float64)
        dW = w.astype(np.float64) - rec
        err_stage += layer_err(dW, Hs[stage_key(name)], case)
        err_first += layer_err(dW, Hf[name], case)
        print(f'{name} case {case} damp {damp:.4g} {time.time()-t0:.0f}s', flush=True)
    # everything not GPTQ-quantized is copied verbatim from the old pack
    copied = 0
    for k in old.keys():
        if k not in store:
            store[k] = old[k]
            copied += 1
    assert set(store.keys()) == set(old.keys()), 'key set differs from old pack'
    np.savez(args.out, **store)
    print(f'GPTQ_SHARED_DONE out={args.out} bytes={os.path.getsize(args.out)} '
          f'copied_entries={copied} cases={stats} alpha={args.alpha} '
          f'act_order={args.act_order} damp={args.damp}')
    print(f'proxy layer-output err: stage-H {err_stage:.6g} first-H {err_first:.6g} '
          f'({time.time()-t0:.0f}s total)')




# ====================================================================
# capture-hessians  (from work/capture_hessians.py (data root))
# ====================================================================
# The original reads its calibration inputs and manifest from
# the data root hardcoded in _capture_init (BASE); the init
# runs lazily, only when this subcommand is invoked.
def _capture_init():
    global BASE, W, OUT, GRAPHS, EOS, MAX_GEN, man, zc, REFS69
    BASE = os.path.expanduser('~/workspace/openamika-rebuild/tts-engine')
    W = f'{BASE}/work'
    OUT = f'{W}/ptqplus'
    os.makedirs(OUT, exist_ok=True)
    GROUP = 64
    EOS = 1024
    MAX_GEN = 100  # calibration cap (eval trajectories are <=73 steps); was 400 in greedy.py

    GRAPHS = {'gpt_encoder': 't2s_encoder_fp32.onnx',
               'gpt_first': 't2s_first_stage_decoder_fp32.onnx',
               'gpt_stage': 't2s_stage_decoder_fp32.onnx'}

    man = json.load(open(f'{BASE}/wo-packs/manifest.json'))
    zc = np.load(f'{W}/calib_inputs.npz')
    REFS69 = sorted({k[:-len('_ref_seq')] for k in zc.keys() if k.endswith('_ref_seq')})
    print('calib refs:', len(REFS69), flush=True)


def sess(p):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 4
    return ort.InferenceSession(p, sess_options=so, providers=['CPUExecutionProvider'])

def target_info(tag):
    """name -> dict(op, act, case) for W4 targets with a MatMul/Gemm consumer;
    case 'A': stored (in,out), Y = X@W (MatMul) -> GPTQ along axis 0.
    case 'B': Gemm transB=1, stored (out,in), Y = X@W^T -> GPTQ along axis 1.
    Targets without such a consumer go to the rtn list."""
    m = onnx.load(f'{W}/folded/{GRAPHS[tag]}')
    entries = {e['name']: e for e in man[tag]['w4']['manifest']}
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
    info, rtn = {}, []
    for name, e in entries.items():
        if not e['scheme'].startswith('w4'):
            continue
        cons = []
        for n in m.graph.node:
            if name in n.input:
                idx = list(n.input).index(name)
                if n.op_type in ('MatMul', 'Gemm') and idx == 1:
                    cons.append(n)
        if not cons:
            rtn.append(name)
            continue
        n = cons[0]
        if n.op_type == 'Gemm':
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            assert attrs.get('transB', 0) == 1, f'Gemm without transB=1: {n.name}'
            case = 'B'
        else:
            case = 'A'
        info[name] = {'op': n.op_type, 'node': n.name, 'act': n.input[0],
                      'case': case, 'shape': list(inits[name].shape)}
    return m, info, rtn

def instrument(m, act_names, path):
    g = m.graph
    have = {o.name for o in g.output}
    for a in act_names:
        if a not in have:
            g.output.add().name = a
    onnx.save(m, path)
    return path

class Accum:
    """Hessian accumulator with per-weight row buffering: rows are buffered
    and flushed with a single BLAS GEMM per 128 rows (per-step outer-product
    updates of the 2048x2048 fc2 Hessians were the bottleneck)."""
    FLUSH = 128
    def __init__(self, info):
        self.info = info
        self.act2names = {}
        for name, d in info.items():
            self.act2names.setdefault(d['act'], []).append(name)
        self.H = {}
        self.n = {}
        self.buf = {}
        for name, d in info.items():
            wshape = d['shape']
            in_dim = wshape[0] if d['case'] == 'A' else wshape[1]
            self.H[name] = np.zeros((in_dim, in_dim), dtype=np.float64)
            self.n[name] = 0
            self.buf[name] = []
    def _flush(self, name):
        if not self.buf[name]:
            return
        rows = np.concatenate(self.buf[name], axis=0)
        self.buf[name] = []
        self.H[name] += rows.T @ rows
    def feed(self, out_by_name):
        for act, names in self.act2names.items():
            t = out_by_name[act]
            for name in names:
                d = self.info[name]
                in_dim = d['shape'][0] if d['case'] == 'A' else d['shape'][1]
                rows = np.asarray(t, dtype=np.float64).reshape(-1, in_dim)
                self.buf[name].append(rows)
                self.n[name] += rows.shape[0]
                if sum(b.shape[0] for b in self.buf[name]) >= self.FLUSH:
                    self._flush(name)
    def save(self, tag):
        for name in self.H:
            self._flush(name)
        store = {}
        for name in self.H:
            store[name] = self.H[name]
            store[name + '@rows'] = np.array(self.n[name])
        np.savez(f'{OUT}/H_{tag}.npz', **store)
        print('saved', f'{OUT}/H_{tag}.npz', 'rows sample:', dict(list(self.n.items())[:3]), flush=True)

def enc_inputs(ref, textkey):
    return {'ref_seq': zc[f'{ref}_ref_seq'], 'text_seq': zc[f'{textkey}_text_seq'],
            'ref_bert': zc[f'{ref}_ref_bert'], 'text_bert': zc[f'{textkey}_text_bert'],
            'ssl_content': zc[f'{ref}_ssl_content']}

def run_encoder(tag):
    m, info, rtn = target_info(tag)
    json.dump({'info': info, 'rtn': rtn}, open(f'{OUT}/targets_{tag}.json', 'w'), indent=1)
    print(tag, 'gptq targets:', len(info), 'rtn:', rtn, flush=True)
    p = instrument(m, sorted({d['act'] for d in info.values()}), f'{OUT}/instr_{tag}.onnx')
    s = sess(p)
    out_names = [o.name for o in s.get_outputs()]
    acc = Accum(info)
    t0 = time.time()
    for ref in REFS69:
        for tk in ['s0', 's1', 's2']:
            o = s.run(out_names, enc_inputs(ref, tk))
            acc.feed(dict(zip(out_names, o)))
        print('enc pair done', ref, f'{time.time()-t0:.0f}s', flush=True)
    acc.save(tag)

def run_first(tag):
    m, info, rtn = target_info(tag)
    json.dump({'info': info, 'rtn': rtn}, open(f'{OUT}/targets_{tag}.json', 'w'), indent=1)
    print(tag, 'gptq targets:', len(info), 'rtn:', rtn, flush=True)
    enc_s = sess(f'{W}/folded/{GRAPHS["gpt_encoder"]}')
    p = instrument(m, sorted({d['act'] for d in info.values()}), f'{OUT}/instr_{tag}.onnx')
    s = sess(p)
    out_names = [o.name for o in s.get_outputs()]
    acc = Accum(info)
    t0 = time.time()
    for ref in REFS69:
        for tk in ['s0', 's1', 's2']:
            x, prompts = enc_s.run(None, enc_inputs(ref, tk))
            o = s.run(out_names, {'x': x, 'prompts': prompts})
            acc.feed(dict(zip(out_names, o)))
        print('first pair done', ref, f'{time.time()-t0:.0f}s', flush=True)
    acc.save(tag)

def run_stage(tag):
    m, info, rtn = target_info(tag)
    json.dump({'info': info, 'rtn': rtn}, open(f'{OUT}/targets_{tag}.json', 'w'), indent=1)
    print(tag, 'gptq targets:', len(info), 'rtn:', rtn, flush=True)
    enc_s = sess(f'{W}/folded/{GRAPHS["gpt_encoder"]}')
    first_s = sess(f'{W}/folded/{GRAPHS["gpt_first"]}')
    std_names = [o.name for o in m.graph.output]
    p = instrument(m, sorted({d['act'] for d in info.values()}), f'{OUT}/instr_{tag}.onnx')
    s = sess(p)
    in_names = [i.name for i in s.get_inputs()]
    acc = Accum(info)

    def initial_state(ref, tk):
        x, prompts = enc_s.run(None, enc_inputs(ref, tk))
        names = [o.name for o in first_s.get_outputs()]
        d = dict(zip(names, first_s.run(None, {'x': x, 'prompts': prompts})))
        return d['y'].copy(), d['y_emb'], [d[n] for n in names[2:]], len(prompts[0])

    def rollout(ref, tk):
        y, y_emb, kv, plen = initial_state(ref, tk)
        gen = [int(y[0, plen])]
        while gen[-1] != EOS and len(gen) < MAX_GEN:
            feed = {n: v for n, v in zip(in_names, [y, y_emb, *kv])}
            o = s.run(None, feed)
            ob = dict(zip([oo.name for oo in s.get_outputs()], o))
            acc.feed(ob)
            std = [ob[n] for n in std_names]
            logits = std[-1].reshape(-1, 1025)[-1]
            y, y_emb, kv = std[0], std[1], list(std[3:-1])
            nxt = int(np.argmax(logits))
            y[0, -1] = nxt
            gen.append(nxt)
        return gen

    pairs = [(ref, 's0') for ref in REFS69]
    for ref in ['neutral1', 'caring1']:
        pairs += [(ref, 's1'), (ref, 's2')]
    for ref in ['neutral1', 'happy1', 'sad1', 'shy1', 'angry3']:
        for letter in ['e', 'x']:
            pairs.append((ref, f'w_{letter}'))
    for ref in ['angry4', 'happy4', 'fear4']:
        pairs.append((ref, 'fat'))
    print('stage rollouts:', len(pairs), 'MAX_GEN', MAX_GEN, flush=True)
    t0 = time.time()
    traj = {}
    for i, (ref, tk) in enumerate(pairs):
        gen = rollout(ref, tk)
        if (ref, tk) in [('neutral1', 's0'), ('neutral1', 's1'), ('neutral1', 's2'),
                         ('caring1', 's0'), ('caring1', 's1'), ('caring1', 's2')]:
            traj[f'{ref}_{tk[-1]}'] = gen
        if i % 5 == 0:
            print('rollout', i, ref, tk, 'gen', len(gen), f'{time.time()-t0:.0f}s', flush=True)
    tm = json.load(open(f'{W}/token_metrics.json'))['fp32_gen']
    ok = all(traj[k] == tm[k] for k in tm)
    print('TRAJECTORY_MATCH_VS_FP32FULL:', ok, flush=True)
    if not ok:
        for k in tm:
            if traj[k] != tm[k]:
                print('mismatch', k, 'mine', len(traj[k]), 'ref', len(tm[k]),
                      'first diff', next((j for j, (a, b) in enumerate(zip(traj[k], tm[k])) if a != b), None), flush=True)
    acc.save(tag)



def main_capture_hessians():
    _capture_init()
    tag = sys.argv[1]
    {'gpt_encoder': run_encoder, 'gpt_first': run_first, 'gpt_stage': run_stage}[tag](tag)
    print('CAPTURE_DONE', tag)


# ====================================================================
# quant-vits-allw4 + vits pack library  (from vits_w4_pack.py)
# ====================================================================
# Also the library that vits_w4_hybrid.py imports its
# pack/dequant functions from.
"""SoVITS vits W4 weight-only pack, same scheme as the GPT packs (quant_wo.py):
group-64 asymmetric along the input axis, nibble-packed; tensors whose flattened
input axis is not divisible by 64 fall back to W8 per-channel symmetric (annotated
in the manifest); 1D tensors stay fp32-residual.

Difference vs the GPT tool: the GPT tool only packs 2D tensors. vits weights are
mostly 3D conv weights, so each tensor is viewed as (shape[0], -1) -- output
channels x flattened input axis -- and grouped along that axis. For 2D tensors
this is exactly the GPT format (bit-identical layout).
Also bakes dequantized measurement graphs: variant A (all W4) always;
B (enc_p from the stage-1 W8 pack, rest W4) and C (enc_p fp32, rest W4) are
only baked/evaluated if the caller passes --bake-bc (gated on A's correlation).

Note: the shipped vits pack is the hybrid (vits_w4_hybrid.py); this
all-W4 variant A pack is a measurement artifact of the chain.
"""



# --- identical math to quant_wo.py (do not change) ---


def vits_pack_w8(w2):
    flat = w2
    scale = np.max(np.abs(flat), axis=1) / 127.0
    scale = np.where(scale == 0, 1.0, scale)
    q = np.round(flat / scale[:, None]).clip(-127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def vits_dequant_w8(q, scale, shape):
    return (q.astype(np.float32) * scale[:, None]).reshape(shape)


def vits_pack_w4(w2):
    rows, cols = w2.shape
    wg = w2.reshape(rows, cols // GROUP, GROUP)
    mn = wg.min(axis=2)
    mx = wg.max(axis=2)
    scale = np.where(mx > mn, (mx - mn) / 15.0, 1.0).astype(np.float32)
    zero = np.round(-mn / scale).clip(0, 15).astype(np.uint8)
    q = np.round(wg / scale[:, :, None] + zero[:, :, None].astype(np.float32)).clip(0, 15).astype(np.uint8)
    packed = (q[:, :, 0::2] << 4) | q[:, :, 1::2]
    return packed, scale, zero


def vits_dequant_w4(packed, scale, zero, shape2):
    rows, cols = shape2
    q = np.empty((rows, cols // GROUP, GROUP), dtype=np.uint8)
    q[:, :, 0::2] = packed >> 4
    q[:, :, 1::2] = packed & 0xF
    return ((q.astype(np.float32) - zero[:, :, None].astype(np.float32)) * scale[:, :, None])


# --- calibrated variants (vits-only; the functions above stay byte-identical
# to quant_wo.py for the GPT packs). Same stored format -- packed nibbles /
# int8 codes, fp32 scales, uint8 zeros -- only the chosen scale (and hence
# codes) changes: per row (W8) or per group (W4), search a small grid of
# range-shrink factors and keep the one with the lowest dequant MSE instead
# of the outlier-driven min/max range. ---

CAL_FACTORS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6)


def vits_pack_w8_cal(w2):
    mx = np.max(np.abs(w2), axis=1)
    best_q = np.zeros(w2.shape, dtype=np.int8)
    best_s = np.where(mx == 0, 1.0, mx / 127.0).astype(np.float32)
    best_err = np.full(w2.shape[0], np.inf)
    for f in CAL_FACTORS:
        s = np.where(mx * f == 0, 1.0, mx * f / 127.0)
        q = np.round(w2 / s[:, None]).clip(-127, 127)
        err = np.sum((q * s[:, None] - w2) ** 2, axis=1)
        take = err < best_err
        if np.any(take):
            best_q[take] = q[take].astype(np.int8)
            best_s[take] = s[take].astype(np.float32)
            best_err[take] = err[take]
    return best_q, best_s


def vits_pack_w4_cal(w2):
    rows, cols = w2.shape
    wg = w2.reshape(rows, cols // GROUP, GROUP)
    mn = wg.min(axis=2)
    mx = wg.max(axis=2)
    rng = mx - mn
    best_q = np.zeros(wg.shape, dtype=np.uint8)
    best_s = np.where(rng > 0, rng / 15.0, 1.0).astype(np.float32)
    best_z = np.round(-mn / best_s).clip(0, 15).astype(np.uint8)
    best_err = np.full(mn.shape, np.inf)
    for f in CAL_FACTORS:
        s = np.where(rng > 0, rng * f / 15.0, 1.0)
        z = np.round(-mn / s).clip(0, 15)
        q = np.round(wg / s[:, :, None] + z[:, :, None]).clip(0, 15)
        err = np.sum(((q - z[:, :, None]) * s[:, :, None] - wg) ** 2, axis=2)
        take = err < best_err
        if np.any(take):
            best_q[take] = q[take].astype(np.uint8)
            best_s[take] = s[take].astype(np.float32)
            best_z[take] = z[take].astype(np.uint8)
            best_err[take] = err[take]
    packed = (best_q[:, :, 0::2] << 4) | best_q[:, :, 1::2]
    return packed, best_s, best_z


def module_of(name):
    if '.enc_p.' in name or '/enc_p/' in name:
        return 'enc_p'
    if '.flow.' in name or '/flow/' in name:
        return 'flow'
    if '.dec.' in name or '/dec/' in name:
        return 'dec'
    return 'other'


def main_quant_vits_allw4():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='folded vits graph (vits_wnfold.onnx)')
    ap.add_argument('--packs', required=True, help='output dir for the .npz pack + manifest_vits_w4.json')
    ap.add_argument('--bake-out', required=True, help='output path of the baked variant A graph')
    ap.add_argument('--bake-bc', action='store_true', help='also bake variants B and C (needs --wo-manifest)')
    ap.add_argument('--wo-manifest', default=None, help='manifest.json with a sovits_vits w8 section (for --bake-bc)')
    ap.add_argument('--variants-dir', default=None, help='output dir for variant B/C graphs (default: alongside --bake-out)')
    args = ap.parse_args()
    src = args.src
    os.makedirs(args.packs, exist_ok=True)

    m = onnx.load(src)
    weights, residuals = {}, {}
    for t in m.graph.initializer:
        arr = numpy_helper.to_array(t)
        if arr.dtype == np.float32 and arr.ndim >= 2:
            weights[t.name] = arr
        elif arr.dtype == np.float32:
            residuals[t.name] = arr

    store, manifest = {}, []
    restored_w4 = {}
    pack_stats = {}
    for name, w in weights.items():
        w2 = w.reshape(w.shape[0], -1)
        if w2.shape[1] % GROUP == 0:
            packed, scale, zero = vits_pack_w4(w2)
            store[name] = packed
            store[name + '@scale'] = scale
            store[name + '@zero'] = zero
            rec2 = vits_dequant_w4(packed, scale, zero, w2.shape)
            scheme = 'w4-group64-asymmetric' if w.ndim == 2 else 'w4-group64-asymmetric-flat'
        else:
            q, scale = vits_pack_w8(w2)
            store[name] = q
            store[name + '@scale'] = scale
            rec2 = vits_dequant_w8(q, scale, w2.shape)
            scheme = 'w8-fallback (shape not W4-packable)'
        rec = rec2.reshape(w.shape)
        restored_w4[name] = rec
        err = float(np.max(np.abs(rec - w)))
        mod = module_of(name)
        st = pack_stats.setdefault(mod, {'tensors': 0, 'max_err': 0.0})
        st['tensors'] += 1
        st['max_err'] = max(st['max_err'], err)
        manifest.append({'name': name, 'shape': list(w.shape), 'scheme': scheme,
                         'module': mod, 'restore_max_err': err})
    for name, w in residuals.items():
        store[name] = w
        manifest.append({'name': name, 'shape': list(w.shape), 'scheme': 'fp32-residual',
                         'module': module_of(name), 'restore_max_err': 0.0})

    pack_file = os.path.join(args.packs, 'sovits_vits_w4.npz')
    np.savez(pack_file, **store)
    pack_bytes = os.path.getsize(pack_file)
    global_max = max(e['restore_max_err'] for e in manifest)
    info = {'pack_file': pack_file, 'pack_bytes': pack_bytes,
            'max_restore_err': global_max,
            'tensors_packed': len(weights), 'tensors_residual': len(residuals),
            'per_module_max_err': pack_stats, 'manifest': manifest}
    man = {'sovits_vits': {'w4': info}}
    json.dump(man, open(os.path.join(args.packs, 'manifest_vits_w4.json'), 'w'), indent=1)
    print('PACK', pack_file, pack_bytes, 'global max restore err', global_max)
    for mod, st in sorted(pack_stats.items()):
        print(' module', mod, st)

    # --- independent restore check: reload npz + manifest only ---
    store2 = np.load(pack_file)
    worst, worst_name = 0.0, None
    for e in manifest:
        name = e['name']
        if e['scheme'] == 'fp32-residual':
            rec = store2[name]
            srcw = residuals[name]
        else:
            srcw = weights[name]
            w2shape = (srcw.shape[0], srcw.size // srcw.shape[0])
            if e['scheme'].startswith('w4'):
                rec = vits_dequant_w4(store2[name], store2[name + '@scale'], store2[name + '@zero'], w2shape).reshape(srcw.shape)
            else:
                rec = vits_dequant_w8(store2[name], store2[name + '@scale'], srcw.shape)
        err = float(np.max(np.abs(rec - srcw)))
        if err > worst:
            worst, worst_name = err, name
    print('CHECK independent restore: global max err', worst, 'worst tensor', worst_name)
    assert abs(worst - global_max) < 1e-12, 'restore check disagrees with pack-time errors'

    def bake(restored, out_path):
        mm = onnx.load(src)
        repl = 0
        for t in mm.graph.initializer:
            if t.name in restored:
                t.CopyFrom(numpy_helper.from_array(restored[t.name], name=t.name))
                repl += 1
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        onnx.save(mm, out_path)
        print('BAKE', out_path, 'replaced', repl)
        return out_path

    bake(restored_w4, args.bake_out)

    if args.bake_bc:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        man1 = json.load(open(args.wo_manifest))
        w8_restored = restore(man1['sovits_vits']['w8']['pack_file'],
                                         man1['sovits_vits']['w8']['manifest'])
        vdir = args.variants_dir or os.path.dirname(args.bake_out)
        os.makedirs(vdir, exist_ok=True)
        rb = dict(restored_w4)
        for name in rb:
            if module_of(name) == 'enc_p' and name in w8_restored:
                rb[name] = w8_restored[name]
        bake(rb, os.path.join(vdir, 'vits_w4_encpw8.onnx'))
        rc = dict(restored_w4)
        for name in rc:
            if module_of(name) == 'enc_p':
                rc[name] = weights[name]
        bake(rc, os.path.join(vdir, 'vits_w4_encpfp32.onnx'))
    print('PACK_DONE')




# ====================================================================
# vits GPTQ library  (from vits_gptq.py)
# ====================================================================
"""GPTQ-style sequential error compensation for the vits W4 pack format.

Quantizes a (rows, cols) weight matrix into the exact pack_w4 layout
(group-64 asymmetric: per-(row, group) fp32 scale + uint8 zero, nibble
codes) while propagating each column's quantization error into the
not-yet-quantized columns, weighted by the calibration Hessian
H = E[patches patches^T] of the layer's inputs (see
vits_cal_capture.py). Group scales are RTN min/max of the compensated
weights at the moment the group is reached (same policy as GPTQ group
quantization).

Measured on the reference voice (2026-11-30, gate feed calibration):
applied to the dec resblocks of the hybrid pack, one round takes vits
packed corr 0.959881 -> 0.963186 at identical pack size; recapturing
the calibration on the round-1 baked graph and repeating (round 2)
reaches 0.963919. A third round goes back down (0.963092), so two
rounds is the recipe. Two exclusions are measured, not taste: the
dec_io pair (conv_pre, cond) collapses the score (their calibration
Grams are rank-deficient: n=150 and n=1 samples for 1344/1024
columns), and flow is left alone (its RTN error partially cancels
front-end error; every precision change to flow measured so far, in
either direction, made the gate worse).
"""



def _rtn_group_params(block):
    """block: (rows, group) -> (scale, zero) per row, pack_w4 policy."""
    mn = block.min(axis=1)
    mx = block.max(axis=1)
    scale = np.where(mx > mn, (mx - mn) / 15.0, 1.0)
    zero = np.round(-mn / scale).clip(0, 15)
    return scale, zero


def gptq_pack_w4(w2, H, damp_frac=0.01, blocksize=128):
    from scipy import linalg as sla
    """Returns (packed_uint8 (rows, cols/2), scale f32 (rows, ngroups),
    zero uint8 (rows, ngroups), dequantized (rows, cols) f32)."""
    rows, cols = w2.shape
    assert cols % GROUP == 0
    W = w2.astype(np.float64).copy()
    H = H.astype(np.float64).copy()
    diag = np.diag(H).copy()
    dead = diag == 0
    H[dead, :] = 0.0
    H[:, dead] = 0.0
    H[dead, dead] = 1.0
    damp = damp_frac * float(np.mean(np.diag(H)))
    if damp <= 0:
        damp = 1e-8
    H[np.diag_indices(cols)] += damp
    # U = upper Cholesky factor of H^{-1}: Hinv = U^T U
    Hinv = sla.cho_solve(sla.cho_factor(H), np.eye(cols))
    Hinv = 0.5 * (Hinv + Hinv.T)
    U = np.linalg.cholesky(Hinv).T  # upper triangular

    Q = np.zeros((rows, cols), dtype=np.uint8)
    scales = np.zeros((rows, cols // GROUP), dtype=np.float64)
    zeros = np.zeros((rows, cols // GROUP), dtype=np.float64)
    Wq = np.zeros((rows, cols), dtype=np.float64)

    for b0 in range(0, cols, blocksize):
        b1 = min(b0 + blocksize, cols)
        Bc = b1 - b0
        Err = np.zeros((rows, Bc), dtype=np.float64)
        for j in range(Bc):
            col = b0 + j
            if col % GROUP == 0:
                g = col // GROUP
                s, z = _rtn_group_params(W[:, col:col + GROUP])
                scales[:, g] = s
                zeros[:, g] = z
            g = col // GROUP
            s = scales[:, g]
            z = zeros[:, g]
            w = W[:, col]
            q = np.round(w / s + z).clip(0, 15)
            qv = (q - z) * s
            Q[:, col] = q.astype(np.uint8)
            Wq[:, col] = qv
            err = (w - qv) / U[col, col]
            Err[:, j] = err
            if j + 1 < Bc:
                W[:, col + 1:b1] -= err[:, None] * U[col, col + 1:b1][None, :]
        if b1 < cols:
            W[:, b1:] -= Err @ U[b0:b1, b1:]
    packed = ((Q[:, 0::2] << 4) | Q[:, 1::2]).astype(np.uint8)
    packed = packed.reshape(rows, cols // GROUP, GROUP // 2)
    return (packed, scales.astype(np.float32),
            zeros.astype(np.uint8), Wq.astype(np.float32))


# ====================================================================
# quant-vits  (from vits_w4_hybrid.py)
# ====================================================================
# Produces the shipped vits pack.
"""Hybrid pack builder. Base map (variant E): enc_p and the quantizer
codebook at W8 per-channel, everything else exactly as the W4 pack
(group-64 asymmetric, W8 fallback for non-divisible shapes, fp32
residuals). The shipped chain (quantize_w4.py) passes
--raise dec=w8 --raise flow=w8 on top of the base map, so every packed
tensor ships at W8; that map measures vits packed corr 0.968016 against
0.959881 for the base map (2026-11-29 sensitivity pass; the resblocks
alone account for most of the gain, flow/upsample raises interact
non-additively, and MSE clip-search calibration --calibrate measured
harmful in dec and inert in enc_p, so it is not used).
Emits a real pack + manifest (same formats as the other packs) and a baked
measurement graph."""




def gptq_for(name, w2, H, damp):
    """GPTQ-pack one tensor; H may be a stack of per-group Grams."""
    if H.ndim == 3:
        rows_per = w2.shape[0] // H.shape[0]
        ps, ss, zs, rs = [], [], [], []
        for gi in range(H.shape[0]):
            sl = slice(gi * rows_per, (gi + 1) * rows_per)
            p, s, z, r = gptq_pack_w4(w2[sl], H[gi], damp_frac=damp)
            ps.append(p); ss.append(s); zs.append(z); rs.append(r)
        return (np.concatenate(ps, 0), np.concatenate(ss, 0),
                np.concatenate(zs, 0), np.concatenate(rs, 0))
    return gptq_pack_w4(w2, H, damp_frac=damp)

GROUPS = ('encp', 'codebook', 'flow', 'dec', 'dec_res', 'dec_ups', 'dec_io', 'other', 'all')


def group_of(name):
    if 'quantizer' in name:
        return 'codebook'
    mod = module_of(name)
    if mod == 'enc_p':
        return 'encp'
    if mod == 'flow':
        return 'flow'
    if mod == 'dec':
        if '/dec/resblocks' in name or '.dec.resblocks' in name:
            return 'dec_res'
        if re.search(r'/dec/Mul(_\d+)?_output_0_wnfold$', name):
            return 'dec_ups'
        return 'dec_io'
    return 'other'


def main_quant_vits():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='folded vits graph (vits_wnfold.onnx)')
    ap.add_argument('--packs', required=True, help='output dir for the .npz pack + manifest_vits_w4hybrid.json')
    ap.add_argument('--bake-out', default=None, help='output path of the baked hybrid (E) graph')
    ap.add_argument('--no-bake', action='store_true', help='skip the baked graph (pack + manifest only)')
    ap.add_argument('--raise', dest='raises', action='append', default=[],
                    metavar='GROUP=SCHEME',
                    help='precision override on top of the E map; GROUP in {%s} '
                         '(dec covers dec_res/dec_ups/dec_io), SCHEME in {w8, fp32}; repeatable'
                         % ','.join(GROUPS))
    ap.add_argument('--calibrate', nargs='?', const='all', default=None,
                    metavar='GROUPS',
                    help='MSE clip-searched scales (same stored format); bare flag = all '
                         'groups, or a comma list of groups to limit it to')
    ap.add_argument('--gptq', default=None, metavar='GROUPS',
                    help='comma list of groups whose W4 tensors are packed with GPTQ '
                         'error compensation instead of RTN (needs --gptq-cal); '
                         'measured good on dec_res, measured harmful on dec_io/flow')
    ap.add_argument('--gptq-cal', default=None, metavar='FILE',
                    help='calibration Grams from vits_cal_capture.py')
    ap.add_argument('--gptq-damp', type=float, default=0.01,
                    help='GPTQ Hessian damping fraction (default 0.01)')
    args = ap.parse_args()
    gptq_groups = set(args.gptq.split(',')) if args.gptq else set()
    gptq_cal = None
    if gptq_groups:
        if not args.gptq_cal:
            ap.error('--gptq needs --gptq-cal')
        gptq_cal = np.load(args.gptq_cal)
    if not args.no_bake and not args.bake_out:
        ap.error('--bake-out is required unless --no-bake')
    raises = {}
    for r in args.raises:
        gname, _, scheme = r.partition('=')
        if gname not in GROUPS or scheme not in ('w8', 'fp32'):
            ap.error(f'bad --raise {r!r} (group in {GROUPS}, scheme in w8/fp32)')
        raises[gname] = scheme
    os.makedirs(args.packs, exist_ok=True)

    m = onnx.load(args.src)
    weights, residuals = {}, {}
    for t in m.graph.initializer:
        arr = numpy_helper.to_array(t)
        if arr.dtype == np.float32 and arr.ndim >= 2:
            weights[t.name] = arr
        elif arr.dtype == np.float32:
            residuals[t.name] = arr

    cal_groups = None
    if args.calibrate is not None:
        cal_groups = set(GROUPS) if args.calibrate == 'all' else set(args.calibrate.split(','))
        bad = cal_groups - set(GROUPS)
        if bad:
            ap.error(f'--calibrate groups {sorted(bad)} not in {GROUPS}')

    def calibrated(grp):
        return cal_groups is not None and (grp in cal_groups
                                           or (grp.startswith('dec') and 'dec' in cal_groups))

    def do_w8(name, w, w2, scheme, grp):
        q, scale = (vits_pack_w8_cal if calibrated(grp) else vits_pack_w8)(w2)
        store[name] = q
        store[name + '@scale'] = scale
        return vits_dequant_w8(q, scale, w.shape), scheme

    store, manifest, restored = {}, [], {}
    for name, w in weights.items():
        mod = module_of(name)
        grp = group_of(name)
        is_codebook = grp == 'codebook'
        w2 = w.reshape(w.shape[0], -1)
        override = raises.get(grp) or (raises.get('dec') if grp.startswith('dec') else None) \
            or raises.get('all')
        if override == 'fp32':
            restored[name] = w
            manifest.append({'name': name, 'shape': list(w.shape), 'scheme': 'fp32-residual',
                             'module': mod, 'restore_max_err': 0.0})
            continue
        if override == 'w8':
            rec, scheme = do_w8(name, w, w2, 'w8-per-channel-symmetric', grp)
        elif mod == 'enc_p' or is_codebook:
            rec, scheme = do_w8(name, w, w2, 'w8-per-channel-symmetric', grp)
        elif w2.shape[1] % GROUP == 0:
            if gptq_cal is not None and grp in gptq_groups and (name + '@H') in gptq_cal:
                packed, scale, zero, rec2 = gptq_for(name, w2, gptq_cal[name + '@H'],
                                                     args.gptq_damp)
                store[name] = packed
                store[name + '@scale'] = scale
                store[name + '@zero'] = zero
                rec = rec2.reshape(w.shape)
            else:
                packed, scale, zero = (vits_pack_w4_cal if calibrated(grp) else vits_pack_w4)(w2)
                store[name] = packed
                store[name + '@scale'] = scale
                store[name + '@zero'] = zero
                rec = vits_dequant_w4(packed, scale, zero, w2.shape).reshape(w.shape)
            scheme = 'w4-group64-asymmetric' if w.ndim == 2 else 'w4-group64-asymmetric-flat'
        else:
            rec, scheme = do_w8(name, w, w2, 'w8-fallback (shape not W4-packable)', grp)
        restored[name] = rec
        manifest.append({'name': name, 'shape': list(w.shape), 'scheme': scheme,
                         'module': mod, 'restore_max_err': float(np.max(np.abs(rec - w)))})
    for name, w in residuals.items():
        store[name] = w
        manifest.append({'name': name, 'shape': list(w.shape), 'scheme': 'fp32-residual',
                         'module': module_of(name), 'restore_max_err': 0.0})

    pack_file = os.path.join(args.packs, 'sovits_vits_w4hybrid.npz')
    np.savez(pack_file, **store)
    # Bare file name, not an absolute path: the engine resolves relative
    # pack paths against <root>/wo-packs/ (see quant_wo.py).
    info = {'pack_file': os.path.basename(pack_file), 'pack_bytes': os.path.getsize(pack_file),
            'max_restore_err': max(e['restore_max_err'] for e in manifest),
            'tensors_packed': len(weights), 'tensors_residual': len(residuals),
            'variant': {'raises': raises, 'calibrate': args.calibrate,
                        'gptq': sorted(gptq_groups) or None,
                        'gptq_damp': args.gptq_damp if gptq_groups else None},
            'manifest': manifest}
    json.dump({'sovits_vits': {'w4hybrid': info}},
              open(os.path.join(args.packs, 'manifest_vits_w4hybrid.json'), 'w'), indent=1)
    print('PACK', pack_file, info['pack_bytes'], 'max restore err', info['max_restore_err'])

    if args.no_bake:
        print('HYBRID_DONE (no bake)')
        return
    mm = onnx.load(args.src)
    repl = 0
    for t in mm.graph.initializer:
        if t.name in restored:
            t.CopyFrom(numpy_helper.from_array(restored[t.name], name=t.name))
            repl += 1
    os.makedirs(os.path.dirname(args.bake_out), exist_ok=True)
    onnx.save(mm, args.bake_out)
    print('BAKE', args.bake_out, 'replaced', repl)
    print('HYBRID_DONE')




# ====================================================================
# capture-vits-cal  (from vits_cal_capture.py)
# ====================================================================
"""Capture per-layer input Gram matrices for GPTQ vits packing.

Runs the folded vits graph (noise scale zeroed, same surgery as
make_noiseless_vits.py) on the vits_check gate feed
(work/memopt/vits_feed.npz) and, for every Conv/Gemm/MatMul weight that
the hybrid manifest packs as W4, accumulates H = X^T X over the layer's
im2col input patches. Output npz: <weight>@H (fp32; a stack of per-group
blocks for grouped convs), <weight>@n (patch count), <weight>@grouped.

The Grams are what vits_w4_hybrid.py --gptq consumes. One gate-feed
utterance is the whole calibration set: enough for the high-rate dec
resblocks (thousands of patches), statistically thin for low-rate
layers -- which is why GPTQ is only applied where it measures well
(see vits_gptq.py).
"""




def im2col_gram(x, node):
    """x: (1, C, T) fp32 -> (H, n) or ('grouped', group, patches)."""
    attrs = {a.name: a for a in node.attribute}

    def at(name, default):
        return list(attrs[name].ints) if name in attrs else default

    if 'kernel_shape' not in attrs or len(attrs['kernel_shape'].ints) != 1:
        return None
    k = list(attrs['kernel_shape'].ints)[0]
    stride = at('strides', [1])[0]
    pad = at('pads', [0, 0])
    dil = at('dilations', [1])[0]
    group = int(attrs['group'].i) if 'group' in attrs else 1
    xp = np.pad(x, ((0, 0), (0, 0), (pad[0], pad[1])))
    eff = dil * (k - 1) + 1
    n_out = (xp.shape[2] - eff) // stride + 1
    idx = (np.arange(n_out) * stride)[None, None, :] + (np.arange(k) * dil)[None, :, None]
    patches = xp[0][:, idx]  # (C, k, n_out)
    if group == 1:
        P = patches.reshape(-1, n_out).astype(np.float64)
        return P @ P.T, n_out
    return ('grouped', group, patches)


def main_capture_vits_cal():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='folded vits graph (vits_wnfold.onnx)')
    ap.add_argument('--manifest', required=True, help='manifest_vits_w4hybrid.json (defines the W4 set)')
    ap.add_argument('--feed', required=True, help='vits_feed.npz gate feed')
    ap.add_argument('--out', required=True, help='output cal.npz')
    args = ap.parse_args()

    import onnxruntime as ort


    man = json.load(open(args.manifest))['sovits_vits']['w4hybrid']['manifest']
    w4_names = {e['name'] for e in man if e['scheme'].startswith('w4')}

    m = onnx.load(args.src)
    patched = False
    for n in m.graph.node:
        if n.op_type == 'Constant' and NOISE_OUT in list(n.output):
            for attr in n.attribute:
                if attr.name == 'value':
                    t = numpy_helper.to_array(attr.t)
                    attr.t.CopyFrom(numpy_helper.from_array(np.zeros_like(t)))
                    patched = True
    if not patched:
        sys.exit(f'noise Constant ({NOISE_OUT}) not found in {args.src}')

    inits = {t.name: t for t in m.graph.initializer}
    targets = []
    for n in m.graph.node:
        if n.op_type in ('Conv', 'Gemm', 'MatMul') and len(n.input) >= 2 \
                and n.input[1] in inits and n.input[1] in w4_names:
            targets.append((n, n.input[1], n.input[0]))
    print('target layers:', len(targets))

    want = sorted({t[2] for t in targets})
    existing = {o.name for o in m.graph.output}
    for wname in want:
        if wname not in existing:
            m.graph.output.append(onnx.ValueInfoProto(name=wname))
    feed = np.load(args.feed)
    feed = {k: feed[k] for k in feed.files}
    sess = ort.InferenceSession(m.SerializeToString(), providers=['CPUExecutionProvider'])
    act = dict(zip(want, sess.run(want, feed)))
    print('activations captured')

    store, skipped = {}, []
    for node, wname, iname in targets:
        x = act[iname]
        if node.op_type == 'Conv':
            if x.ndim != 3:
                skipped.append((wname, f'conv input ndim {x.ndim}'))
                continue
            res = im2col_gram(x.astype(np.float32), node)
            if res is None:
                skipped.append((wname, 'non-1d kernel'))
                continue
            if isinstance(res[0], str):
                _, group, patches = res
                w = numpy_helper.to_array(inits[wname])
                per_in = patches.shape[0] // group
                Hs = []
                for g in range(group):
                    P = patches[g * per_in:(g + 1) * per_in].reshape(-1, patches.shape[2]).astype(np.float64)
                    Hs.append(P @ P.T)
                store[wname + '@H'] = np.stack(Hs).astype(np.float32)
                store[wname + '@n'] = np.array([patches.shape[2]])
                store[wname + '@grouped'] = np.array([group])
                continue
            H, n_out = res
        else:
            if x.ndim == 2:
                X = x.astype(np.float64)
            elif x.ndim == 3 and x.shape[0] == 1:
                X = x[0].T.astype(np.float64)
            else:
                skipped.append((wname, f'gemm input shape {x.shape}'))
                continue
            H = X.T @ X
            n_out = X.shape[0]
        store[wname + '@H'] = H.astype(np.float32)
        store[wname + '@n'] = np.array([n_out])
    np.savez(args.out, **store)
    print('skipped:', skipped)
    print('CAL_DONE', args.out)




# ====================================================================
# pack-gpt  (from make_packed_graphs.py)
# ====================================================================
"""Stage 3: rewrite the two GPT decoder graphs for packed-resident weights.

For each decoder graph (first stage / stage), every MatMul or Gemm whose
weight initializer comes from the W4 pack is replaced by a custom op
    v2pp::PackedMatMul(X, <name>__pk, <name>__sc[, <name>__ze][, bias])
and the weight initializer is dropped; packed bytes / scales / zeros become
graph inputs, fed at runtime from one shared pool (the two graphs' decoder
weights are byte-identical, so the pool dedupes them).

Modes (attribute `mode`):
  0 = MatMul layout, W4:  W stored (d_in, d_out), groups of 64 along d_out
  1 = Gemm transB=1, W4:  W stored (d_out, d_in), groups of 64 along d_in
  2 = MatMul layout, W8:  W stored (d_in, d_out), per-row (d_in) scales
  3 = Gemm transB=1, W8:  (not present in these graphs; kernel supports it)

All other pack entries (embedding Gather, fp32 residuals, biases, norms) are
dequantized with the stage-1 reference code and baked back into the graph as
fp32 initializers, so the output graph is self-contained apart from the
packed MatMul inputs. Non-pack initializers pass through untouched.

Inputs:  --folded DIR (graph templates) + --packs DIR (manifest.json, w4)
Outputs: --out DIR/<tpl> and --out DIR/<tpl>.json sidecars listing the
         packed inputs (name, tensor, scheme, rows, cols, mode).
"""



JOBS = [
    ("gpt_first", "t2s_first_stage_decoder_fp32.onnx"),
    ("gpt_stage", "t2s_stage_decoder_fp32.onnx"),
]


def main_pack_gpt():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folded', required=True, help='dir with the folded fp32 graph templates')
    ap.add_argument('--packs', required=True, help='dir with manifest.json + the .npz packs')
    ap.add_argument('--out', required=True, help='output dir for the packed graphs + sidecars')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    manifest = json.load(open(os.path.join(args.packs, "manifest.json")))
    for section, tpl in JOBS:
        info = manifest[section]["w4"]
        entries = {e["name"]: e for e in info["manifest"]}
        pack_path = info["pack_file"]
        if not os.path.isabs(pack_path):
            pack_path = os.path.join(args.packs, os.path.basename(pack_path))
        restored = restore(pack_path, info["manifest"])
        store = np.load(pack_path)

        model = onnx.load(os.path.join(args.folded, tpl))
        g = model.graph

        # Which pack tensors feed a MatMul/Gemm as weight (input[1])?
        rewrite = {}  # tensor name -> (node, kind)
        for node in g.node:
            if node.op_type in ("MatMul", "Gemm") and len(node.input) > 1 and node.input[1] in entries:
                e = entries[node.input[1]]
                assert e["scheme"].startswith(("w4", "w8")), (node.name, e["scheme"])
                rewrite[node.input[1]] = node

        packed_inputs = []
        new_nodes = []
        for node in g.node:
            if node.op_type in ("MatMul", "Gemm") and len(node.input) > 1 and node.input[1] in rewrite:
                wname = node.input[1]
                e = entries[wname]
                rows, cols = e["shape"]
                is_w4 = e["scheme"].startswith("w4")
                if node.op_type == "Gemm":
                    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
                    assert attrs.get("alpha", 1.0) == 1.0 and attrs.get("beta", 1.0) == 1.0
                    assert attrs.get("transB", 0) == 1 and attrs.get("transA", 0) == 0
                    mode = 1 if is_w4 else 3
                else:
                    mode = 0 if is_w4 else 2
                pk = store[wname]
                sc = store[wname + "@scale"]
                inputs = [node.input[0], wname + "__pk", wname + "__sc"]
                if is_w4:
                    inputs.append(wname + "__ze")
                if node.op_type == "Gemm" and len(node.input) > 2 and node.input[2]:
                    inputs.append(node.input[2])  # bias stays an initializer input
                nattrs = [
                    helper.make_attribute("mode", mode),
                    helper.make_attribute("rows", rows),
                    helper.make_attribute("cols", cols),
                    helper.make_attribute("has_zero", 1 if is_w4 else 0),
                    helper.make_attribute("has_bias", 1 if len(inputs) > (4 if is_w4 else 3) else 0),
                ]
                new_nodes.append(helper.make_node("PackedMatMul", inputs, list(node.output),
                                                  name=node.name + "_packed", domain="v2pp",
                                                  **{a.name: helper.get_attribute_value(a) for a in nattrs}))
                packed_inputs.append({
                    "tensor": wname, "mode": mode, "rows": rows, "cols": cols,
                    "scheme": e["scheme"],
                    "pk_shape": list(pk.shape), "pk_dtype": str(pk.dtype),
                    "sc_shape": list(sc.shape),
                    "ze_shape": list(store[wname + "@zero"].shape) if is_w4 else None,
                })
            else:
                new_nodes.append(node)
        del g.node[:]
        g.node.extend(new_nodes)

        # Rebuild initializer list: drop rewritten weights; bake the restored
        # fp32 values for every remaining pack entry; keep the rest as-is.
        keep = []
        for t in g.initializer:
            if t.name in rewrite:
                continue
            if t.name in restored:
                keep.append(numpy_helper.from_array(np.ascontiguousarray(restored[t.name], dtype=np.float32), name=t.name))
            else:
                keep.append(t)
        del g.initializer[:]
        g.initializer.extend(keep)

        # Declare the packed tensors as graph inputs.
        existing_inputs = {i.name for i in g.input}
        for pi in packed_inputs:
            wname = pi["tensor"]
            for suffix, shape, dtype in (
                # pk is always declared UINT8: for w8 entries the int8 payload
                # is fed byte-identically and reinterpreted by the kernel.
                ("__pk", pi["pk_shape"], TensorProto.UINT8),
                ("__sc", pi["sc_shape"], TensorProto.FLOAT),
                ("__ze", pi["ze_shape"], TensorProto.UINT8),
            ):
                if shape is None:
                    continue
                nm = wname + suffix
                if nm not in existing_inputs:
                    g.input.append(helper.make_tensor_value_info(nm, dtype, shape))

        # Register the custom domain.
        have = {(o.domain, o.version) for o in model.opset_import}
        if ("v2pp", 1) not in have:
            model.opset_import.append(helper.make_opsetid("v2pp", 1))

        # NOTE: the source templates themselves fail onnx.checker (a graph
        # input value_info without type) while ORT loads them fine, so instead
        # of check_model we assert the rewrite's own invariants here and let
        # session creation be the structural test.
        pm = [n for n in g.node if n.op_type == "PackedMatMul"]
        assert len(pm) == len(rewrite) == len(packed_inputs)
        init_names = {t.name for t in g.initializer}
        assert not (init_names & set(rewrite)), "rewritten weight still an initializer"
        in_names = {i.name for i in g.input}
        for pi in packed_inputs:
            assert pi["tensor"] + "__pk" in in_names and pi["tensor"] + "__sc" in in_names
        out_path = os.path.join(args.out, tpl)
        onnx.save(model, out_path)
        side = {"graph": tpl, "section": section, "packed_inputs": packed_inputs}
        json.dump(side, open(out_path + ".json", "w"), indent=1)
        print(f"{tpl}: rewrote {len(rewrite)} MatMul/Gemm, packed inputs {len(packed_inputs)}, "
              f"size {os.path.getsize(out_path)} B")




# ====================================================================
# pack-vits  (from make_packed_vits.py)
# ====================================================================
"""Build the packed-residency vits graph (Stage 3 S10, step 2).

Reads the folded vits graph + manifest_vits_w4hybrid.json (the
shipping E hybrid pack) and rewrites every node that consumes a
quantized weight into a v2pp-domain op that reads the packed bytes at
runtime:

    Conv(weight)          -> v2pp::PackedConv
    ConvTranspose(weight) -> v2pp::PackedConvTranspose
    Gather(table)         -> v2pp::PackedGather

fp32-residual entries (biases, norms, the two emb_rel tables) stay baked
fp32 initializers, exactly as the baked path restores them -- the packed
path changes WHERE the quantized weights live, not their values.

Outputs (--out DIR):
    vits_wnfold.onnx        shipping packed graph
    vits_wnfold.onnx.json   sidecar: packed graph inputs (pool filter)

With --probes DIR, additionally writes validation variants into DIR:
    vits_packed_noiseless_probes.onnx   noise Constant zeroed, every
                                        rewritten node's output exposed
    vits_bakedE_noiseless_probes.onnx   same treatment for the baked E
                                        graph (--baked-e)
The comparison tool (vits_check_free) runs the deterministic noiseless pair.
"""




def attrs(node):
    out = {}
    for a in node.attribute:
        if a.type == onnx.AttributeProto.INTS:
            out[a.name] = list(a.ints)
        elif a.type == onnx.AttributeProto.INT:
            out[a.name] = a.i
        elif a.type == onnx.AttributeProto.STRING:
            out[a.name] = a.s.decode()
        elif a.type == onnx.AttributeProto.FLOAT:
            out[a.name] = a.f
    return out


def main_pack_vits():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folded vits graph (vits_wnfold.onnx)")
    ap.add_argument("--packs", required=True, help="dir with manifest_vits_w4hybrid.json + the pack")
    ap.add_argument("--out", required=True, help="output dir for the packed graph + sidecar")
    ap.add_argument("--probes", metavar="DIR", default=None)
    ap.add_argument("--baked-e", default=None, help="baked hybrid (E) graph, for --probes")
    args = ap.parse_args()

    man = json.load(open(os.path.join(args.packs, "manifest_vits_w4hybrid.json")))["sovits_vits"]["w4hybrid"]
    entries = {e["name"]: e for e in man["manifest"]}
    pack_path = man["pack_file"]
    if not os.path.isabs(pack_path):
        pack_path = os.path.join(args.packs, os.path.basename(pack_path))
    store = np.load(pack_path)
    model = onnx.load(args.src)
    g = model.graph

    def scheme_of(name):
        e = entries.get(name)
        return None if e is None else e["scheme"]

    def is_quant(name):
        s = scheme_of(name)
        return s is not None and (s.startswith("w4") or s.startswith("w8"))

    # ---- consumer inventory: every use of a quantized tensor must be a
    # weight-position use of Conv / ConvTranspose / Gather -- with one
    # deliberate exception: the emb_rel_k/v tables (24 tensors, 83 KB
    # fp32 total) are consumed by Pad as DATA, not as linear weights.
    # For those, the packed graph bakes the pack-restored fp32 values
    # (bit-identical to what the baked path computes at load); writing a
    # PackedPad op for 83 KB is not worth a new kernel path.
    consumers = {}
    for node in g.node:
        for idx, inp in enumerate(node.input):
            if is_quant(inp):
                consumers.setdefault(inp, []).append((node, idx))
    pad_baked = set()
    for name, uses in consumers.items():
        if all(node.op_type == "Pad" and idx == 0 for node, idx in uses):
            pad_baked.add(name)
            continue
        for node, idx in uses:
            ok = (node.op_type in ("Conv", "ConvTranspose") and idx == 1) or (
                node.op_type == "Gather" and idx == 0
            )
            if not ok:
                sys.exit(f"unsupported consumer: {name} -> {node.op_type} input {idx}")

    def restore_entry(name):
        e = entries[name]
        if e["scheme"].startswith("w8"):
            q = store[name].astype(np.float32)
            return (q.reshape(e["shape"][0], -1) * store[name + "@scale"][:, None].astype(np.float32)).reshape(e["shape"])
        if e["scheme"].startswith("w4"):
            rows = e["shape"][0]
            cols = int(np.prod(e["shape"])) // rows
            pk = store[name]
            q = np.empty((rows, cols // 64, 64), dtype=np.uint8)
            flat = pk.reshape(rows, -1)
            q[:, :, 0::2] = flat >> 4
            q[:, :, 1::2] = flat & 0xF
            return ((q.astype(np.float32) - store[name + "@zero"][:, :, None].astype(np.float32))
                    * store[name + "@scale"][:, :, None]).reshape(e["shape"])
        return store[name]

    packed_inputs = {}   # graph input name -> shape
    sidecar_tensors = {}  # bare tensor name -> sidecar record (GPT format)
    rewritten_out = {}   # original node output names (for probes)

    def add_packed_inputs(tname):
        e = entries[tname]
        w4 = e["scheme"].startswith("w4")
        pk = store[tname]
        sc = store[tname + "@scale"]
        packed_inputs[tname + "__pk"] = list(pk.shape)
        packed_inputs[tname + "__sc"] = list(sc.shape)
        ze_shape = None
        if w4:
            ze = store[tname + "@zero"]
            packed_inputs[tname + "__ze"] = list(ze.shape)
            ze_shape = list(ze.shape)
        rows = e["shape"][0]
        cols = int(np.prod(e["shape"])) // rows
        sidecar_tensors[tname] = {
            "tensor": tname, "mode": 0 if w4 else 1, "rows": rows, "cols": cols,
            "scheme": e["scheme"], "pk_shape": list(pk.shape), "pk_dtype": "uint8",
            "sc_shape": list(sc.shape), "ze_shape": ze_shape,
        }
        return (0 if w4 else 1), rows, cols

    new_nodes = []
    rewritten_tensors = set()
    for node in g.node:
        wpos = None
        for idx, inp in enumerate(node.input):
            if is_quant(inp) and inp not in pad_baked:
                wpos = (idx, inp)
                break
        if wpos is None:
            new_nodes.append(node)
            continue
        idx, wname = wpos
        at = attrs(node)
        mode, rows, cols = add_packed_inputs(wname)
        rewritten_tensors.add(wname)
        ins = [wname + "__pk", wname + "__sc"] + ([wname + "__ze"] if mode == 0 else [])
        if node.op_type in ("Conv", "ConvTranspose"):
            kshape = at.get("kernel_shape")
            if not kshape or len(kshape) != 1:
                sys.exit(f"{node.op_type} {node.name}: kernel_shape {kshape}, only 1D supported")
            if at.get("group", 1) != 1:
                sys.exit(f"{node.op_type} {node.name}: group != 1 not supported")
            strides = at.get("strides", [1])
            pads = at.get("pads", [0, 0])
            dil = at.get("dilations", [1])
            if len(strides) != 1 or len(pads) != 2 or len(dil) != 1:
                sys.exit(f"{node.op_type} {node.name}: bad strides/pads/dilations {strides} {pads} {dil}")
            bias = ""
            if len(node.input) > 2 and node.input[2]:
                bias = node.input[2]
                if is_quant(bias):
                    sys.exit(f"{node.op_type} {node.name}: quantized bias not supported")
            # Fixed 5-slot layout [X, pk, sc, ze, bias] with "" placeholders
            # for absent optionals, matching the op schema's input count
            # (same convention as the GPT packed graphs).
            ze_in = ins[2] if mode == 0 else ""
            op_inputs = [node.input[0], ins[0], ins[1], ze_in, bias]
            op = "PackedConv" if node.op_type == "Conv" else "PackedConvTranspose"
            nattrs = {
                "mode": mode, "w_rows": rows, "w_cols": cols, "k": kshape[0],
                "stride": strides[0], "pad_l": pads[0], "pad_r": pads[1],
                "dilation": dil[0],
                "has_zero": 1 if mode == 0 else 0, "has_bias": 1 if bias else 0,
            }
            if node.op_type == "ConvTranspose":
                if at.get("auto_pad", "NOTSET") not in ("NOTSET",):
                    sys.exit(f"ConvTranspose {node.name}: auto_pad {at.get('auto_pad')} not supported")
                nattrs["out_pad"] = at.get("output_padding", [0])[0]
            nn = helper.make_node(op, op_inputs, list(node.output),
                                  name=node.name + "_packed", domain="v2pp", **nattrs)
        elif node.op_type == "Gather":
            axis = at.get("axis", 0)
            if axis != 0:
                sys.exit(f"Gather {node.name}: axis {axis} != 0 not supported")
            ze_in = ins[2] if mode == 0 else ""
            nn = helper.make_node("PackedGather", [ins[0], ins[1], ze_in, node.input[1]], list(node.output),
                                  name=node.name + "_packed", domain="v2pp",
                                  mode=mode, w_rows=rows, w_cols=cols,
                                  has_zero=1 if mode == 0 else 0)
        else:  # pragma: no cover - inventory check above already exits
            sys.exit(f"unexpected op {node.op_type}")
        for o in node.output:
            rewritten_out[o] = node.op_type
        new_nodes.append(nn)

    del g.node[:]
    g.node.extend(new_nodes)

    # Drop rewritten initializers; keep residuals + everything else.
    # Pad-consumed tables get their initializer REPLACED by the
    # pack-restored values (the folded graph still holds the pre-quant
    # fp32 originals, which are NOT what the shipping baked path uses).
    keep_inits = []
    for t in g.initializer:
        if t.name in rewritten_tensors:
            continue
        if t.name in pad_baked:
            keep_inits.append(onnx.numpy_helper.from_array(restore_entry(t.name), name=t.name))
        else:
            keep_inits.append(t)
    del g.initializer[:]
    g.initializer.extend(keep_inits)
    print(f"  pad-baked tables (pack-restored): {len(pad_baked)}")

    # Packed buffers become graph inputs (fed from the WeightPool).
    existing_inputs = {i.name for i in g.input}
    for name, shape in packed_inputs.items():
        if name in existing_inputs:
            continue
        dt = TensorProto.FLOAT if name.endswith("__sc") else TensorProto.UINT8
        g.input.append(helper.make_tensor_value_info(name, dt, shape))

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "vits_wnfold.onnx")
    onnx.save(model, out_path)
    # Same sidecar format as make_packed_graphs.py: "packed_inputs" is a
    # list of per-tensor records keyed by the BARE tensor name (the pool
    # filter matches manifest entry names against "tensor").
    sidecar = {"packed_inputs": [sidecar_tensors[n] for n in sorted(sidecar_tensors)]}
    with open(out_path + ".json", "w") as f:
        json.dump(sidecar, f, indent=1, sort_keys=True)
    print(f"packed vits graph: {out_path}")
    print(f"  rewritten tensors: {len(rewritten_tensors)}, packed inputs: {len(packed_inputs)}")
    dead = [n for n in entries if is_quant(n) and n not in rewritten_tensors and n not in consumers]
    if dead:
        print(f"  note: {len(dead)} quantized manifest entries have no consumer: {dead[:4]}")

    if args.probes:
        if not args.baked_e:
            sys.exit("--probes needs --baked-e (the baked hybrid graph)")
        os.makedirs(args.probes, exist_ok=True)

        def noiseless_probes(m, extra_out_names):
            gg = m.graph
            for node in gg.node:
                if node.op_type == "Constant" and NOISE_OUT in list(node.output):
                    t = node.attribute[0].t
                    arr = np.frombuffer(t.raw_data, dtype=np.float32)
                    assert np.count_nonzero(arr) > 0
                    t.raw_data = np.zeros(arr.shape, dtype=np.float32).tobytes()
            have = {o.name for o in gg.output}
            for name in extra_out_names:
                if name not in have:
                    gg.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, None))
            return m

        p = os.path.join(args.probes, "vits_packed_noiseless_probes.onnx")
        onnx.save(noiseless_probes(onnx.load(out_path), sorted(rewritten_out)), p)
        print(f"  probes: {p} ({len(rewritten_out)} rewritten outputs)")

        baked = onnx.load(args.baked_e)
        baked_outs = set()
        for node in baked.graph.node:
            for o in node.output:
                if o in rewritten_out:
                    baked_outs.add(o)
        q = os.path.join(args.probes, "vits_bakedE_noiseless_probes.onnx")
        onnx.save(noiseless_probes(baked, sorted(baked_outs)), q)
        print(f"  probes: {q} ({len(baked_outs)} matching outputs)")




# ====================================================================
# split-vits  (from split_vits.py)
# ====================================================================
"""Split a GPT-SoVITS vits graph at the vocoder decoder boundary.

The decoder (node names under /vq_model/dec/, plus the small tail
that produces the `audio` output) is purely convolutional, so it
can run on slices of the latent z once the front of the graph
(everything that produces z) has run on the full input. Semantic
level slicing does NOT work: the front aligns text and semantic
globally, and its output changes everywhere when the semantic
input is cut. Decoder level slicing is exact in the interior and
needs only a few latent frames of context at the joints.

Usage:
    split_vits.py IN.onnx FRONT.onnx DEC.onnx

The split point is found from the node named
/vq_model/dec/conv_pre/Conv: its first input is z. The front graph
keeps the original inputs and outputs z; the decoder graph takes
(z, ge) and outputs audio. Any node that feeds both sides aborts
the split (initializers may be shared; computed tensors may not).
"""



def ancestors(nodes, prod, targets):
    seen = set()
    stack = list(targets)
    while stack:
        t = stack.pop()
        i = prod.get(t)
        if i is None or i in seen:
            continue
        seen.add(i)
        stack.extend(nodes[i].input)
    return seen


def main_split_vits():
    src, front_path, dec_path = sys.argv[1], sys.argv[2], sys.argv[3]
    m = onnx.load(src)
    g = m.graph
    nodes = list(g.node)
    prod = {}
    for i, n in enumerate(nodes):
        for o in n.output:
            prod[o] = i
    conv_pre = next(n for n in nodes
                    if n.name in ("/vq_model/dec/conv_pre/Conv",
                                  "/vq_model/dec/conv_pre/Conv_packed"))
    z = conv_pre.input[0]
    audio = g.output[0].name
    front_set = ancestors(nodes, prod, [z])
    dec_set = ancestors(nodes, prod, [audio]) - front_set
    # Tensors the decoder side consumes but the front side produces:
    # only Constant producers may cross (they are stateless, so the
    # node is duplicated into the decoder graph). Anything else is a
    # real third boundary tensor and aborts the split.
    dec_consumed = {x for i in dec_set for x in nodes[i].input}
    front_produced = {o for i in front_set for o in nodes[i].output}
    for x in sorted((dec_consumed & front_produced) - {z}):
        p = prod[x]
        if nodes[p].op_type != "Constant":
            sys.exit(f"split impossible: {x} produced by "
                     f"{nodes[p].op_type} feeds both sides")
        dec_set.add(p)
        print(f"note: duplicating Constant producer of {x} into dec")
    inits = {i.name: i for i in g.initializer}

    def used_inits(idxs):
        names = []
        for i in sorted(idxs):
            for x in nodes[i].input:
                if x in inits and x not in names:
                    names.append(x)
        return [inits[x] for x in names]

    def value_info(name, like_names):
        for v in list(g.value_info) + list(g.input) + list(g.output):
            if v.name == name:
                return v
        return helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None)

    def side_inputs(idxs, extra):
        # Names this side consumes but does not produce and that are
        # not initializers: original graph inputs (in the packed
        # graphs the __pk/__sc/__ze pool tensors are graph inputs and
        # must be redeclared per side), plus any extra boundary
        # tensors (z for the decoder side).
        produced = set()
        consumed = []
        for i in sorted(idxs):
            produced.update(nodes[i].output)
            for x in nodes[i].input:
                if x not in consumed:
                    consumed.append(x)
        orig = {v.name: v for v in g.input}
        out = [value_info(x, None) for x in extra]
        for x in consumed:
            if x and x not in produced and x not in inits and x not in extra:
                out.append(orig.get(x) or value_info(x, None))
        return out

    front = helper.make_graph(
        [nodes[i] for i in sorted(front_set)],
        g.name + "_front",
        side_inputs(front_set, []),
        [value_info(z, None)],
        initializer=used_inits(front_set),
    )
    # The boundary tensor is declared with fresh symbol names: the
    # exporter's inferred shape uses symbol names the runtime's
    # shape system cannot rebind as a fresh graph input, and a
    # shapeless declaration leaves the rank at zero, which the
    # first decoder Conv cannot lower. Rank and the static channel
    # dim come from the source value_info when available.
    z_src = value_info(z, None)
    zdims = []
    if z_src is not None and z_src.type.HasField("tensor_type"):
        for d in z_src.type.tensor_type.shape.dim:
            if d.HasField("dim_value") and d.dim_value > 0:
                zdims.append(d.dim_value)
            else:
                zdims.append(f"zsym{len(zdims)}")
    if not zdims:
        zdims = [None, 192, None]
    z_bare = helper.make_tensor_value_info(z, onnx.TensorProto.FLOAT, zdims)
    dec = helper.make_graph(
        [nodes[i] for i in sorted(dec_set)],
        g.name + "_dec",
        [z_bare] + side_inputs(dec_set, [z])[1:],
        list(g.output),
        initializer=used_inits(dec_set),
    )
    for sub, path in ((front, front_path), (dec, dec_path)):
        mm = helper.make_model(sub, producer_name="split_vits")
        mm.opset_import.extend(m.opset_import)
        mm.ir_version = m.ir_version
        onnx.save(mm, path)
        names = [i.name for i in sub.input]
        print(f"{path}: {len(sub.node)} nodes, {len(names)} inputs "
              f"(real: {[x for x in names if '__pk' not in x and '__sc' not in x and '__ze' not in x]}), "
              f"outputs {[o.name for o in sub.output]}")
    print(f"z tensor: {z}")




# ====================================================================
# all (orchestrator)  (from quantize_w4.py)
# ====================================================================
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

CONVERT_PY = os.path.abspath(__file__)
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


def main_all():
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
        run_stage("fp32-variants", [py, CONVERT_PY, "prepare-fp32", "expose-logits",
                                    os.path.join(out_full, "t2s_stage_decoder_fp32.onnx"), logits])
    noiseless = os.path.join(out_full, "vits_fp32_noiseless.onnx")
    if not os.path.exists(noiseless):
        run_stage("fp32-variants", [py, CONVERT_PY, "prepare-fp32", "noiseless",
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
            run_stage("fold", [py, CONVERT_PY, "fold", "gpt",
                               os.path.join(out_full, f), os.path.join(folded, f)])
        run_stage("fold", [py, CONVERT_PY, "fold", "gpt",
                           os.path.join(out_full, "t2s_stage_decoder_logits.onnx"),
                           os.path.join(folded, "t2s_stage_decoder_fp32.onnx")])
        run_stage("fold", [py, CONVERT_PY, "fold", "vits",
                           os.path.join(out_full, "vits_fp32.onnx"),
                           os.path.join(folded, "vits_wnfold.onnx")])

    packs = os.path.join(out, "wo-packs")
    packed_graphs = os.path.join(out, "host", "packed_graphs")
    os.makedirs(packed_graphs, exist_ok=True)
    vits_wnfold = os.path.join(folded, "vits_wnfold.onnx")
    baked_e = os.path.join(out, "work", "vits_w4_variants", "vits_w4hybrid.onnx")

    # ---- stages 2-6 --------------------------------------------------
    run_stage("quant_gpt", [py, CONVERT_PY, "quant-gpt-rtn",
                            "--folded", folded, "--packs", packs,
                            "--baked", os.path.join(out, "work", "wo_graphs")])
    # Shipped vits precision map (2026-11-29 quality pass): the hybrid's
    # base map with dec and flow raised to W8, i.e. every packed vits
    # tensor at W8. vits packed corr 0.968016 vs 0.959881 for the base
    # map, at +18.4 MiB of pack. A leaner variant, --raise dec_res=w8
    # alone, measures 0.965138 at +9.4 MiB.
    run_stage("quant_vits", [py, CONVERT_PY, "quant-vits",
                             "--src", vits_wnfold, "--packs", packs,
                             "--raise", "dec=w8", "--raise", "flow=w8",
                             "--bake-out", baked_e])
    run_stage("pack_gpt", [py, CONVERT_PY, "pack-gpt",
                           "--folded", folded, "--packs", packs,
                           "--out", packed_graphs])
    run_stage("pack_vits", [py, CONVERT_PY, "pack-vits", "--no-split",
                            "--src", vits_wnfold, "--packs", packs,
                            "--out", packed_graphs,
                            "--probes", os.path.join(out, "work", "memopt"),
                            "--baked-e", baked_e])
    run_stage("split_vits", [py, CONVERT_PY, "split-vits",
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




# ====================================================================
# dispatcher
# ====================================================================
# Stages whose entry point reads sys.argv directly (the step 0.5
# surgeries, split, check-dequant, capture-hessians) get sys.argv set
# to the old script's shape; argparse stages get it stripped of the
# subcommand name(s).

def _run(fn, argv):
    old = sys.argv
    sys.argv = argv
    try:
        fn()
    finally:
        sys.argv = old


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    cmd, rest = sys.argv[1], sys.argv[2:]
    prog = os.path.abspath(__file__)
    if cmd == "prepare-fp32":
        if len(rest) < 1:
            print(__doc__)
            sys.exit(2)
        sub, r = rest[0], rest[1:]
        if sub == "convert":
            _run(main_prepare_convert, ["convert_fp16_external.py"] + r)
        elif sub == "expose-logits":
            _run(main_prepare_expose_logits, ["expose_logits.py"] + r)
        elif sub == "noiseless":
            _run(main_prepare_noiseless, ["make_noiseless_vits.py"] + r)
        else:
            sys.exit(f"unknown prepare-fp32 subcommand {sub!r}")
    elif cmd == "fold":
        if len(rest) < 1:
            print(__doc__)
            sys.exit(2)
        sub, r = rest[0], rest[1:]
        if sub == "gpt":
            _run(main_fold_gpt, ["fold_transpose.py"] + r)
        elif sub == "vits":
            _run(main_fold_vits, ["wn_fold.py"] + r)
        else:
            sys.exit(f"unknown fold subcommand {sub!r}")
    elif cmd == "quant-gpt-rtn":
        _run(main_quant_gpt_rtn, [prog] + rest)
    elif cmd == "capture-hessians":
        _run(main_capture_hessians, ["capture_hessians.py"] + rest)
    elif cmd == "quant-gpt-gptq":
        _run(main_quant_gpt_gptq, [prog] + rest)
    elif cmd == "capture-vits-cal":
        _run(main_capture_vits_cal, [prog] + rest)
    elif cmd == "quant-vits":
        _run(main_quant_vits, [prog] + rest)
    elif cmd == "quant-vits-allw4":
        _run(main_quant_vits_allw4, [prog] + rest)
    elif cmd == "pack-gpt":
        _run(main_pack_gpt, [prog] + rest)
    elif cmd == "pack-vits":
        no_split = "--no-split" in rest
        r = [a for a in rest if a != "--no-split"]
        _run(main_pack_vits, [prog] + r)
        if not no_split:
            out = r[r.index("--out") + 1]
            src = os.path.join(out, "vits_wnfold.onnx")
            _run(main_split_vits, ["split_vits.py", src,
                                   os.path.join(out, "vits_front.onnx"),
                                   os.path.join(out, "vits_dec.onnx")])
    elif cmd == "split-vits":
        _run(main_split_vits, ["split_vits.py"] + rest)
    elif cmd == "check-dequant":
        _run(main_check_dequant, ["dequant_wo.py"] + rest)
    elif cmd == "all":
        _run(main_all, [prog] + rest)
    else:
        print(__doc__)
        sys.exit(f"unknown subcommand {cmd!r}")


if __name__ == "__main__":
    main()
