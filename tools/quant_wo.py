# Provenance: generalized from the PotatoAmika-era tts-engine tree
# (work/quant_wo.py). The packing math is unchanged; the original's
# hard-coded BASE paths became CLI arguments, and the scheme set is
# selectable (the shipped chain needs only w4 for the GPT graphs;
# the vits graph is packed by vits_w4_hybrid.py instead).
"""Weight-only packs for the GPT graphs: W4 (group 64, asymmetric,
nibble-packed) and optionally W8 (per-channel symmetric).

Reads the folded fp32 graphs, emits per-graph .npz packs plus a
manifest.json into the packs dir, and bakes dequantized measurement
graphs (the pack values restored into a plain fp32 graph) under
<baked>/<scheme>/ -- the tf_check_free "baked" mode consumes those.

Usage:
    quant_wo.py --folded DIR --packs DIR --baked DIR [--schemes w4[,w8]]
"""
import argparse
import json
import os

import numpy as np
import onnx
from onnx import numpy_helper

GROUP = 64


def pack_w8(w):
    """per-output-channel symmetric int8."""
    flat = w.reshape(w.shape[0], -1)
    scale = np.max(np.abs(flat), axis=1) / 127.0
    scale = np.where(scale == 0, 1.0, scale)
    q = np.round(flat / scale[:, None]).clip(-127, 127).astype(np.int8).reshape(w.shape)
    return q, scale.astype(np.float32)


def dequant_w8(q, scale):
    flat = q.reshape(q.shape[0], -1).astype(np.float32)
    return (flat * scale[:, None]).reshape(q.shape)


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


def dequant_w4(packed, scale, zero, shape):
    rows, cols = shape
    q = np.empty((rows, cols // GROUP, GROUP), dtype=np.uint8)
    q[:, :, 0::2] = packed >> 4
    q[:, :, 1::2] = packed & 0xF
    w = (q.astype(np.float32) - zero[:, :, None].astype(np.float32)) * scale[:, :, None]
    return w.reshape(shape)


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


def main():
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


if __name__ == '__main__':
    main()
