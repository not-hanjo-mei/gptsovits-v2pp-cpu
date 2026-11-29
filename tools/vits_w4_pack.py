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
import argparse
import json
import os
import sys

import numpy as np
import onnx
from onnx import numpy_helper

GROUP = 64

# --- identical math to quant_wo.py (do not change) ---


def pack_w8(w2):
    flat = w2
    scale = np.max(np.abs(flat), axis=1) / 127.0
    scale = np.where(scale == 0, 1.0, scale)
    q = np.round(flat / scale[:, None]).clip(-127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def dequant_w8(q, scale, shape):
    return (q.astype(np.float32) * scale[:, None]).reshape(shape)


def pack_w4(w2):
    rows, cols = w2.shape
    wg = w2.reshape(rows, cols // GROUP, GROUP)
    mn = wg.min(axis=2)
    mx = wg.max(axis=2)
    scale = np.where(mx > mn, (mx - mn) / 15.0, 1.0).astype(np.float32)
    zero = np.round(-mn / scale).clip(0, 15).astype(np.uint8)
    q = np.round(wg / scale[:, :, None] + zero[:, :, None].astype(np.float32)).clip(0, 15).astype(np.uint8)
    packed = (q[:, :, 0::2] << 4) | q[:, :, 1::2]
    return packed, scale, zero


def dequant_w4(packed, scale, zero, shape2):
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


def pack_w8_cal(w2):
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


def pack_w4_cal(w2):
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


def main():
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
            packed, scale, zero = pack_w4(w2)
            store[name] = packed
            store[name + '@scale'] = scale
            store[name + '@zero'] = zero
            rec2 = dequant_w4(packed, scale, zero, w2.shape)
            scheme = 'w4-group64-asymmetric' if w.ndim == 2 else 'w4-group64-asymmetric-flat'
        else:
            q, scale = pack_w8(w2)
            store[name] = q
            store[name + '@scale'] = scale
            rec2 = dequant_w8(q, scale, w2.shape)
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
                rec = dequant_w4(store2[name], store2[name + '@scale'], store2[name + '@zero'], w2shape).reshape(srcw.shape)
            else:
                rec = dequant_w8(store2[name], store2[name + '@scale'], srcw.shape)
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
        import dequant_wo
        man1 = json.load(open(args.wo_manifest))
        w8_restored = dequant_wo.restore(man1['sovits_vits']['w8']['pack_file'],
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


if __name__ == '__main__':
    main()
