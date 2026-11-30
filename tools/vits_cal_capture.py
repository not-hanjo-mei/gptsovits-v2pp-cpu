#!/usr/bin/env python3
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
import argparse
import json
import sys

import numpy as np
import onnx
from onnx import numpy_helper

NOISE_OUT = '/vq_model/Constant_7_output_0'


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


def main():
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


if __name__ == '__main__':
    main()
