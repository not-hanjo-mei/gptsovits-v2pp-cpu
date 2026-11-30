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
import argparse
import json
import os
import time

import numpy as np
import onnx
from onnx import numpy_helper

GROUP = 64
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


def dequant_w4(packed, scale, zero, shape):
    rows, cols = shape
    q = np.empty((rows, cols // GROUP, GROUP), dtype=np.uint8)
    q[:, :, 0::2] = packed >> 4
    q[:, :, 1::2] = packed & 0xF
    w = (q.astype(np.float32) - zero[:, :, None].astype(np.float32)) * scale[:, :, None]
    return w.reshape(shape)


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


def main():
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


if __name__ == '__main__':
    main()
