#!/usr/bin/env python3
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
import numpy as np
from scipy import linalg as sla

GROUP = 64


def _rtn_group_params(block):
    """block: (rows, group) -> (scale, zero) per row, pack_w4 policy."""
    mn = block.min(axis=1)
    mx = block.max(axis=1)
    scale = np.where(mx > mn, (mx - mn) / 15.0, 1.0)
    zero = np.round(-mn / scale).clip(0, 15)
    return scale, zero


def gptq_pack_w4(w2, H, damp_frac=0.01, blocksize=128):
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
