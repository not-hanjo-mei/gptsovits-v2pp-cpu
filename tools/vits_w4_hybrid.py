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
import argparse
import json
import os
import re
import sys

import numpy as np
import onnx
from onnx import numpy_helper

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vits_w4_pack import (pack_w4, pack_w8, pack_w4_cal, pack_w8_cal,  # noqa: E402
                          dequant_w4, dequant_w8, module_of, GROUP)


def gptq_for(name, w2, H, damp):
    """GPTQ-pack one tensor; H may be a stack of per-group Grams."""
    from vits_gptq import gptq_pack_w4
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


def main():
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
        q, scale = (pack_w8_cal if calibrated(grp) else pack_w8)(w2)
        store[name] = q
        store[name + '@scale'] = scale
        return dequant_w8(q, scale, w.shape), scheme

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
                packed, scale, zero = (pack_w4_cal if calibrated(grp) else pack_w4)(w2)
                store[name] = packed
                store[name + '@scale'] = scale
                store[name + '@zero'] = zero
                rec = dequant_w4(packed, scale, zero, w2.shape).reshape(w.shape)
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


if __name__ == '__main__':
    main()
