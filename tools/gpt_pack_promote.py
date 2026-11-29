"""Assemble a mixed-precision GPT pack set + scratch root from a converted
root's existing artifacts.

Motivation (measured 2026-11-29 on the reference voice, teacher-forced
agreement vs the fp32 tier, 361 tokens): the shipped group-64 RTN W4 packs
score 299/361. Where the error lives, by one-factor promotion to W8:
encoder (baked from its W4 pack) +17..+23, front-half layers (0-11) +9,
MLP +9, attention in-proj +4, attention out-proj ~0, back half ~+1.
GPTQ-calibrated W4 (the w4plus packs) alone scores 315 -- but the w4plus
packs are per-graph files, so on disk they cost 2x 44 MB against the
shipped shared pack's 45 MB: at equal disk, plain W8 promotion of the
shared pack beats GPTQ on both axes, and GPTQ is not used in the recipe
(it remains available via --base gptq for comparison). The measured
ladder for stacked configurations (GPT pack bytes on disk):

    RTN W4 shared (shipped)               299   47.4 MB
    GPTQ per-graph                        315   90.8 MB
    GPTQ + W8 encoder                     332   91.5 MB
    GPTQ + W8 layers 0-11 + W8 enc
      + fp32 audio embedding              347   ~121 MB
    all-W8 shared + W8 enc + fp32 emb     352   ~80 MB   <- this recipe

The default recipe is the 352 row, in the shipped shared-pack layout:
every decoder MatMul tensor promoted to W8, the W8 encoder pack's baked
encoder graph, and the audio embedding baked at true fp32 (its graph
storage is fp32 either way; only the pack-side scheme changes).

Inputs are the source root's own artifacts: wo-packs/manifest_w4plus.json
+ gpt_*_w4plus.npz (GPTQ base), wo-packs/gpt_encoder_w8.npz's baked graph
(work/wo_graphs/w8/t2s_encoder_fp32.onnx), work/folded/ (fp32 weights for
the promotions and the embedding), and the shipped packed graphs / RTN
packs for the --base rtn variant. The output root symlinks every
untouched part of the source root (vits, data, refpacks, fixtures);
only the GPT pieces are real files. Pack format and graph op modes are
the stock ones (W8 = PackedMatMul mode 2/3) -- no engine change.

Usage:
    gpt_pack_promote.py --src-root IN --out OUT
                        [--base rtn|gptq] [--promote all]
                        [--encoder w8] [--fp32-embedding]
Promote specs: attn_in | attn_out | mlp | all | layers:A-B | layer:N
(comma-combined), interpreted over each graph's packed-input names.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quant_wo  # pack_w8

DECODER_GRAPHS = [('gpt_first', 't2s_first_stage_decoder_fp32.onnx'),
                  ('gpt_stage', 't2s_stage_decoder_fp32.onnx')]


def layer_of(name):
    m = re.search(r'layers\.(\d+)[./]', name)
    return int(m.group(1)) if m else -1


def matches(name, specs):
    lay = layer_of(name)
    for s in specs:
        if s == 'all':
            return True
        if s == 'attn_in' and 'self_attn/Transpose' in name:
            return True
        if s == 'attn_out' and 'self_attn.out_proj.weight' in name:
            return True
        if s == 'mlp' and ('linear1/Transpose' in name or 'linear2/Transpose' in name):
            return True
        if s.startswith('layers:'):
            a, b = s.split(':')[1].split('-')
            if int(a) <= lay <= int(b):
                return True
        if s.startswith('layer:'):
            if lay == int(s.split(':')[1]):
                return True
    return False


def patch_graph(graph_path, side_path, key_of_name, promoted, out_graph, out_side):
    """Flip PackedMatMul nodes for promoted tensors to their W8 modes."""
    import onnx
    m = onnx.load(graph_path)
    g = m.graph
    side = json.load(open(side_path))
    side_by_tensor = {pi['tensor']: pi for pi in side['packed_inputs']}
    flipped = 0
    drop_inputs = set()
    for node in g.node:
        if node.op_type != 'PackedMatMul':
            continue
        wname = node.input[1][:-len('__pk')]
        if key_of_name(wname) not in promoted:
            continue
        attrs = {a.name: a for a in node.attribute}
        mode = attrs['mode'].i
        if mode >= 2:
            continue  # already W8 (the predict head)
        attrs['mode'].i = mode + 2
        attrs['has_zero'].i = 0
        rows, cols = attrs['rows'].i, attrs['cols'].i
        ze_name = wname + '__ze'
        if ze_name in node.input:
            del node.input[list(node.input).index(ze_name)]
        drop_inputs.add(ze_name)
        for inp in g.input:
            if inp.name == wname + '__pk':
                del inp.type.tensor_type.shape.dim[:]
                for d in (rows, cols):
                    inp.type.tensor_type.shape.dim.add().dim_value = d
            if inp.name == wname + '__sc':
                del inp.type.tensor_type.shape.dim[:]
                inp.type.tensor_type.shape.dim.add().dim_value = rows
        pi = side_by_tensor[wname]
        pi['mode'] = mode + 2
        pi['scheme'] = 'w8-per-channel-symmetric'
        pi['pk_shape'] = [rows, cols]
        pi['sc_shape'] = [rows]
        pi['ze_shape'] = None
        flipped += 1
    if drop_inputs:
        keep = [i for i in g.input if i.name not in drop_inputs]
        del g.input[:]
        g.input.extend(keep)
    onnx.save(m, out_graph)
    json.dump(side, open(out_side, 'w'), indent=1)
    return flipped


def fp32_weights(folded_dir, tpl, names):
    import onnx
    from onnx import numpy_helper
    m = onnx.load(os.path.join(folded_dir, tpl))
    out = {}
    for t in m.graph.initializer:
        if t.name in names:
            out[t.name] = numpy_helper.to_array(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src-root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--base', choices=('gptq', 'rtn'), default='rtn')
    ap.add_argument('--promote', default='all')
    ap.add_argument('--encoder', choices=('w8', 'keep'), default='w8')
    ap.add_argument('--fp32-embedding', action='store_true', default=True)
    args = ap.parse_args()
    src = os.path.abspath(args.src_root)
    out = os.path.abspath(args.out)
    specs = [s.strip() for s in args.promote.split(',') if s.strip()]
    tools = os.path.dirname(os.path.abspath(__file__))

    packs_out = os.path.join(out, 'wo-packs')
    graphs_out = os.path.join(out, 'host', 'packed_graphs')
    os.makedirs(packs_out, exist_ok=True)
    os.makedirs(graphs_out, exist_ok=True)

    man = json.load(open(os.path.join(src, 'wo-packs', 'manifest.json')))
    if args.base == 'gptq':
        plus = json.load(open(os.path.join(src, 'wo-packs', 'manifest_w4plus.json')))
        base_graphs = os.path.join(out, '_base_graphs')
        # per-graph packs; graphs first (make_packed_graphs from base packs)
        for sec, _ in DECODER_GRAPHS:
            info = plus[sec]['w4plus']
            shutil.copy(os.path.join(src, 'wo-packs', os.path.basename(info['pack_file'])),
                        os.path.join(packs_out, os.path.basename(info['pack_file'])))
            sec_copy = dict(info)
            sec_copy['pack_file'] = os.path.basename(info['pack_file'])
            man[sec]['w4'] = sec_copy
        json.dump(man, open(os.path.join(packs_out, 'manifest.json'), 'w'), indent=1)
        subprocess.run([sys.executable, os.path.join(tools, 'make_packed_graphs.py'),
                        '--folded', os.path.join(src, 'work', 'folded'),
                        '--packs', packs_out, '--out', base_graphs], check=True)
        # promotions: per-graph npz surgery, then patch the base graphs
        for sec, tpl in DECODER_GRAPHS:
            info = man[sec]['w4']
            side = json.load(open(os.path.join(base_graphs, tpl + '.json')))
            promoted = {pi['tensor'] for pi in side['packed_inputs'] if matches(pi['tensor'], specs)}
            fp32 = fp32_weights(os.path.join(src, 'work', 'folded'), tpl, promoted)
            assert set(fp32) == promoted, (sec, promoted - set(fp32))
            store = dict(np.load(os.path.join(packs_out, info['pack_file'])))
            for n in promoted:
                q, scale = quant_wo.pack_w8(fp32[n].astype(np.float32))
                store[n] = q
                store[n + '@scale'] = scale
                store.pop(n + '@zero', None)
            np.savez(os.path.join(packs_out, info['pack_file']), **store)
            for e in info['manifest']:
                if e['name'] in promoted:
                    e['scheme'] = 'w8-per-channel-symmetric'
            info['pack_bytes'] = os.path.getsize(os.path.join(packs_out, info['pack_file']))
            flipped = patch_graph(os.path.join(base_graphs, tpl), os.path.join(base_graphs, tpl + '.json'),
                                  lambda n: n, promoted,
                                  os.path.join(graphs_out, tpl), os.path.join(graphs_out, tpl + '.json'))
            print(sec, 'promoted', len(promoted), 'flipped', flipped, flush=True)
        shutil.rmtree(base_graphs)
    else:  # rtn: shared pack, key-aware (stage entries may carry pack_name)
        shared = 'gpt_decoder_shared_w4.npz'
        shutil.copy(os.path.join(src, 'wo-packs', shared), os.path.join(packs_out, shared))
        side_f = json.load(open(os.path.join(src, 'host', 'packed_graphs', DECODER_GRAPHS[0][1] + '.json')))
        promoted = {pi['tensor'] for pi in side_f['packed_inputs'] if matches(pi['tensor'], specs)}
        fp32 = fp32_weights(os.path.join(src, 'work', 'folded'), DECODER_GRAPHS[0][1], promoted)
        assert set(fp32) == promoted, promoted - set(fp32)
        store = dict(np.load(os.path.join(packs_out, shared)))
        for n in promoted:
            q, scale = quant_wo.pack_w8(fp32[n].astype(np.float32))
            store[n] = q
            store[n + '@scale'] = scale
            store.pop(n + '@zero', None)
        np.savez(os.path.join(packs_out, shared), **store)
        for sec, tpl in DECODER_GRAPHS:
            info = man[sec]['w4']
            info['pack_file'] = shared
            info['pack_bytes'] = os.path.getsize(os.path.join(packs_out, shared))
            keymap = {e['name']: e.get('pack_name', e['name']) for e in info['manifest']}
            for e in info['manifest']:
                if e.get('pack_name', e['name']) in promoted:
                    e['scheme'] = 'w8-per-channel-symmetric'
            flipped = patch_graph(os.path.join(src, 'host', 'packed_graphs', tpl),
                                  os.path.join(src, 'host', 'packed_graphs', tpl + '.json'),
                                  lambda n, km=keymap: km.get(n, n), promoted,
                                  os.path.join(graphs_out, tpl), os.path.join(graphs_out, tpl + '.json'))
            print(sec, 'promoted', len(promoted), 'flipped', flipped, flush=True)
    json.dump(man, open(os.path.join(packs_out, 'manifest.json'), 'w'), indent=1)

    if args.fp32_embedding:
        import onnx
        from onnx import numpy_helper
        emb = fp32_weights(os.path.join(src, 'work', 'folded'), DECODER_GRAPHS[1][1],
                           {'ar_audio_embedding.word_embeddings.weight'})
        emb = emb['ar_audio_embedding.word_embeddings.weight']
        for _, tpl in DECODER_GRAPHS:
            p = os.path.join(graphs_out, tpl)
            g = onnx.load(p)
            hit = 0
            for t in g.graph.initializer:
                if t.name == 'ar_audio_embedding.word_embeddings.weight':
                    t.CopyFrom(numpy_helper.from_array(emb.astype(np.float32), name=t.name))
                    hit += 1
            assert hit == 1, tpl
            onnx.save(g, p)
        print('audio embedding baked at fp32')

    # ---- assemble the scratch root: symlink everything untouched ----
    def link(rel):
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.lexists(dst):
            os.symlink(os.path.join(src, rel), dst)

    for rel in ('host/data', 'host/refpacks', 'host/refextract', 'graphs-fp32',
                'work/fp32_full', 'work/inputs.npz', 'work/token_metrics.json',
                'work/memopt', 'wo-packs/manifest_vits_w4hybrid.json',
                'wo-packs/sovits_vits_w4hybrid.npz', 'wo-packs/gpt_encoder_w8.npz'):
        link(rel)
    # link every remaining source pack so the manifest's other sections
    # resolve inside the scratch root as well
    for f in os.listdir(os.path.join(src, 'wo-packs')):
        if f.endswith('.npz') and not os.path.lexists(os.path.join(packs_out, f)):
            link(os.path.join('wo-packs', f))
    for f in os.listdir(os.path.join(src, 'host', 'packed_graphs')):
        if f.startswith('vits'):
            link(os.path.join('host', 'packed_graphs', f))
    enc_src = ('work/wo_graphs/w8/t2s_encoder_fp32.onnx' if args.encoder == 'w8'
               else 'work/wo_graphs/w4/t2s_encoder_fp32.onnx')
    enc_dst = os.path.join(out, 'work', 'wo_graphs', 'w4', 't2s_encoder_fp32.onnx')
    os.makedirs(os.path.dirname(enc_dst), exist_ok=True)
    shutil.copy(os.path.join(src, enc_src), enc_dst)
    total = sum(os.path.getsize(os.path.join(packs_out, f)) for f in os.listdir(packs_out)
                if f.endswith('.npz') and 'gpt' in f
                and not os.path.islink(os.path.join(packs_out, f)))
    if args.encoder == 'w8':
        total += os.path.getsize(os.path.join(src, 'wo-packs', 'gpt_encoder_w8.npz'))
    print('ROOT_DONE', out, 'GPT pack bytes (decoder packs + encoder pack):', total)


if __name__ == '__main__':
    main()
