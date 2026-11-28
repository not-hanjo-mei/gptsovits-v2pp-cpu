# Provenance: copied from the PotatoAmika-era tts-engine tree
# (work/wn_fold.py); already path-free (argv in/out), unchanged.
# Needs onnxruntime (it evaluates the static closures with it).
"""Fold weight-norm subgraphs (g/v -> effective weight) feeding Conv/ConvTranspose.
Each static ancestor closure is evaluated exactly with a mini ORT session."""
import os, sys
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper, helper, TensorProto

def fold_wn(src, dst):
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

if __name__ == '__main__':
    fold_wn(sys.argv[1], sys.argv[2])
