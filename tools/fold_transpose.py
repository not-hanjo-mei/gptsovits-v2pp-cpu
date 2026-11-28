# Provenance: copied from the PotatoAmika-era tts-engine tree
# (work/fold_transpose.py); already path-free (argv in/out), unchanged.
"""Fold Transpose(initializer|Constant) into a new initializer; rewire consumers.
Semantics-preserving: a transpose of a constant tensor is itself constant."""
import sys, os
import numpy as np
import onnx
from onnx import numpy_helper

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

if __name__ == '__main__':
    fold(sys.argv[1], sys.argv[2])
