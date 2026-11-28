# Provenance: copied from the PotatoAmika-era tts-engine tree
# (work/expose_logits.py); already path-free (argv in/out), unchanged.
"""Add the penalized-logits tensor as an extra output of the stage decoder graph,
so token consistency can be measured on the reproducible greedy path."""
import onnx, sys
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
