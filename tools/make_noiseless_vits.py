#!/usr/bin/env python3
# Provenance: generalized from the PotatoAmika-era tts-engine tree
# (work/validate2.py, the Constant_7 patching snippet).
"""Make the noiseless variant of a vits fp32 graph: zero the noise
scale Constant (the one producing /vq_model/Constant_7_output_0), so
runs are deterministic and comparable across engines. Used for the
fp32 vits gate (vits_check_free --fp32 --graph).

Usage: make_noiseless_vits.py IN.onnx OUT.onnx
"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper

NOISE_OUT = "/vq_model/Constant_7_output_0"


def main():
    src, dst = sys.argv[1], sys.argv[2]
    m = onnx.load(src)
    patched = False
    for n in m.graph.node:
        if n.op_type == "Constant" and NOISE_OUT in list(n.output):
            for attr in n.attribute:
                if attr.name == "value":
                    t = numpy_helper.to_array(attr.t)
                    attr.t.CopyFrom(numpy_helper.from_array(np.zeros_like(t)))
                    patched = True
    if not patched:
        sys.exit(f"noise Constant ({NOISE_OUT}) not found in {src}")
    onnx.save(m, dst)
    print(f"{dst}: noise scale zeroed")


if __name__ == "__main__":
    main()
