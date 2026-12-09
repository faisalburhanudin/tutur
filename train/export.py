"""Export the last checkpoint to ONNX with int8 weights (DequantizeLinear back to fp32 at load)."""

import functools
import runpy
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper

CKPT = sorted(Path(os.environ.get("RUN_DIR", "out/run")).glob("lightning_logs/*/checkpoints/last.ckpt"), key=lambda p: p.stat().st_mtime)[-1]
print(CKPT)
EXPORT_DIR = os.environ.get("EXPORT_DIR", "out")
OUT = f"{EXPORT_DIR}/tutur.onnx"

# torch's default dynamo exporter fails on Piper's spline flow.
torch.onnx.export = functools.partial(torch.onnx.export, dynamo=False)
sys.argv = ["export_onnx", "--checkpoint", str(CKPT), "--output-file", f"{EXPORT_DIR}/fp32.onnx"]
runpy.run_module("piper.train.export_onnx", run_name="__main__")

m = onnx.load(f"{EXPORT_DIR}/fp32.onnx")
g = m.graph
keep, nodes = [], []
for init in g.initializer:
    w = numpy_helper.to_array(init)
    if w.dtype != np.float32 or w.ndim < 2 or w.size < 4096:
        keep.append(init)
        continue
    axis = 1 if any(n.op_type == "MatMul" and init.name in n.input for n in g.node) else 0
    scale = np.maximum(np.abs(w).max(axis=tuple(i for i in range(w.ndim) if i != axis)), 1e-12) / 127
    shape = [1] * w.ndim
    shape[axis] = -1
    q = np.clip(np.round(w / scale.reshape(shape)), -127, 127).astype(np.int8)
    keep += [numpy_helper.from_array(q, init.name + "_q"), numpy_helper.from_array(scale, init.name + "_s")]
    nodes.append(helper.make_node("DequantizeLinear", [init.name + "_q", init.name + "_s"], [init.name], axis=axis))
del g.initializer[:]
g.initializer.extend(keep)
for n in reversed(nodes):
    g.node.insert(0, n)
onnx.save(m, OUT)
shutil.copy("out/config.json", OUT + ".json")
