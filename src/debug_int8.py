import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).parent))
from quantize_onnx import preprocess  # same letterbox preprocessing used for calibration

FP32, INT8 = "weights/yolov8s_baseline.onnx", "weights/yolov8s_int8.onnx"
img = sorted(Path("data/merged/images/val").glob("nu_*.jpg"))[0]
x = preprocess(img, 640)

for name, path in (("FP32", FP32), ("INT8", INT8)):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    print(f"\n{name} output shape {out.shape}")
    for r in range(out.shape[1]):
        row = out[0, r]
        label = "box" if r < 4 else f"cls{r - 4}"
        print(f"  row {r} ({label}): min={row.min():.4f} max={row.max():.4f} mean={row.mean():.4f}")
    print("  class scores > 0.25:", int((out[0, 4:] > 0.25).sum()))

g = onnx.load(FP32).graph
print("\nLast 15 nodes of the FP32 graph (op_type, name):")
for n in list(g.node)[-15:]:
    print(" ", n.op_type, "|", n.name)