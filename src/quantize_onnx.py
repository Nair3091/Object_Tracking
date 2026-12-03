import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static


def preprocess(path: Path, size: int) -> np.ndarray:
    """Letterbox to size x size, BGR->RGB, CHW, float32 in [0, 1] (matches Ultralytics)."""
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = img
    x = canvas[:, :, ::-1].transpose(2, 0, 1)
    return np.ascontiguousarray(x, dtype=np.float32)[None] / 255.0


class Reader(CalibrationDataReader):
    def __init__(self, files: list[Path], input_name: str, size: int):
        self.files = iter(files)
        self.name = input_name
        self.size = size

    def get_next(self):
        f = next(self.files, None)
        return None if f is None else {self.name: preprocess(f, self.size)}


def head_tail_nodes(model: onnx.ModelProto, prefix: str) -> list[str]:
    """Names of nodes under `prefix` that are NOT the cv2.*/cv3.* convolution branches."""
    names = []
    for n in model.graph.node:
        if n.name.startswith(prefix) and "/cv2." not in n.name and "/cv3." not in n.name:
            names.append(n.name)
    return names


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True, help="FP32 .onnx from yolo export")
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--calib-dir", type=Path, default=Path("data/merged/images/train"))
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--head-prefix", default="/model.22/",
                   help="node-name prefix of the detection head")
    args = p.parse_args()

    files = sorted(args.calib_dir.glob("*.jpg"))
    files = random.Random(0).sample(files, min(args.n, len(files)))
    model = onnx.load(str(args.src))
    input_name = model.graph.input[0].name

    exclude = head_tail_nodes(model, args.head_prefix)
    print(f"Calibrating on {len(files)} images, input '{input_name}'")
    print(f"Excluding {len(exclude)} head-tail nodes from quantization (kept FP32)")
    if not exclude:
        raise SystemExit(f"No nodes found under '{args.head_prefix}'; check node names.")

    quantize_static(
        str(args.src), str(args.dst), Reader(files, input_name, args.size),
        weight_type=QuantType.QUInt8, activation_type=QuantType.QUInt8,
        per_channel=True, nodes_to_exclude=exclude,
    )

    # Quantization may drop Ultralytics' metadata (class names, stride); copy it back.
    q = onnx.load(str(args.dst))
    del q.metadata_props[:]
    q.metadata_props.extend(model.metadata_props)
    onnx.save(q, str(args.dst))
    print("Saved", args.dst, f"({args.dst.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()