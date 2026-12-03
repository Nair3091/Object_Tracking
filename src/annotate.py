import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from distance import Intrinsics, estimate_distance

DISPLAY = {"cone": "Cone", "barrier": "Barrier", "stop_sign": "Stop Sign"}
COLORS = {"cone": (0, 140, 255), "barrier": (0, 200, 0), "stop_sign": (0, 0, 255)}  # BGR


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--source", type=Path, required=True, help="image file or folder")
    p.add_argument("--out", type=Path, default=Path("results/annotated"))
    p.add_argument("--intrinsics", type=Path, default=Path("data/nuimages_yolo/intrinsics.json"))
    p.add_argument("--hfov", type=float, default=65.0, help="assumed horizontal FOV (deg) if no intrinsics")
    p.add_argument("--cam-height", type=float, default=1.5, help="assumed camera height (m)")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--limit", type=int, default=0, help="max images (0 = all)")
    p.add_argument("--device", default="0")
    args = p.parse_args()

    model = YOLO(args.weights)
    intr = json.loads(args.intrinsics.read_text()) if args.intrinsics.exists() else {}

    if args.source.is_dir():
        files = sorted(f for f in args.source.iterdir()
                       if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
    else:
        files = [args.source]
    if args.limit:
        files = files[: args.limit]

    args.out.mkdir(parents=True, exist_ok=True)
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            continue
        H, W = img.shape[:2]
        if f.stem in intr:
            k = intr[f.stem]
            K = Intrinsics(k["fx"], k["fy"], k["cx"], k["cy"])
            src = "real intrinsics"
        else:
            K = Intrinsics.from_hfov(W, H, args.hfov)
            src = f"assumed {args.hfov:.0f} deg FOV"

        res = model.predict(img, conf=args.conf, device=args.device, verbose=False)[0]
        for box in res.boxes:
            name = model.names[int(box.cls)]
            xyxy = box.xyxy[0].tolist()
            d, method = estimate_distance(name, xyxy, H, K, args.cam_height)
            label = f"{DISPLAY[name]}, {d:.1f}m"
            x1, y1, x2, y2 = map(int, xyxy)
            color = COLORS[name]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ty = max(y1, th + 6)
            cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 4, ty), color, -1)
            cv2.putText(img, label, (x1 + 2, ty - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2)
            print(f"{f.name}: {label} [{method}, {src}, box_h={y2 - y1}px, conf={float(box.conf):.2f}]")
        cv2.imwrite(str(args.out / f.name), img)
    print("Saved to", args.out)


if __name__ == "__main__":
    main()