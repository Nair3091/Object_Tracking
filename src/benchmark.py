import argparse
import csv
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--device", default="0", help="'0' for GPU or 'cpu'")
    p.add_argument("--half", action="store_true", help="FP16 (GPU only)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--data", default="configs/data.yaml")
    p.add_argument("--map", action="store_true", help="also run val for mAP")
    p.add_argument("--csv", type=Path, default=Path("results/benchmark.csv"))
    args = p.parse_args()

    on_cpu = args.device == "cpu"
    half = args.half and not on_cpu

    files = sorted(Path("data/merged/images/val").glob("nu_*.jpg"))
    files = files[:: max(1, len(files) // args.n)][: args.n]  # spread across scenes
    imgs = [cv2.imread(str(f)) for f in files]

    model = YOLO(args.model, task="detect")
    kw = dict(imgsz=args.imgsz, device=args.device, half=half, conf=0.25, verbose=False)

    for im in imgs[: args.warmup]:
        model.predict(im, **kw)
    t0 = time.perf_counter()
    for im in imgs:
        model.predict(im, **kw)
    dt = time.perf_counter() - t0
    ms, fps = 1000 * dt / len(imgs), len(imgs) / dt

    map50 = map5095 = ""
    if args.map:
        m = model.val(data=args.data, imgsz=args.imgsz, device=args.device, half=half,
                      batch=1, plots=False, verbose=False)
        map50, map5095 = f"{m.box.map50:.3f}", f"{m.box.map:.3f}"

    print(f"{args.label}: {ms:.1f} ms/img, {fps:.1f} FPS over {len(imgs)} images"
          + (f" | mAP50={map50} mAP50-95={map5095}" if args.map else ""))

    args.csv.parent.mkdir(exist_ok=True)
    new = not args.csv.exists()
    with open(args.csv, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["label", "model", "device", "half", "imgsz", "n_images",
                        "ms_per_img", "fps", "map50", "map50_95"])
        w.writerow([args.label, args.model, args.device, half, args.imgsz, len(imgs),
                    f"{ms:.2f}", f"{fps:.1f}", map50, map5095])


if __name__ == "__main__":
    main()