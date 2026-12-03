import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def load_groups(root: Path) -> dict:
    groups = defaultdict(list)
    for f in root.rglob("*.jpg"):
        log, cam, ts = f.stem.split("__")
        groups[(log, cam)].append((int(ts), f))
    return {k: sorted(v) for k, v in groups.items()}


def detect(model, img, classes, conf, device) -> np.ndarray:
    res = model.predict(img, conf=conf, device=device, verbose=False)[0]
    boxes = [b.xyxy[0].tolist() for b in res.boxes if int(b.cls) in classes]
    return np.array(boxes, dtype=np.float32).reshape(-1, 4)


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def track_box(g0, g1, box, win, levels, fb_thresh):
    """Median displacement (dx, dy) of corners inside `box`, or None if tracking fails."""
    H, W = g0.shape
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(W, int(box[2])), min(H, int(box[3]))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    mask = np.zeros(g0.shape, np.uint8)
    mask[y1:y2, x1:x2] = 255
    pts = cv2.goodFeaturesToTrack(g0, maxCorners=30, qualityLevel=0.01,
                                  minDistance=3, mask=mask)
    if pts is None or len(pts) < 4:
        return None
    lk = dict(winSize=(win, win), maxLevel=levels)
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts, None, **lk)
    p0b, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **lk)
    fb = np.linalg.norm((pts - p0b).reshape(-1, 2), axis=1)  # forward-backward error
    ok = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < fb_thresh)
    if ok.sum() < 3:
        return None
    d = np.median((p1 - pts).reshape(-1, 2)[ok], axis=0)
    return d, int(ok.sum()), len(pts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="weights/yolov8s_baseline.pt")
    p.add_argument("--root", type=Path, default=Path("nuimages-v1.0-mini/sweeps"))
    p.add_argument("--out", type=Path, default=Path("results/optical_flow"))
    p.add_argument("--log", default=None, help="log id; omit to auto-pick the richest group")
    p.add_argument("--cam", default=None)
    p.add_argument("--classes", type=int, nargs="+", default=[0], help="0 cone, 1 barrier")
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--max-gap", type=float, default=0.6, help="skip frame pairs further apart (s)")
    p.add_argument("--max-pairs", type=int, default=10)
    p.add_argument("--win", type=int, default=31)
    p.add_argument("--levels", type=int, default=4)
    p.add_argument("--fb", type=float, default=2.0, help="max forward-backward error (px)")
    p.add_argument("--iou-match", type=float, default=0.3)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    model = YOLO(args.weights)
    groups = load_groups(args.root)

    if args.log and args.cam:
        key = (args.log, args.cam)
    else:  # pick the group whose first frame has the most detections
        best, key = -1, None
        for k, frames in groups.items():
            n = len(detect(model, cv2.imread(str(frames[0][1])), args.classes, args.conf, args.device))
            if n > best:
                best, key = n, k
        print(f"Auto-selected {key[0]} / {key[1]} ({best} detections in its first frame)")
    frames = groups[key]
    args.out.mkdir(parents=True, exist_ok=True)

    tot_boxes = tot_tracked = tot_matched = 0
    ious, mags = [], []
    done = 0
    for i in range(len(frames) - 1):
        if done >= args.max_pairs:
            break
        (t0, f0), (t1, f1) = frames[i], frames[i + 1]
        gap = (t1 - t0) / 1e6
        if gap > args.max_gap:
            continue
        im0, im1 = cv2.imread(str(f0)), cv2.imread(str(f1))
        g0, g1 = cv2.cvtColor(im0, cv2.COLOR_BGR2GRAY), cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)
        boxes0 = detect(model, im0, args.classes, args.conf, args.device)
        boxes1 = detect(model, im1, args.classes, args.conf, args.device)

        tracked = matched = 0
        for b1 in boxes1:  # detections in the next frame: orange
            cv2.rectangle(im1, (int(b1[0]), int(b1[1])), (int(b1[2]), int(b1[3])), (0, 165, 255), 2)
        for b in boxes0:
            r = track_box(g0, g1, b, args.win, args.levels, args.fb)
            if r is None:
                continue
            (dx, dy), n_ok, n_pts = r
            pred = b + np.array([dx, dy, dx, dy], dtype=np.float32)  # tracked box: green
            best_iou = max((iou(pred, d) for d in boxes1), default=0.0)
            tracked += 1
            mags.append(float(np.hypot(dx, dy)))
            if best_iou >= args.iou_match:
                matched += 1
                ious.append(best_iou)
            c0 = (int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2))
            c1 = (int((pred[0] + pred[2]) / 2), int((pred[1] + pred[3]) / 2))
            cv2.rectangle(im1, (int(pred[0]), int(pred[1])), (int(pred[2]), int(pred[3])), (0, 200, 0), 2)
            cv2.arrowedLine(im1, c0, c1, (0, 0, 255), 2, tipLength=0.3)
            cv2.putText(im1, f"IoU {best_iou:.2f}", (int(pred[0]), max(int(pred[1]) - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)

        cv2.imwrite(str(args.out / f"{key[0]}__{key[1]}__pair{done:02d}.jpg"), im1)
        mag = float(np.mean(mags[-tracked:])) if tracked else 0.0
        print(f"pair {done:02d}: gap {gap:.2f}s | cones {len(boxes0)} -> {len(boxes1)} | "
              f"tracked {tracked} | matched {matched} (IoU>={args.iou_match}) | mean flow {mag:.1f}px")
        tot_boxes += len(boxes0)
        tot_tracked += tracked
        tot_matched += matched
        done += 1

    print(f"\nTotals over {done} pairs: {tot_boxes} cones in first frames, "
          f"{tot_tracked} tracked, {tot_matched} matched")
    if tot_tracked:
        print(f"Matched / tracked = {tot_matched}/{tot_tracked} = {100 * tot_matched / tot_tracked:.0f}% "
              f"| median IoU of matches = {np.median(ious) if ious else 0:.2f} "
              f"| median flow = {np.median(mags):.1f}px")
    print("Images saved to", args.out)


if __name__ == "__main__":
    main()