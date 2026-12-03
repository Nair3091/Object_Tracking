import random
from pathlib import Path

import cv2

NAMES = ["cone", "barrier", "stop_sign"]
COLORS = [(0, 140, 255), (0, 200, 0), (0, 0, 255)]  # BGR

root = Path("data/merged")
out = Path("results/label_check")
out.mkdir(parents=True, exist_ok=True)

imgs = sorted((root / "images" / "train").glob("*.jpg"))
rng = random.Random(1)
coco = [p for p in imgs if p.name.startswith("coco_")]
nu = [p for p in imgs if p.name.startswith("nu_")]
sample = rng.sample(coco, 6) + rng.sample(nu, 10)

for p in sample:
    img = cv2.imread(str(p))
    H, W = img.shape[:2]
    for line in (root / "labels" / "train" / f"{p.stem}.txt").read_text().splitlines():
        c, cx, cy, w, h = line.split()
        c, cx, cy, w, h = int(c), float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
        x1, y1, x2, y2 = int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[c], 2)
        cv2.putText(img, NAMES[c], (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, COLORS[c], 2)
    cv2.imwrite(str(out / p.name), img)
print("Saved", len(sample), "images to", out)