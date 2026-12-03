import argparse
from pathlib import Path

import cv2
import numpy as np


def bar(text: str, width: int) -> np.ndarray:
    b = np.full((40, width, 3), 30, np.uint8)
    cv2.putText(b, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return b


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--before", type=Path, required=True)
    p.add_argument("--after", type=Path, required=True)
    p.add_argument("--before-label", default="before")
    p.add_argument("--after-label", default="after")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for fb in sorted(args.before.glob("*.jpg")):
        fa = args.after / fb.name
        if not fa.exists():
            continue
        a, b = cv2.imread(str(fb)), cv2.imread(str(fa))
        a = np.vstack([bar(args.before_label, a.shape[1]), a])
        b = np.vstack([bar(args.after_label, b.shape[1]), b])
        cv2.imwrite(str(args.out / fb.name), np.hstack([a, b]))
    print("Saved to", args.out)


if __name__ == "__main__":
    main()