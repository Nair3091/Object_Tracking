import os
import random
import shutil
from collections import Counter
from pathlib import Path

SEED = 0
COCO_EXTRA_VAL = 150   # COCO val alone has only 69 images, so carve more out of COCO train
NU_MAX_TRAIN = 8000    # random cap on nuImages train images (set 0 for no cap)
NU_MAX_VAL = 1500      # random cap on nuImages val images (set 0 for no cap)
OUT = Path("data/merged")
NAMES = ["cone", "barrier", "stop_sign"]


def pairs(root: Path, split: str) -> list[tuple[Path, Path]]:
    out = []
    for img in sorted((root / "images" / split).glob("*.jpg")):
        lbl = root / "labels" / split / f"{img.stem}.txt"
        if lbl.exists():
            out.append((img, lbl))
    return out


def link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)  # hard link: no extra disk space
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    rng = random.Random(SEED)
    coco, nu = Path("data/coco_stop"), Path("data/nuimages_yolo")
    splits: dict[str, list] = {"train": [], "val": []}

    coco_train = pairs(coco, "train")
    rng.shuffle(coco_train)
    splits["val"] += coco_train[:COCO_EXTRA_VAL]
    splits["train"] += coco_train[COCO_EXTRA_VAL:]
    splits["val"] += pairs(coco, "val")

    for split, cap in (("train", NU_MAX_TRAIN), ("val", NU_MAX_VAL)):
        items = pairs(nu, split)
        rng.shuffle(items)
        splits[split] += items[:cap] if cap else items

    if OUT.exists():
        shutil.rmtree(OUT)
    for split, items in splits.items():
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)
        counts: Counter = Counter()
        for img, lbl in items:
            link_or_copy(img, OUT / "images" / split / img.name)
            link_or_copy(lbl, OUT / "labels" / split / lbl.name)
            for line in lbl.read_text().splitlines():
                counts[int(line.split()[0])] += 1
        print(f"{split}: {len(items)} images | boxes: "
              + ", ".join(f"{NAMES[c]}={counts[c]}" for c in range(3)))

    yaml = (f"path: {OUT.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
            + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    Path("configs").mkdir(exist_ok=True)
    Path("configs/data.yaml").write_text(yaml)
    print("Wrote configs/data.yaml")


if __name__ == "__main__":
    main()