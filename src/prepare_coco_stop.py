import argparse
import json
import random
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
STOP_CLASS_ID = 2  # 0 cone, 1 barrier, 2 stop_sign


def fetch(url: str, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, dst)


def load_split(zip_path: Path, split: str) -> dict:
    with zipfile.ZipFile(zip_path) as z:
        with z.open(f"annotations/instances_{split}2017.json") as f:
            return json.load(f)


def build_split(coco: dict, split: str, out_root: Path, max_images: int, seed: int) -> int:
    cat_id = next(c["id"] for c in coco["categories"] if c["name"] == "stop sign")
    imgs = {i["id"]: i for i in coco["images"]}

    boxes: dict[int, list] = {}
    for a in coco["annotations"]:
        if a["category_id"] == cat_id and not a["iscrowd"]:
            boxes.setdefault(a["image_id"], []).append(a["bbox"])

    ids = sorted(boxes)
    random.Random(seed).shuffle(ids)

    img_dir = out_root / "images" / split
    lbl_dir = out_root / "labels" / split
    lbl_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for image_id in ids:
        if max_images and len(jobs) >= max_images:
            break
        info = imgs[image_id]
        W, H = info["width"], info["height"]
        lines = []
        for x, y, w, h in boxes[image_id]:
            if w <= 1 or h <= 1:
                continue
            lines.append(
                f"{STOP_CLASS_ID} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} "
                f"{w / W:.6f} {h / H:.6f}"
            )
        if not lines:
            continue
        stem = f"coco_{Path(info['file_name']).stem}"
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        jobs.append((info["coco_url"], img_dir / f"{stem}.jpg"))

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda j: fetch(*j), jobs))
    return len(jobs)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data/coco_stop"))
    p.add_argument("--cache", type=Path, default=Path("data/_cache"))
    p.add_argument("--max-train", type=int, default=1500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    zip_path = args.cache / "annotations_trainval2017.zip"
    print("Fetching annotations (~250 MB, cached after first run)...")
    fetch(ANN_URL, zip_path)

    for split, cap in (("val", 0), ("train", args.max_train)):
        print(f"Processing {split} ...")
        coco = load_split(zip_path, split)
        n = build_split(coco, split, args.out, cap, args.seed)
        print(f"  {split}: {n} images with stop signs")
        del coco  # the train json is large; free it before the next split


if __name__ == "__main__":
    main()