import argparse
import json
import shutil
from pathlib import Path

CLASS_MAP = {
    "movable_object.trafficcone": 0,
    "movable_object.barrier": 1,
}
VERSION_TO_SPLIT = {"v1.0-train": "train", "v1.0-val": "val"}


def load(meta: Path, name: str) -> list:
    path = meta / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"Missing {path}")
    with open(path) as f:
        return json.load(f)


def need(rows: list, table: str, keys: list[str]) -> None:
    missing = [k for k in keys if k not in rows[0]]
    if missing:
        raise SystemExit(f"{table}.json is missing fields {missing}; found {list(rows[0])}")


def convert_version(meta_root: Path, img_root: Path, version: str, out: Path,
                    max_images: int) -> tuple[dict, dict, dict]:
    split = VERSION_TO_SPLIT[version]
    meta = meta_root / version
    print(f"[{version}] loading metadata (can take a minute and a few GB of RAM)...")
    categories = load(meta, "category")
    object_ann = load(meta, "object_ann")
    sample_data = load(meta, "sample_data")
    calib = load(meta, "calibrated_sensor")

    need(categories, "category", ["token", "name"])
    need(object_ann, "object_ann", ["sample_data_token", "category_token", "bbox"])
    need(sample_data, "sample_data", ["token", "calibrated_sensor_token",
                                      "filename", "width", "height"])
    need(calib, "calibrated_sensor", ["token", "camera_intrinsic"])

    cat_to_cls = {c["token"]: CLASS_MAP[c["name"]] for c in categories if c["name"] in CLASS_MAP}
    if len(cat_to_cls) != len(CLASS_MAP):
        raise SystemExit("Could not find both cone and barrier; "
                         f"available: {[c['name'] for c in categories]}")

    sd_by_token = {s["token"]: s for s in sample_data}
    calib_by_token = {c["token"]: c for c in calib}
    del sample_data, calib

    boxes: dict[str, list] = {}
    for a in object_ann:
        cls = cat_to_cls.get(a["category_token"])
        if cls is not None:
            boxes.setdefault(a["sample_data_token"], []).append((cls, a["bbox"]))
    del object_ann

    tokens = sorted(t for t in boxes if t in sd_by_token)
    if max_images:
        tokens = tokens[:max_images]
    print(f"[{version}] {len(tokens)} images with cones/barriers -> {split}")

    img_dir = out / "images" / split
    lbl_dir = out / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    intrinsics, n_images, n_missing = {}, 0, 0
    class_counts = {0: 0, 1: 0}
    for i, t in enumerate(tokens, 1):
        sd = sd_by_token[t]
        W, H = sd["width"], sd["height"]
        src = img_root / sd["filename"]
        if not src.exists():
            n_missing += 1
            continue

        lines, counts = [], {0: 0, 1: 0}
        for cls, (x1, y1, x2, y2) in boxes[t]:
            x1, x2 = max(0, x1), min(W, x2)
            y1, y2 = max(0, y1), min(H, y2)
            w, h = x2 - x1, y2 - y1
            if w <= 2 or h <= 2:
                continue
            lines.append(f"{cls} {(x1 + w / 2) / W:.6f} {(y1 + h / 2) / H:.6f} "
                         f"{w / W:.6f} {h / H:.6f}")
            counts[cls] += 1
        if not lines:
            continue

        stem = f"nu_{Path(sd['filename']).stem}"
        shutil.copy2(src, img_dir / f"{stem}.jpg")
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        K = calib_by_token[sd["calibrated_sensor_token"]]["camera_intrinsic"]
        intrinsics[stem] = {"fx": K[0][0], "fy": K[1][1], "cx": K[0][2], "cy": K[1][2],
                            "width": W, "height": H}
        n_images += 1
        class_counts[0] += counts[0]
        class_counts[1] += counts[1]
        if i % 1000 == 0:
            print(f"  {i}/{len(tokens)}")

    if n_missing:
        print(f"[{version}] WARNING: {n_missing} image files not found under {img_root}")
    return intrinsics, {split: n_images}, class_counts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--meta-root", type=Path, default=Path("nuimages-v1.0-all-metadata"))
    p.add_argument("--img-root", type=Path, default=Path("nuimages-v1.0-all-samples"))
    p.add_argument("--out", type=Path, default=Path("data/nuimages_yolo"))
    p.add_argument("--max-train", type=int, default=0, help="cap train images (0 = all)")
    p.add_argument("--max-val", type=int, default=0, help="cap val images (0 = all)")
    args = p.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)

    all_intr, all_counts, all_boxes = {}, {}, {}
    for version, cap in (("v1.0-train", args.max_train), ("v1.0-val", args.max_val)):
        intr, n_img, boxes = convert_version(args.meta_root, args.img_root, version,
                                             args.out, cap)
        all_intr.update(intr)
        all_counts.update(n_img)
        all_boxes[version] = boxes

    (args.out / "intrinsics.json").write_text(json.dumps(all_intr, indent=1))
    print("Images written:", all_counts)
    for v, b in all_boxes.items():
        print(f"Boxes [{v}]: cone={b[0]}, barrier={b[1]}")


if __name__ == "__main__":
    main()