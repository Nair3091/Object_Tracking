import argparse

import torch.nn as nn
import torch.nn.utils.prune as prune
from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--amount", type=float, default=0.3, help="fraction of conv weights to zero")
    args = p.parse_args()

    y = YOLO(args.src)
    net = y.model.float()
    head = set(net.model[-1].modules())
    targets = [(m, "weight") for m in net.modules()
               if isinstance(m, nn.Conv2d) and m not in head]
    prune.global_unstructured(targets, pruning_method=prune.L1Unstructured, amount=args.amount)
    for m, name in targets:
        prune.remove(m, name)  # make the zeros permanent

    total = sum(m.weight.numel() for m, _ in targets)
    zeros = sum(int((m.weight == 0).sum()) for m, _ in targets)
    print(f"Pruned {len(targets)} conv layers: {zeros}/{total} weights are zero "
          f"({100 * zeros / total:.1f}%)")
    y.save(args.dst)
    print("Saved", args.dst)


if __name__ == "__main__":
    main()