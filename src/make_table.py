import csv
from pathlib import Path

SRC, DST = Path("results/benchmark.csv"), Path("results/benchmark.md")

rows = {}
with open(SRC) as f:
    for r in csv.DictReader(f):
        if r["map50"] and float(r["map50"]) == 0.0:
            print("Dropping broken row:", r["label"])
            continue
        rows[r["label"]] = r  # a repeated label keeps the latest run

lines = [
    "| Run | Device | ms/img | FPS | mAP50 | mAP50-95 |",
    "|---|---|---|---|---|---|",
]
for r in rows.values():
    dev = "GPU" if r["device"] != "cpu" else "CPU"
    lines.append(f"| {r['label']} | {dev} | {r['ms_per_img']} | {r['fps']} "
                 f"| {r['map50'] or '-'} | {r['map50_95'] or '-'} |")

DST.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print("\nSaved", DST)