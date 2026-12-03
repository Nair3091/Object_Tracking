import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path("nuimages-v1.0-mini/sweeps")

groups = defaultdict(list)
for f in ROOT.rglob("*.jpg"):
    log, cam, ts = f.stem.split("__")
    groups[(log, cam)].append(int(ts))

print(f"{sum(len(v) for v in groups.values())} sweep images in {len(groups)} (log, camera) groups\n")
print(f"{'log':<36}{'camera':<18}{'n':>3}  gaps between frames (s)")
for (log, cam), ts in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:15]:
    ts.sort()
    gaps = [(b - a) / 1e6 for a, b in zip(ts, ts[1:])]
    shown = ", ".join(f"{g:.2f}" for g in gaps[:6]) + (" ..." if len(gaps) > 6 else "")
    print(f"{log:<36}{cam:<18}{len(ts):>3}  {shown}")

all_gaps = [(b - a) / 1e6 for ts in groups.values() for a, b in zip(sorted(ts), sorted(ts)[1:])]
if all_gaps:
    print(f"\nall gaps: min={min(all_gaps):.2f}s median={statistics.median(all_gaps):.2f}s "
          f"max={max(all_gaps):.2f}s")