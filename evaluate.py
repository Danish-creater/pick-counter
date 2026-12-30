"""Compare with manual counts.   python evaluate.py --weights best.pt --truth truth.csv
truth.csv columns: video,items"""
import argparse, csv
from count_video import run

p = argparse.ArgumentParser()
p.add_argument("--weights", required=True); p.add_argument("--truth", required=True)
p.add_argument("--imgsz", type=int, default=480)
a = p.parse_args()
err = total = 0
print(f"{'video':30} {'model':>7} {'manual':>7}")
for row in csv.DictReader(open(a.truth)):
    c = run(a.weights, row["video"], imgsz=a.imgsz)
    print(f"{row['video'][-30:]:30} {c.items:>7} {row['items']:>7}")
    err += abs(c.items - int(row["items"])); total += int(row["items"])
print(f"Item count error: {err} of {total} ({100 * err / max(total, 1):.1f}%)")
