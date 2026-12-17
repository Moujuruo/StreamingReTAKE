"""Aggregate change-concentration records (rebuttal C5)."""
import glob
import json
import statistics as st
import sys
from collections import defaultdict

out = sys.argv[1]
rows = []
for f in glob.glob(f"{out}/records_shard*.jsonl"):
    rows += [json.loads(l) for l in open(f) if l.strip()]
seen, uniq = set(), []
for r in rows:
    if r["path"] in seen or "top20_share" not in r:
        continue
    seen.add(r["path"])
    uniq.append(r)
by = defaultdict(list)
for r in uniq:
    by[r["source"]].append(r)
by["ALL"] = uniq


def ci(xs):
    m = st.mean(xs)
    se = st.pstdev(xs) / len(xs) ** 0.5
    return m, 1.96 * se


print(f"{'source':>15} {'videos':>6} {'mean frames':>11} {'top10%':>14} {'top20%':>14} {'top30%':>14} {'>50% (top20)':>12}")
for s, rs in by.items():
    fr = st.mean(r["frames"] for r in rs)
    cells = []
    for k in ("top10_share", "top20_share", "top30_share"):
        m, h = ci([100 * r[k] for r in rs])
        cells.append(f"{m:6.1f} ± {h:4.1f}")
    frac = 100 * sum(r["top20_share"] > 0.5 for r in rs) / len(rs)
    print(f"{s:>15} {len(rs):>6} {fr:>11.0f} {cells[0]:>14} {cells[1]:>14} {cells[2]:>14} {frac:>11.1f}%")
errs = [r for r in rows if "error" in r]
print(f"errors: {len(errs)}")
