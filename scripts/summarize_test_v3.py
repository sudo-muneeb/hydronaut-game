#!/usr/bin/env python3
"""Per-configuration summary of a test_summary.csv written by `analyze_experiments_v3.py test`:
mean paired reward difference vs the heuristic over the training seeds, spread, and in how many seeds the
95 % bootstrap CI is entirely positive. Usage: summarize_test_v3.py test_summary.csv [...]"""
import csv, sys, re, numpy as np
from collections import defaultdict
agg = defaultdict(lambda: defaultdict(list))
for path in sys.argv[1:]:
    for r in csv.DictReader(open(path)):
        m = re.match(r"(.+)_s\d+$", r["policy"])
        if not m: continue
        agg[m.group(1)][int(r["level"])].append(r)
print("| configuration | level | seeds | mean paired Δ reward (sd over seeds) | seeds with 95% CI > 0 | mean Δ frames | mean Δ treasures | mean reward |")
print("|---|---|---|---|---|---|---|---|")
for cfg in sorted(agg):
    for l in (1, 2, 3):
        rs = agg[cfg][l]
        d = np.array([float(r["diff_mean"]) for r in rs]); lo = np.array([float(r["diff_ci_boot_lo"]) for r in rs])
        print(f"| {cfg} | {l} | {len(rs)} | {d.mean():+.1f} ({d.std():.1f}) | {int((lo > 0).sum())}/{len(rs)} | "
              f"{np.mean([float(r['frames_diff_mean']) for r in rs]):+.0f} | {np.mean([float(r['treasures_diff_mean']) for r in rs]):+.2f} | {np.mean([float(r['reward_mean']) for r in rs]):.1f} |")
