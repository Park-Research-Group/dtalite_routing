"""How often does the endpoint-sample cap bind, pair-weighted and
demand-weighted?

Reads demand/endpoint_samples.csv (category, from_zone_id, to_zone_id,
..., weight). Weights within a zone pair sum to that pair's exact leg
count, so the demand share sitting in capped pairs is computable
directly. Usage:

    python cap_stats.py baltimore_files\\demand\\endpoint_samples.csv
"""
import csv
import statistics
import sys
from collections import defaultdict

CAP = 20


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "endpoint_samples.csv"
    pairs = defaultdict(lambda: [0, 0.0])  # (cat, from, to) -> [rows, legs]
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["category"], row["from_zone_id"], row["to_zone_id"])
            pairs[key][0] += 1
            pairs[key][1] += float(row["weight"])

    by_cat = defaultdict(list)
    for (cat, _, _), (rows, legs) in pairs.items():
        by_cat[cat].append((rows, legs))
    by_cat["ALL"] = [v for vals in by_cat.values() for v in vals]

    for cat in sorted(by_cat, key=lambda c: (c == "ALL", c)):
        vals = by_cat[cat]
        capped = [(r, l) for r, l in vals if r >= CAP]
        legs_total = sum(l for _, l in vals)
        legs_capped = sum(l for _, l in capped)
        print(f"{cat}: {len(vals)} zone pairs, {legs_total:,.0f} legs")
        print(f"  pairs at cap {CAP}: {len(capped)} "
              f"({100 * len(capped) / len(vals):.1f}% of pairs)")
        print(f"  demand in capped pairs: {legs_capped:,.0f} legs "
              f"({100 * legs_capped / legs_total:.1f}% of demand)")
        print(f"  samples per pair: mean {statistics.mean(r for r, _ in vals):.2f}, "
              f"median {statistics.median(r for r, _ in vals):.0f}, "
              f"max {max(r for r, _ in vals)}")
        if capped:
            print(f"  capped pairs average {legs_capped / len(capped):,.0f} legs "
                  f"represented by {CAP} samples "
                  f"({legs_capped / len(capped) / CAP:,.1f} legs per sample)")


if __name__ == "__main__":
    main()
