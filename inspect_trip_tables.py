#!/usr/bin/env python3
"""Inspect the raw UMD trip tables on the lab machine.

Finds IntraflowTrips / InflowTrips / OutflowTrips CSVs and the
zoneSystem_ThreeCounties file under a root folder, then reports for
each: size, header, row count, first rows, value counts for likely
categorical columns (mode, purpose, ...), and ranges for likely
numeric columns (zones, departure time, expansion weight). Streams
rows, so multi-GB files are fine.

Usage:
  python inspect_trip_tables.py "D:\\Key Bridge Code\\Proposed system all"
"""

import csv
import os
import sys
from collections import Counter

PATTERNS = ("intraflow", "inflow", "outflow", "zonesystem",
            "zone_system", "threecounties", "three_counties")
CAT_HINTS = ("mode", "purpose", "type", "class", "vehicle", "driver",
             "occupancy", "period", "tod", "direction", "flow")
NUM_HINTS = ("zone", "taz", "depart", "time", "hour", "weight",
             "expansion", "factor", "sample", "distance", "duration")
MAX_DISTINCT = 40


def find_files(root):
    hits = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            low = name.lower()
            if any(p in low for p in PATTERNS):
                hits.append(os.path.join(dirpath, name))
    return sorted(hits)


def inspect_csv(path):
    print("\n=== %s (%.1f MB) ===" % (path, os.path.getsize(path) / 1e6))
    with open(path, newline="", encoding="utf-8-sig",
              errors="replace") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            print("  empty file")
            return
        print("  columns (%d): %s" % (len(header), header))
        cat_cols = [i for i, h in enumerate(header)
                    if any(k in h.lower() for k in CAT_HINTS)]
        num_cols = [i for i, h in enumerate(header)
                    if any(k in h.lower() for k in NUM_HINTS)]
        counters = {i: Counter() for i in cat_cols}
        overflow = set()
        ranges = {i: [None, None] for i in num_cols}
        n = 0
        first_rows = []
        for row in reader:
            n += 1
            if n <= 3:
                first_rows.append(row)
            for i in cat_cols:
                if i < len(row) and i not in overflow:
                    counters[i][row[i]] += 1
                    if len(counters[i]) > MAX_DISTINCT:
                        overflow.add(i)
            for i in num_cols:
                if i < len(row):
                    try:
                        v = float(row[i])
                    except ValueError:
                        continue
                    lo, hi = ranges[i]
                    ranges[i] = [v if lo is None else min(lo, v),
                                 v if hi is None else max(hi, v)]
        print("  rows: %d" % n)
        for r in first_rows:
            print("  row: %s" % r)
        for i in cat_cols:
            if i in overflow:
                print("  %s: >%d distinct values" % (header[i],
                                                     MAX_DISTINCT))
            else:
                print("  %s: %s" % (header[i],
                                     counters[i].most_common(15)))
        for i in num_cols:
            print("  %s range: %s .. %s"
                  % (header[i], ranges[i][0], ranges[i][1]))


def main(argv=None):
    if len(argv) < 2:
        print(__doc__)
        return 1
    root = argv[1]
    if not os.path.isdir(root):
        print("not a folder: %s" % root)
        return 1
    hits = find_files(root)
    print("found %d matching file(s) under %s" % (len(hits), root))
    for path in hits:
        print("  %s (%.1f MB)" % (path, os.path.getsize(path) / 1e6))
    for path in hits:
        if path.lower().endswith((".csv", ".txt")):
            try:
                inspect_csv(path)
            except Exception as exc:  # keep going on odd files
                print("\n=== %s ===\n  inspect failed: %r" % (path, exc))
        else:
            print("\n=== %s ===\n  non-CSV, not inspected (note the "
                  "extension)" % path)
    print("\npaste this whole output back")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
