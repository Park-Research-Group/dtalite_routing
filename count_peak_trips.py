#!/usr/bin/env python3
"""Count peak-hour auto-driver trips in the raw UMD trip tables.

Checks whether Halbert's 276,757 peak agents reproduce as
Intraflow + mode=autoDriver + departure 1020-1079, and quantifies
the Inflow/Outflow (external-internal) peak demand that was dropped.
Also reports zone ranges and how many Inflow destinations / Outflow
origins fall inside the 405-zone network.

Usage:
  python count_peak_trips.py "D:\\Key Bridge Code\\Proposed system all"
"""

import csv
import os
import sys
from collections import Counter

FILES = ("IntraflowTrips.csv", "InflowTrips.csv", "OutflowTrips.csv")


def main(argv=None):
    if len(argv) < 2:
        print(__doc__)
        return 1
    root = argv[1]
    for name in FILES:
        path = os.path.join(root, name)
        if not os.path.isfile(path):
            print("%s: NOT FOUND" % name)
            continue
        n = 0
        auto = 0
        peak = 0            # autoDriver, dep 1020-1079
        warm = 0            # autoDriver, dep 960-1019
        peak_intra = 0      # peak and origin zone == dest zone
        peak_both405 = 0    # peak and both zones in 1..405
        hour_hist = Counter()
        oz_min = oz_max = dz_min = dz_max = None
        dist_sum = 0.0
        dist_n = 0
        with open(path, newline="", encoding="utf-8-sig",
                  errors="replace") as fh:
            for row in csv.DictReader(fh):
                n += 1
                try:
                    oz = int(float(row["origin"]))
                    dz = int(float(row["destination"]))
                    dep = float(row["departure_time"])
                except (TypeError, ValueError, KeyError):
                    continue
                oz_min = oz if oz_min is None else min(oz_min, oz)
                oz_max = oz if oz_max is None else max(oz_max, oz)
                dz_min = dz if dz_min is None else min(dz_min, dz)
                dz_max = dz if dz_max is None else max(dz_max, dz)
                if row.get("mode") != "autoDriver":
                    continue
                auto += 1
                hour_hist[int(dep // 60)] += 1
                if 1020 <= dep <= 1079:
                    peak += 1
                    if oz == dz:
                        peak_intra += 1
                    if 1 <= oz <= 405 and 1 <= dz <= 405:
                        peak_both405 += 1
                    try:
                        dist_sum += float(row["distance"])
                        dist_n += 1
                    except (TypeError, ValueError):
                        pass
                elif 960 <= dep <= 1019:
                    warm += 1
        print("\n%s: %d rows, %d autoDriver" % (name, n, auto))
        print("  origin zones %s..%s, dest zones %s..%s"
              % (oz_min, oz_max, dz_min, dz_max))
        print("  autoDriver dep 17:00-17:59 (1020-1079): %d" % peak)
        print("    intrazonal (oz==dz): %d; both zones in 1..405: %d"
              % (peak_intra, peak_both405))
        print("  autoDriver dep 16:00-16:59 (960-1019): %d" % warm)
        if dist_n:
            print("  peak mean distance: %.2f (units as in file)"
                  % (dist_sum / dist_n))
        print("  autoDriver by departure hour: %s"
              % sorted(hour_hist.items()))
    print("\nHalbert peak file was 276,757 agents (intrazonal incl.).")
    print("paste this whole output back")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
