#!/usr/bin/env python3
"""Count return legs and dropped-zone demand in the raw trip tables.

Halbert's peak file used departure_time only. Each row also has
departure_time_return: the return leg of the tour, which is real
traffic in the peak hour that the current demand misses. This counts
autoDriver return legs departing 16:00-17:59 per file, plus the
coordinate extent of trips touching zones 406-599 (dropped upstream)
so we can see whether they fall inside the network area.

Usage:
  python count_return_legs.py "D:\\Key Bridge Code\\Proposed system all"
"""

import csv
import os
import sys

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
        ret_peak = 0       # autoDriver return dep 1020-1079
        ret_warm = 0       # autoDriver return dep 960-1019
        ret_peak_405 = 0   # return peak, both zones in 1..405
        ret_na = 0
        dropped = 0        # peak dep trips touching zones 406-599
        dx = []            # coordinate extent of dropped-zone trip ends
        dy = []
        with open(path, newline="", encoding="utf-8-sig",
                  errors="replace") as fh:
            for row in csv.DictReader(fh):
                if row.get("mode") != "autoDriver":
                    continue
                try:
                    oz = int(float(row["origin"]))
                    dz = int(float(row["destination"]))
                    dep = float(row["departure_time"])
                except (TypeError, ValueError, KeyError):
                    continue
                ret_raw = (row.get("departure_time_return") or "").strip()
                try:
                    ret = float(ret_raw)
                except ValueError:
                    ret = None
                    ret_na += 1
                if ret is not None:
                    if 1020 <= ret <= 1079:
                        ret_peak += 1
                        if 1 <= oz <= 405 and 1 <= dz <= 405:
                            ret_peak_405 += 1
                    elif 960 <= ret <= 1019:
                        ret_warm += 1
                if 1020 <= dep <= 1079 and (406 <= oz <= 599
                                            or 406 <= dz <= 599):
                    dropped += 1
                    for kx, ky in (("originX", "originY"),
                                   ("destinationX", "destinationY")):
                        try:
                            dx.append(float(row[kx]))
                            dy.append(float(row[ky]))
                        except (TypeError, ValueError, KeyError):
                            pass
        print("\n%s (autoDriver only)" % name)
        print("  return legs dep 17:00-17:59: %d (both zones 1..405: %d)"
              % (ret_peak, ret_peak_405))
        print("  return legs dep 16:00-16:59: %d" % ret_warm)
        print("  rows with no return time: %d" % ret_na)
        print("  peak dep trips touching zones 406-599: %d" % dropped)
        if dx:
            print("  their trip-end coords: X %.0f..%.0f, Y %.0f..%.0f"
                  % (min(dx), max(dx), min(dy), max(dy)))
    print("\npaste this whole output back")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
