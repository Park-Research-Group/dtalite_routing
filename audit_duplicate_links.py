"""Audit duplicate directed links in the Baltimore network.

Groups input_link.csv rows by (from_node_id, to_node_id) and reports
how many duplicate pairs exist, whether duplicates are identical or
differ in length/speed/capacity/lanes/road class, and examples.
That distinguishes OSM artifacts (identical rows) from parallel
carriageways or turn pockets (differing attributes).

Usage:
    python audit_duplicate_links.py baltimore_files/network/input_link.csv
"""

import csv
import sys
from collections import Counter, defaultdict

COMPARE = ["length_in_mile", "free_speed", "capacity", "number_of_lanes",
           "link_type", "road_class", "name"]


def main(argv=None):
    argv = argv or sys.argv[1:]
    path = argv[0] if argv else "input_link.csv"
    groups = defaultdict(list)
    total = 0
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fields = [c for c in COMPARE if c in (reader.fieldnames or [])]
        for row in reader:
            total += 1
            try:
                key = (int(float(row["from_node_id"])),
                       int(float(row["to_node_id"])))
            except (KeyError, ValueError):
                continue
            groups[key].append(row)

    dups = {k: v for k, v in groups.items() if len(v) > 1}
    extra = sum(len(v) - 1 for v in dups.values())
    print("link rows: %d  distinct directed node pairs: %d"
          % (total, len(groups)))
    print("duplicate node pairs: %d  extra rows: %d"
          % (len(dups), extra))
    print("multiplicity histogram: %s"
          % dict(sorted(Counter(len(v) for v in dups.values()).items())))

    identical = 0
    differ = Counter()
    examples = []
    for key, rows in dups.items():
        sigs = {tuple(r.get(f, "") for f in fields) for r in rows}
        if len(sigs) == 1:
            identical += 1
        else:
            for f in fields:
                if len({r.get(f, "") for r in rows}) > 1:
                    differ[f] += 1
            if len(examples) < 10:
                examples.append((key, rows))
    print("duplicate pairs identical on %s: %d" % (fields, identical))
    print("duplicate pairs differing, by field: %s" % dict(differ))

    class_counter = Counter()
    for rows in dups.values():
        class_counter[rows[0].get("road_class", "?")] += 1
    print("duplicate pairs by road_class of first row: %s"
          % dict(class_counter.most_common()))

    for key, rows in examples:
        print("\n%s -> %s:" % key)
        for r in rows:
            print("   " + ", ".join(
                "%s=%s" % (f, r.get(f, "")) for f in fields))
    return 0


if __name__ == "__main__":
    sys.exit(main())
