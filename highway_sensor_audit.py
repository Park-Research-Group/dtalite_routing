"""Highway + sensor audit for the Baltimore network.

Usage:
    python highway_sensor_audit.py <folder> [--out report.txt]

Reads input_link.csv, input_link_type.csv and input_node.csv from <folder>
(the converter output folder or the raw source folder) and reports:
  - link-type breakdown (from input_link_type.csv) with sensor coverage
  - which links are highways, by three independent rules (road name,
    link-type name, speed/lanes), and how many of them have a
    count_sensor_id / speed_sensor_id (i.e. reported demand/speed data)
  - the most common road names, so the actual highway names are visible
  - the geographic extent (node lat/lon bounding box)
  - if the agent files are present (input_agent_peak_405.csv,
    input_agent_ee_final.csv, input_agent_warmup.csv), row counts and
    departure-time ranges for each, so the background composition is clear

Writes highway_links.csv next to the report (all highway-candidate links
with their sensor ids), and prints the report. Stdlib only; the big CSVs
are streamed, not loaded. Output files use CRLF.
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter

NAME_RE = re.compile(r"^(I|US|MD)[-\s]?\d", re.IGNORECASE)
TYPE_WORDS = ("freeway", "highway", "expressway", "interstate", "motorway")


def _clean(v):
    return (v or "").strip()


def _f(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _i(v, default=0):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def read_link_types(folder):
    """link_type -> link_type_name, from input_link_type.csv (if present)."""
    path = os.path.join(folder, "input_link_type.csv")
    types = {}
    if not os.path.isfile(path):
        return types
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            lt = _clean(row.get("link_type"))
            name = _clean(row.get("link_type_name"))
            if lt:
                types[lt] = name
    return types


def audit_links(folder, link_types):
    """Stream input_link.csv; return stats and the highway link rows."""
    path = os.path.join(folder, "input_link.csv")
    if not os.path.isfile(path):
        return None
    by_type = Counter()
    by_type_name = Counter()
    name_counts = Counter()
    n_links = 0
    n_count_sensor = 0
    n_speed_sensor = 0
    n_both_sensor = 0
    # highway flags (union) and per-rule counts + sensor coverage
    rules = ("name", "type", "attrs")
    rule_n = Counter()
    rule_sensor = Counter()
    highway_rows = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            n_links += 1
            lt = _clean(row.get("link_type"))
            lt_name = _clean(row.get("link_type_name")) or link_types.get(lt, "")
            name = _clean(row.get("name"))
            has_count = bool(_clean(row.get("count_sensor_id")))
            has_speed = bool(_clean(row.get("speed_sensor_id")))
            by_type[lt] += 1
            by_type_name[lt_name] += 1
            if name:
                name_counts[name] += 1
            n_count_sensor += has_count
            n_speed_sensor += has_speed
            n_both_sensor += has_count and has_speed
            is_name = bool(NAME_RE.match(name))
            is_type = any(w in lt_name.lower() for w in TYPE_WORDS)
            is_attrs = _f(row.get("speed_limit")) >= 55 and _i(
                row.get("number_of_lanes")) >= 2
            flags = {"name": is_name, "type": is_type, "attrs": is_attrs}
            if any(flags.values()):
                for r in rules:
                    if flags[r]:
                        rule_n[r] += 1
                        rule_sensor[r] += has_count
                highway_rows.append({
                    "link_id": _clean(row.get("link_id")),
                    "name": name,
                    "link_type": lt,
                    "link_type_name": lt_name,
                    "from_node_id": _clean(row.get("from_node_id")),
                    "to_node_id": _clean(row.get("to_node_id")),
                    "number_of_lanes": _clean(row.get("number_of_lanes")),
                    "speed_limit": _clean(row.get("speed_limit")),
                    "lane_capacity_in_vhc_per_hour": _clean(
                        row.get("lane_capacity_in_vhc_per_hour")),
                    "free_speed": _clean(row.get("free_speed")),
                    "length": _clean(row.get("length")),
                    "count_sensor_id": _clean(row.get("count_sensor_id")),
                    "speed_sensor_id": _clean(row.get("speed_sensor_id")),
                    "has_count_sensor": "1" if has_count else "0",
                    "rule_name": "1" if is_name else "0",
                    "rule_type": "1" if is_type else "0",
                    "rule_attrs": "1" if is_attrs else "0",
                })
    highway_sensor = sum(1 for r in highway_rows if r["has_count_sensor"] == "1")
    return {
        "n_links": n_links,
        "by_type": by_type,
        "by_type_name": by_type_name,
        "name_counts": name_counts,
        "n_count_sensor": n_count_sensor,
        "n_speed_sensor": n_speed_sensor,
        "n_both_sensor": n_both_sensor,
        "rule_n": rule_n,
        "rule_sensor": rule_sensor,
        "n_highway": len(highway_rows),
        "highway_sensor": highway_sensor,
        "highway_rows": highway_rows,
    }


def node_bbox(folder):
    """Min/max lat/lon (and x/y) over input_node.csv, streamed."""
    path = os.path.join(folder, "input_node.csv")
    if not os.path.isfile(path):
        return None
    lat = [None, None]
    lon = [None, None]
    xs = [None, None]
    ys = [None, None]
    n = 0
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            n += 1
            for val, box in ((row.get("lat"), lat), (row.get("lon"), lon),
                             (row.get("x_coord"), xs), (row.get("y_coord"), ys)):
                try:
                    v = float(val)
                except (TypeError, ValueError):
                    continue
                if box[0] is None or v < box[0]:
                    box[0] = v
                if box[1] is None or v > box[1]:
                    box[1] = v
    return {"n": n, "lat": lat, "lon": lon, "x": xs, "y": ys}


def agent_file_stats(folder, fname):
    """Row count, departure range and OD count for one agent file."""
    path = os.path.join(folder, fname)
    if not os.path.isfile(path):
        return None
    n = 0
    dep_min = None
    dep_max = None
    ods = set()
    demand_types = Counter()
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            n += 1
            dep = None
            raw_dep = row.get("departure_time_in_min")
            if raw_dep not in (None, ""):
                try:
                    dep = float(raw_dep)
                except (TypeError, ValueError):
                    dep = None
            if dep is not None:
                dep_min = dep if dep_min is None else min(dep_min, dep)
                dep_max = dep if dep_max is None else max(dep_max, dep)
            ods.add((_clean(row.get("from_zone_id")),
                     _clean(row.get("to_zone_id"))))
            demand_types[_clean(row.get("demand_type"))] += 1
    return {"file": fname, "rows": n, "dep_min": dep_min, "dep_max": dep_max,
            "distinct_ods": len(ods), "demand_types": dict(demand_types)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", help="folder with input_link.csv etc.")
    ap.add_argument("--out", help="report text file (default: print only)")
    args = ap.parse_args(argv)
    folder = args.folder
    lines = []
    lines.append("Highway + sensor audit: %s" % os.path.abspath(folder))

    link_types = read_link_types(folder)
    if link_types:
        lines.append("link types in input_link_type.csv (%d):" % len(link_types))
        for lt in sorted(link_types, key=lambda k: int(k) if k.isdigit() else k):
            lines.append("  %s: %s" % (lt, link_types[lt]))
    else:
        lines.append("input_link_type.csv: NOT FOUND")

    links = audit_links(folder, link_types)
    if links is None:
        lines.append("input_link.csv: NOT FOUND — nothing to audit")
        report = "\r\n".join(lines) + "\r\n"
        print(report)
        return 1
    lines.append("")
    lines.append("links: %d rows" % links["n_links"])
    lines.append("links by link_type_name:")
    for name, c in links["by_type_name"].most_common():
        lines.append("  %-40s %d" % (name or "(blank)", c))
    lines.append("sensor coverage (all links): count_sensor_id on %d, "
                 "speed_sensor_id on %d, both on %d"
                 % (links["n_count_sensor"], links["n_speed_sensor"],
                    links["n_both_sensor"]))
    lines.append("")
    lines.append("highway candidates (union of three rules): %d links, "
                 "%d with a count sensor"
                 % (links["n_highway"], links["highway_sensor"]))
    lines.append("  rule name   (name matches I-/US-/MD- route): %d links, "
                 "%d with count sensor"
                 % (links["rule_n"]["name"], links["rule_sensor"]["name"]))
    lines.append("  rule type   (link_type_name has freeway/highway/"
                 "expressway/interstate): %d links, %d with count sensor"
                 % (links["rule_n"]["type"], links["rule_sensor"]["type"]))
    lines.append("  rule attrs  (speed_limit >= 55 and lanes >= 2): "
                 "%d links, %d with count sensor"
                 % (links["rule_n"]["attrs"], links["rule_sensor"]["attrs"]))
    lines.append("most common road names (top 20):")
    for name, c in links["name_counts"].most_common(20):
        lines.append("  %-40s %d" % (name, c))

    bbox = node_bbox(folder)
    if bbox is not None:
        lines.append("")
        lines.append("nodes: %d rows" % bbox["n"])
        lines.append("  lat %.6f to %.6f, lon %.6f to %.6f"
                     % (bbox["lat"][0], bbox["lat"][1],
                        bbox["lon"][0], bbox["lon"][1]))
        lines.append("  x %.1f to %.1f, y %.1f to %.1f"
                     % (bbox["x"][0], bbox["x"][1], bbox["y"][0], bbox["y"][1]))

    lines.append("")
    lines.append("agent files (if present):")
    for fname in ("input_agent_peak_405.csv", "input_agent_ee_final.csv",
                  "input_agent_warmup.csv"):
        st = agent_file_stats(folder, fname)
        if st is None:
            lines.append("  %s: NOT FOUND" % fname)
        else:
            lines.append("  %s: %d rows, departures %.1f-%.1f min, "
                         "%d distinct ODs, demand_type %s"
                         % (fname, st["rows"], st["dep_min"], st["dep_max"],
                            st["distinct_ods"], json.dumps(st["demand_types"])))

    # highway link list (CSV, CRLF) next to the report / in the folder
    out_csv = os.path.join(folder, "highway_links.csv")
    fields = ["link_id", "name", "link_type", "link_type_name",
              "from_node_id", "to_node_id", "number_of_lanes", "speed_limit",
              "lane_capacity_in_vhc_per_hour", "free_speed", "length",
              "count_sensor_id", "speed_sensor_id", "has_count_sensor",
              "rule_name", "rule_type", "rule_attrs"]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\r\n")
        w.writeheader()
        for r in links["highway_rows"]:
            w.writerow(r)
    lines.append("")
    lines.append("highway link list written: %s (%d rows)"
                 % (out_csv, len(links["highway_rows"])))

    report = "\r\n".join(lines) + "\r\n"
    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            fh.write(report)
        print("report written: %s" % args.out)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
