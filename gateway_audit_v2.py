#!/usr/bin/env python3
"""Audit candidate EI/IE gateways for the Baltimore network.

Why this exists
---------------
The demand rebuild maps every external zone (>= 600) to the nearest of
the 15 EE highway crossings, so all EI/IE legs (141,144 peak and
193,681 warmup in the full-demand run) enter or leave through 15 nodes
per direction. Several crossings get 2-5x their link capacity and
gridlock for hours. This script measures what a proper EI/IE gateway
set could look like, without rebuilding anything.

What it does
------------
1. Finds candidate boundary crossings from topology alone: nodes whose
   only neighbor(s) sit on one road stub, meaning a pure entry (no
   incoming links), a pure exit (no outgoing links), or a two-way
   dead end (one undirected neighbor). Cul-de-sacs share that shape,
   so candidates must touch a meaningful road class (motorway through
   tertiary by default), and the report shows distance to the nearest
   zone centroid so interior stubs stand out from true boundary ones.
2. Checks a possibly better option first. The network extends well
   past the 599-zone system (it reaches Washington), so many
   "external" trip ends may actually sit on network streets. For each
   external zone median in audit/zone_mapping_audit.csv, the script
   measures the distance to the nearest network node, weighted by
   leg ends. External ends within snapping distance don't need a
   gateway at all; they can load at distributed real endpoints like
   internal trips do.
3. Estimates gateway loads two ways for the demand that does need a
   crossing: nearest-candidate (the current method, bigger set) and
   capacity-aware (nearest first, but no crossing takes more than a
   target share of its hourly capacity before demand spills to the
   next candidate). Peak and warmup run separately, split into entry
   and exit using the EI/IE direction shares from the demand files.

Caveats, stated plainly: zone medians stand in for real trip-end
coordinates, because endpoint_samples.csv leaves the external end
blank. Capacity here is the crossing link's own capacity, with no
allowance for internal traffic using the same link, so treat the
target utilization as generous. Both caveats shrink in the real
rebuild, which has per-leg coordinates.

Usage (lab machine, repo root):
  python gateway_audit.py
  python gateway_audit.py --root baltimore_files --target-util 0.7

Outputs gateway_audit_candidates.csv and gateway_audit_loads.csv in
--out-dir (default: current folder), and prints the summary. Stdlib
only, read-only apart from those two CSVs.
"""

import argparse
import collections
import csv
import math
import os
import sys

CLASSES = ["motorway", "trunk", "primary", "secondary", "tertiary",
           "unclassified", "residential", "connector", "service"]
RANK = {c: i for i, c in enumerate(CLASSES)}
MI_LAT = 69.0
MI_LON = 53.0  # at Baltimore's latitude, matches rebuild code


def dist_mi(a, b):
    return math.hypot((a[0] - b[0]) * MI_LON, (a[1] - b[1]) * MI_LAT)


def fnum(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def inum(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


class Grid:
    """Tiny spatial index so nearest-node queries stay fast."""

    def __init__(self, points, cell_mi=2.0):
        self.cell = cell_mi
        self.buckets = collections.defaultdict(list)
        self.points = points  # id -> (lon, lat)
        for pid, xy in points.items():
            self.buckets[self._key(xy)].append(pid)

    def _key(self, xy):
        return (int(xy[0] * MI_LON // self.cell),
                int(xy[1] * MI_LAT // self.cell))

    def nearest(self, xy, k=1, max_ring=40):
        cx, cy = self._key(xy)
        found = []
        for ring in range(max_ring + 1):
            for dx in range(-ring, ring + 1):
                for dy in range(-ring, ring + 1):
                    if max(abs(dx), abs(dy)) != ring:
                        continue
                    for pid in self.buckets.get((cx + dx, cy + dy), []):
                        found.append((dist_mi(xy, self.points[pid]), pid))
            # Everything unsearched is at least ring*cell away, so we
            # can stop once k finds beat that bound.
            if len(found) >= k:
                found.sort()
                if found[k - 1][0] <= ring * self.cell:
                    return found[:k]
        if len(found) < k:
            # Far outside the grid (external zones can be 100+ mi away):
            # brute force over all points.
            found = [(dist_mi(xy, p), pid) for pid, p in self.points.items()]
        found.sort()
        return found[:k]


def read_network(root):
    nodes, centroids = {}, {}
    path = os.path.join(root, "network", "input_node.csv")
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            nid = inum(row.get("node_id"))
            lon = fnum(row.get("lon") or row.get("x_coord"), None)
            lat = fnum(row.get("lat") or row.get("y_coord"), None)
            if nid is None or lon is None or lat is None:
                continue
            nodes[nid] = (lon, lat)
            zid = inum(row.get("zone_id"))
            if zid and 1 <= zid <= 405:
                centroids.setdefault(zid, (lon, lat))
    out_links = collections.defaultdict(list)
    in_links = collections.defaultdict(list)
    path = os.path.join(root, "network", "input_link.csv")
    n = 0
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            u, v = inum(row.get("from_node_id")), inum(row.get("to_node_id"))
            if u is None or v is None:
                continue
            n += 1
            cls = (row.get("link_type_name") or "").strip().lower()
            link = {"u": u, "v": v, "cls": cls,
                    "name": (row.get("name") or "").strip(),
                    "lanes": fnum(row.get("number_of_lanes"), 1),
                    "cap": fnum(row.get("number_of_lanes"), 1)
                    * fnum(row.get("lane_capacity_in_vhc_per_hour"), 1800),
                    "length": fnum(row.get("length"))}
            out_links[u].append(link)
            in_links[v].append(link)
    print("network: %d nodes, %d links, %d zone centroids"
          % (len(nodes), n, len(centroids)))
    return nodes, centroids, out_links, in_links


def find_candidates(nodes, centroids, out_links, in_links, min_class):
    """Boundary stubs: pure entry, pure exit, or two-way dead end."""
    cent_grid = Grid(centroids) if centroids else None
    cands = {}
    for nid, xy in nodes.items():
        outs, ins = out_links.get(nid, []), in_links.get(nid, [])
        neighbors = {l["v"] for l in outs} | {l["u"] for l in ins}
        if not neighbors:
            continue
        if ins and outs and len(neighbors) > 1:
            continue  # ordinary interior node
        links = outs + ins
        best = min(links, key=lambda l: RANK.get(l["cls"], 99))
        if RANK.get(best["cls"], 99) > RANK[min_class]:
            continue
        kind = ("entry" if not ins else "exit" if not outs else "both")
        near = cent_grid.nearest(xy) if cent_grid else []
        cands[nid] = {
            "node": nid, "lon": xy[0], "lat": xy[1], "kind": kind,
            "cls": best["cls"], "name": best["name"],
            "entry_cap": sum(l["cap"] for l in outs),
            "exit_cap": sum(l["cap"] for l in ins),
            "lanes_out": sum(l["lanes"] for l in outs),
            "lanes_in": sum(l["lanes"] for l in ins),
            "dist_centroid_mi": near[0][0] if near else -1,
            "nearest_zone": near[0][1] if near else "",
            "stub_links": len(links),
        }
    return cands


def read_external_zones(root):
    path = os.path.join(root, "audit", "zone_mapping_audit.csv")
    if not os.path.exists(path):
        print("no %s -- candidate audit only, no load estimates" % path)
        return []
    zones = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if (row.get("kind") or "").strip() != "external":
                continue
            peak = fnum(row.get("leg_ends_peak"))
            warm = fnum(row.get("leg_ends_warmup"))
            if peak + warm <= 0:
                continue
            zones.append({"zone": inum(row.get("zone_id")),
                          "xy": (fnum(row.get("median_lon")),
                                 fnum(row.get("median_lat"))),
                          "peak": peak, "warmup": warm,
                          "old_entry": row.get("entry_crossing"),
                          "old_exit": row.get("exit_crossing")})
    print("external zones with in-window leg ends: %d "
          "(peak %.0f ends, warmup %.0f)"
          % (len(zones), sum(z["peak"] for z in zones),
             sum(z["warmup"] for z in zones)))
    return zones


def direction_split(root):
    """EI share of EI/IE legs, from the demand files when present."""
    splits = {}
    for window, name in (("peak", "ei_ie_od_distribution.csv"),
                         ("warmup", "warmup_ei_ie_od_distribution.csv")):
        path = os.path.join(root, "demand", name)
        ei = ie = 0.0
        if os.path.exists(path):
            with open(path, newline="", encoding="utf-8-sig") as fh:
                for row in csv.DictReader(fh):
                    d = (row.get("direction") or "").strip().upper()
                    if d == "EI":
                        ei += fnum(row.get("share"))
                    elif d == "IE":
                        ie += fnum(row.get("share"))
        splits[window] = ei / (ei + ie) if ei + ie else 0.53
    return splits


def assign(zones, cands, window, ei_share, target, capacity_aware,
           max_dist_mi):
    """Loads per candidate node. Returns (loads, unplaced, dist_wtd)."""
    pools = {}
    for direction, cap_key in (("entry", "entry_cap"),
                               ("exit", "exit_cap")):
        pool = {n: c for n, c in cands.items() if c[cap_key] > 0}
        pools[direction] = (pool, Grid({n: (c["lon"], c["lat"])
                                        for n, c in pool.items()}),
                            cap_key)
    loads = collections.Counter()
    unplaced = 0.0
    dist_wtd = 0.0
    placed = 0.0
    # Biggest zones first, so capacity-aware spilling moves small
    # zones to farther crossings rather than splitting big ones oddly.
    for zone in sorted(zones, key=lambda z: -z[window]):
        for direction, frac in (("entry", ei_share),
                                ("exit", 1 - ei_share)):
            demand = zone[window] * frac
            if demand <= 0:
                continue
            pool, grid, cap_key = pools[direction]
            near = [(d, n) for d, n in grid.nearest(zone["xy"], k=25)
                    if d <= max_dist_mi]
            if not near:
                unplaced += demand
                continue
            if not capacity_aware:
                d, n = near[0]
                loads[(n, direction)] += demand
                dist_wtd += d * demand
                placed += demand
                continue
            left = demand
            for d, n in near:
                room = pool[n][cap_key] * target - loads[(n, direction)]
                take = min(left, max(room, 0.0))
                if take > 0:
                    loads[(n, direction)] += take
                    dist_wtd += d * take
                    placed += take
                    left -= take
                if left <= 0:
                    break
            if left > 0:  # every nearby crossing is full: overflow
                d, n = near[0]
                loads[(n, direction)] += left
                loads[("OVERFLOW", direction)] += left
                dist_wtd += d * left
                placed += left
    return loads, unplaced, (dist_wtd / placed if placed else 0)


def summarize(label, loads, cands, unplaced, mean_dist):
    rows = []
    for (node, direction), load in loads.items():
        if node == "OVERFLOW":
            continue
        cap = cands[node]["entry_cap" if direction == "entry"
                          else "exit_cap"]
        rows.append((load / cap if cap else 9e9, load, cap, node,
                     direction, cands[node]["cls"], cands[node]["name"]))
    rows.sort(reverse=True)
    over = [r for r in rows if r[0] > 1.0]
    print("\n%s: %d crossings used, %d over capacity, "
          "%.0f legs unplaced, mean assignment distance %.1f mi"
          % (label, len(rows), len(over), unplaced, mean_dist))
    for util, load, cap, node, direction, cls, name in rows[:12]:
        print("  node %-8s %-5s %-9s load %7.0f cap %6.0f util %.2f  %s"
              % (node, direction, cls, load, cap, util, name[:40]))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default="baltimore_files")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--min-class", default="tertiary",
                    choices=CLASSES,
                    help="weakest road class that counts as a gateway")
    ap.add_argument("--snap-mi", type=float, default=1.0,
                    help="external ends this close to a node could "
                         "load directly (default 1.0, matches rebuild)")
    ap.add_argument("--target-util", type=float, default=0.8,
                    help="capacity-aware target utilization")
    ap.add_argument("--max-dist-mi", type=float, default=25.0,
                    help="farthest a zone may look for a crossing")
    args = ap.parse_args(argv)

    nodes, centroids, out_links, in_links = read_network(args.root)
    cands = find_candidates(nodes, centroids, out_links, in_links,
                            args.min_class)
    by = collections.Counter((c["cls"], c["kind"]) for c in cands.values())
    print("\ncandidate boundary stubs (class >= %s): %d"
          % (args.min_class, len(cands)))
    for cls in CLASSES:
        kinds = {k: by.get((cls, k), 0) for k in ("entry", "exit", "both")}
        if sum(kinds.values()):
            caps = [c for c in cands.values() if c["cls"] == cls]
            print("  %-10s entry %4d exit %4d both %4d   "
                  "entry cap/hr %8.0f  exit cap/hr %8.0f"
                  % (cls, kinds["entry"], kinds["exit"], kinds["both"],
                     sum(c["entry_cap"] for c in caps),
                     sum(c["exit_cap"] for c in caps)))
    far = [c for c in cands.values() if c["dist_centroid_mi"] > 3]
    print("  of these, %d sit >3 mi from the nearest zone centroid "
          "(likelier true boundary; interior stubs sit close in)"
          % len(far))

    zones = read_external_zones(args.root)
    load_rows = []
    if zones:
        grid = Grid(nodes)
        print("\nexternal zone medians vs the network itself "
              "(weighted by leg ends):")
        for window in ("peak", "warmup"):
            total = sum(z[window] for z in zones)
            bands = collections.Counter()
            for z in zones:
                d = grid.nearest(z["xy"])[0][0]
                z["dist_node"] = d
                for edge in (0.5, 1, 2, 5, 10, 999):
                    if d <= edge:
                        bands[edge] += z[window]
                        break
            run = 0.0
            parts = []
            for edge in (0.5, 1, 2, 5, 10, 999):
                run += bands[edge]
                label = ">10" if edge == 999 else "<=%.4g" % edge
                parts.append("%s mi: %.1f%% cum" % (label, 100 * run / total)
                             if edge != 999 else
                             ">10 mi: %.1f%%" % (100 * bands[edge] / total))
            print("  %-6s %s" % (window, " | ".join(parts)))
        print("  Ends within %.1f mi could snap to real streets in the "
              "rebuild;\n  the load estimates below still route ALL "
              "external demand through\n  gateways, so they are the "
              "pessimistic case." % args.snap_mi)

        splits = direction_split(args.root)
        for window in ("peak", "warmup"):
            for aware in (False, True):
                loads, unplaced, mean_d = assign(
                    zones, cands, window, splits[window],
                    args.target_util, aware, args.max_dist_mi)
                label = "%s %s" % (window, "capacity-aware (target %.0f%%)"
                                   % (100 * args.target_util) if aware
                                   else "nearest only")
                for util, load, cap, node, direction, cls, name in \
                        summarize(label, loads, cands, unplaced, mean_d):
                    load_rows.append([window,
                                      "capacity" if aware else "nearest",
                                      node, direction, cls, name,
                                      round(load, 1), cap, round(util, 3)])

    os.makedirs(args.out_dir, exist_ok=True)
    cand_path = os.path.join(args.out_dir, "gateway_audit_candidates.csv")
    fields = ["node", "kind", "cls", "name", "lon", "lat", "entry_cap",
              "exit_cap", "lanes_out", "lanes_in", "dist_centroid_mi",
              "nearest_zone", "stub_links"]
    with open(cand_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(fields)
        for c in sorted(cands.values(),
                        key=lambda c: (RANK.get(c["cls"], 99),
                                       -c["dist_centroid_mi"])):
            w.writerow([round(c[f], 4) if isinstance(c[f], float)
                        else c[f] for f in fields])
    print("\nwrote %s (%d candidates)" % (cand_path, len(cands)))
    if load_rows:
        load_path = os.path.join(args.out_dir, "gateway_audit_loads.csv")
        with open(load_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["window", "method", "node", "direction", "cls",
                        "name", "load", "capacity", "utilization"])
            w.writerows(load_rows)
        print("wrote %s (%d rows)" % (load_path, len(load_rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
