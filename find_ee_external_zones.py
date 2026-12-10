"""Find the exact endpoint NODES of the interstates on this network.

Eli's method: the EE OD pairs are the endpoints of the interstates (the
limited-access through-routes) in the link list. This script finds the
exact node at each endpoint, not just the zone.

Usage:
    python find_ee_external_zones.py <folder>

<folder> is a folder with input_link.csv and input_node.csv
(e.g. baltimore_base_input_files). Stdlib only; the big CSVs are streamed.

Method:
  - take links whose link_type_name is motorway or trunk (the
    limited-access / high-capacity through-routes)
  - collect the lat/lon of their from/to nodes (from input_node.csv)
  - compute the convex hull of those node coords: this is the outer
    edge of the through-route network
  - the endpoint nodes are the motorway/trunk nodes on/near that hull
    (within 1.0 mi). A node ON the hull is the literal end of the
    through-route network in that direction.
  - group those nodes by nearest zone centroid, and for each zone report
    the single endpoint node: the boundary node in that zone closest to
    the hull (i.e. most on the network edge), with its node_id, lon/lat,
    zone, and sector. All boundary node ids in that zone are also listed
    so you can see whether a zone holds one crossing or several.

Caveat: the link file does not label interstates by route number
(names are proper names like "Baltimore Beltway", no I-95 shield), so
the script cannot name which interstate each endpoint belongs to. It
gives the exact node id and the sector; the highway follows from the
location (north sector = I-83 / I-95 north, west = I-70, and so on).

Output is printed to the console (CRLF). No files are written.
"""

import argparse
import csv
import math
import os
import sys
from collections import defaultdict

THROUGH_TYPES = ("motorway", "trunk")
BAND_MI = 1.0


def _clean(v):
    return (v or "").strip()


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def convex_hull(points):
    """Andrew's monotone chain. points: iterable of (lon, lat)."""
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def seg_dist_mi(px, py, ax, ay, bx, by):
    """Distance in miles from point to a segment (equirect approx)."""
    kx = math.cos(math.radians(py))
    ax2 = ax * kx
    bx2 = bx * kx
    px2 = px * kx
    dx = bx2 - ax2
    dy = by - ay
    L2 = dx * dx + dy * dy
    if L2 == 0:
        return math.hypot(px2 - ax2, py - ay) * 69.0
    t = max(0.0, min(1.0, ((px2 - ax2) * dx + (py - ay) * dy) / L2))
    cx = ax2 + t * dx
    cy = ay + t * dy
    return math.hypot(px2 - cx, py - cy) * 69.0


def hull_dist_mi(lon, lat, hull):
    return min(
        seg_dist_mi(lon, lat, hull[i][0], hull[i][1],
                    hull[(i + 1) % len(hull)][0], hull[(i + 1) % len(hull)][1])
        for i in range(len(hull))
    )


def sector(lon, lat, clon, clat):
    dx = (lon - clon) * math.cos(math.radians(clat))
    dy = lat - clat
    ang = math.degrees(math.atan2(dx, dy)) % 360
    names = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return names[int((ang + 22.5) // 45) % 8], ang


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", help="folder with input_link.csv and input_node.csv")
    args = ap.parse_args(argv)
    folder = args.folder

    # --- nodes: node_id -> (lon, lat); zone centroids ---
    node_path = os.path.join(folder, "input_node.csv")
    if not os.path.isfile(node_path):
        print("input_node.csv: NOT FOUND in %s" % folder)
        return 1
    node_xy = {}
    centroids = []  # (zone_id, lon, lat)
    n_nodes = 0
    with open(node_path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            n_nodes += 1
            nid = _clean(row.get("node_id"))
            lon = _f(row.get("lon"))
            lat = _f(row.get("lat"))
            if not nid or lon is None or lat is None:
                continue
            node_xy[nid] = (lon, lat)
            zid = _clean(row.get("zone_id"))
            if zid and zid not in ("0", "0.0"):
                try:
                    centroids.append((int(float(zid)), lon, lat))
                except ValueError:
                    pass
    print("nodes: %d rows, %d with coords, %d zone centroids"
          % (n_nodes, len(node_xy), len(centroids)))
    if not centroids:
        print("no zone centroids found (zone_id column empty/zero?) -- cannot map to zones")
        return 1

    # --- links: motorway/trunk node coords ---
    link_path = os.path.join(folder, "input_link.csv")
    if not os.path.isfile(link_path):
        print("input_link.csv: NOT FOUND in %s" % folder)
        return 1
    through = []  # (lon, lat, node_id)
    n_links = 0
    n_through = 0
    n_missing = 0
    with open(link_path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            n_links += 1
            lt = _clean(row.get("link_type_name")).lower()
            if lt not in THROUGH_TYPES:
                continue
            n_through += 1
            for key in ("from_node_id", "to_node_id"):
                nid = _clean(row.get(key))
                xy = node_xy.get(nid)
                if xy is None:
                    n_missing += 1
                    continue
                through.append((xy[0], xy[1], nid))
    print("links: %d rows, %d motorway/trunk, %d node lookups missed"
          % (n_links, n_through, n_missing))
    if not through:
        print("no motorway/trunk link nodes found")
        return 1

    # --- hull of through-route nodes; boundary band ---
    hull = convex_hull([(lon, lat) for lon, lat, _ in through])
    print("through-route node coords: %d, hull vertices: %d"
          % (len(through), len(hull)))
    clon = sum(c[0] for c in centroids) / len(centroids)
    clat = sum(c[1] for c in centroids) / len(centroids)

    def nearest_zone(lon, lat):
        best = None
        bestd = 1e9
        for zid, zlon, zlat in centroids:
            d = math.hypot((lon - zlon) * 53.0, (lat - zlat) * 69.0)
            if d < bestd:
                bestd = d
                best = zid
        return best, bestd

    # boundary-band nodes grouped by nearest zone
    zone_nodes = defaultdict(list)  # zone -> [(node_id, lon, lat, hull_dist, zone_dist)]
    for lon, lat, nid in through:
        d = hull_dist_mi(lon, lat, hull)
        if d <= BAND_MI:
            zid, zd = nearest_zone(lon, lat)
            zone_nodes[zid].append((nid, lon, lat, d, zd))
    print("through-route nodes within %.1f mi of hull: %d"
          % (BAND_MI, sum(len(v) for v in zone_nodes.values())))
    print("")
    print("endpoint nodes (one per zone: the boundary node closest to the hull):")
    for zid in sorted(zone_nodes):
        nodes = zone_nodes[zid]
        # endpoint = boundary node in this zone closest to the hull
        ep = min(nodes, key=lambda t: t[3])
        s, ang = sector(ep[1], ep[2], clon, clat)
        all_ids = sorted(set(n[0] for n in nodes))
        print("  zone %3d | sector %2s (%5.1f deg) | endpoint node %s | "
              "lon %.4f lat %.4f (%.2f mi to hull, %.2f mi to zone centroid)"
              % (zid, s, ang, ep[0], ep[1], ep[2], ep[3], ep[4]))
        print("          boundary nodes in this zone (%d): %s"
              % (len(all_ids), ", ".join(all_ids)))
    print("")
    print("unique external zones: %d" % len(zone_nodes))
    print("paste this output back and I will build the EE OD pair list")
    print("(zone pairs + the exact origin/destination node for each end).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
