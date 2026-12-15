"""Analyze directed connectivity of the Baltimore network and the
choice-set fallbacks from the last rebuild.

Reads baltimore_files/network/input_link.csv + input_node.csv and the
audit files in baltimore_files/audit/, then reports:
  - strongly connected components (SCC) of the usable directed graph
  - how many nodes/zones sit outside the largest SCC
  - zone 139 in detail (centroid, connectors, reachability)
  - fallback / zero-path pairs grouped by origin zone and reason

Usage:
    python analyze_connectivity.py --data-dir baltimore_files
"""

import argparse
import csv
import os
import sys
from collections import Counter, defaultdict

sys.setrecursionlimit(1000000)


def load_network(network_dir):
    nodes = {}
    with open(os.path.join(network_dir, "input_node.csv"),
              newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            try:
                nid = int(float(row["node_id"]))
            except (KeyError, ValueError):
                continue
            zone = row.get("zone_id", "")
            try:
                zone = int(float(zone))
            except (TypeError, ValueError):
                zone = 0
            nodes[nid] = zone
    out_adj = defaultdict(list)
    in_adj = defaultdict(list)
    n_rows = n_usable = 0
    with open(os.path.join(network_dir, "input_link.csv"),
              newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            n_rows += 1
            try:
                a = int(float(row["from_node_id"]))
                b = int(float(row["to_node_id"]))
            except (KeyError, ValueError):
                continue
            if a == b:
                continue
            out_adj[a].append(b)
            in_adj[b].append(a)
            n_usable += 1
    return nodes, out_adj, in_adj, n_rows, n_usable


def scc(nodes, out_adj, in_adj):
    """Iterative Kosaraju. Returns {node: component_id}, sizes."""
    visited = set()
    order = []
    for start in nodes:
        if start in visited:
            continue
        stack = [(start, 0)]
        while stack:
            node, idx = stack[-1]
            if idx == 0:
                if node in visited:
                    stack.pop()
                    continue
                visited.add(node)
            nbrs = out_adj.get(node, [])
            if idx < len(nbrs):
                stack[-1] = (node, idx + 1)
                nxt = nbrs[idx]
                if nxt not in visited:
                    stack.append((nxt, 0))
            else:
                order.append(node)
                stack.pop()
    comp = {}
    sizes = []
    for start in reversed(order):
        if start in comp:
            continue
        cid = len(sizes)
        size = 0
        stack = [start]
        comp[start] = cid
        while stack:
            node = stack.pop()
            size += 1
            for nxt in in_adj.get(node, []):
                if nxt not in comp:
                    comp[nxt] = cid
                    stack.append(nxt)
        sizes.append(size)
    return comp, sizes


def reachable_from(start, adj):
    seen = {start}
    stack = [start]
    while stack:
        node = stack.pop()
        for nxt in adj.get(node, []):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="baltimore_files")
    ap.add_argument("--zone", type=int, default=139,
                    help="zone to detail (default 139)")
    args = ap.parse_args(argv)

    network_dir = os.path.join(args.data_dir, "network")
    audit_dir = os.path.join(args.data_dir, "audit")
    nodes, out_adj, in_adj, n_rows, n_usable = load_network(network_dir)
    print("nodes: %d  link rows: %d  usable directed edges: %d"
          % (len(nodes), n_rows, n_usable))

    no_out = [n for n in nodes if not out_adj.get(n)]
    no_in = [n for n in nodes if not in_adj.get(n)]
    isolated = [n for n in nodes
                if not out_adj.get(n) and not in_adj.get(n)]
    print("nodes with no outgoing links: %d" % len(no_out))
    print("nodes with no incoming links: %d" % len(no_in))
    print("isolated nodes (neither): %d" % len(isolated))

    comp, sizes = scc(nodes, out_adj, in_adj)
    ranked = sorted(range(len(sizes)), key=lambda c: -sizes[c])
    print("\nstrongly connected components: %d" % len(sizes))
    for rank, cid in enumerate(ranked[:10]):
        print("  #%d component %d: %d nodes (%.2f%%)"
              % (rank + 1, cid, sizes[cid],
                 100.0 * sizes[cid] / len(nodes)))
    big = ranked[0]
    outside = [n for n in nodes if comp[n] != big]
    print("nodes outside largest SCC: %d (%.2f%%)"
          % (len(outside), 100.0 * len(outside) / len(nodes)))

    centroids = {z: n for n, z in nodes.items() if z > 0}
    print("zone centroids found: %d" % len(centroids))
    bad_centroids = [(z, n) for z, n in sorted(centroids.items())
                     if comp[n] != big]
    print("centroids outside largest SCC: %d" % len(bad_centroids))
    for z, n in bad_centroids[:30]:
        print("  zone %d centroid node %d component size %d "
              "out=%d in=%d"
              % (z, n, sizes[comp[n]],
                 len(out_adj.get(n, [])), len(in_adj.get(n, []))))

    z = args.zone
    if z in centroids:
        c = centroids[z]
        reach = reachable_from(c, out_adj)
        can_reach_me = reachable_from(c, in_adj)
        print("\nzone %d centroid node %d: component size %d, "
              "out=%d in=%d"
              % (z, c, sizes[comp[c]],
                 len(out_adj.get(c, [])), len(in_adj.get(c, []))))
        print("  nodes reachable FROM centroid: %d (%.1f%%)"
              % (len(reach), 100.0 * len(reach) / len(nodes)))
        print("  nodes that can reach centroid: %d (%.1f%%)"
              % (len(can_reach_me),
                 100.0 * len(can_reach_me) / len(nodes)))
        unreachable_centroids = [zz for zz, nn in centroids.items()
                                 if nn not in reach]
        print("  destination centroids unreachable from zone %d: %d"
              % (z, len(unreachable_centroids)))
        print("  %s" % sorted(unreachable_centroids)[:40])

    zero = read_csv(os.path.join(audit_dir,
                                 "choice_set_zero_pairs.csv"))
    if zero:
        print("\nzero-path pairs in audit: %d" % len(zero))
        print("  by category/reason:")
        for (cat, reason), cnt in Counter(
                (r["category"], r["reason"]) for r in zero
                ).most_common():
            print("    %s / %s: %d" % (cat, reason, cnt))
        print("  top origin zones:")
        for zone, cnt in Counter(r["from_zone"] for r in zero
                                 ).most_common(10):
            print("    zone %s: %d" % (zone, cnt))
        print("  top destination zones:")
        for zone, cnt in Counter(r["to_zone"] for r in zero
                                 ).most_common(10):
            print("    zone %s: %d" % (zone, cnt))
        # Are zero-pair endpoints outside the largest SCC?
        def node_comp(r, key):
            try:
                return comp.get(int(float(r[key])))
            except (TypeError, ValueError):
                return None
        from_out = sum(1 for r in zero
                       if node_comp(r, "from_node") not in (big, None))
        to_out = sum(1 for r in zero
                     if node_comp(r, "to_node") not in (big, None))
        print("  zero pairs with origin node outside largest SCC: %d"
              % from_out)
        print("  zero pairs with destination node outside largest "
              "SCC: %d" % to_out)

    subs = read_csv(os.path.join(audit_dir,
                                 "centroid_substitutions.csv"))
    if subs:
        print("\ncentroid substitutions in audit: %d" % len(subs))
        for key, cnt in Counter(
                (r.get("direction", "?")) for r in subs).most_common():
            print("  %s: %d" % (key, cnt))
        print("  top zones substituted:")
        zone_key = "zone" if subs and "zone" in subs[0] else None
        if zone_key:
            for zone, cnt in Counter(r[zone_key] for r in subs
                                     ).most_common(10):
                print("    zone %s: %d" % (zone, cnt))

    report = os.path.join(audit_dir, "choice_set_coverage_report.txt")
    if os.path.exists(report):
        print("\ncoverage report lines mentioning fallback:")
        with open(report, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if "fallback" in line.lower() or \
                        "connector" in line.lower():
                    print("  " + line.rstrip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
