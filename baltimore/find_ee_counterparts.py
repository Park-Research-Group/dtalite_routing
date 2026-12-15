#!/usr/bin/env python3
"""Find entry/exit counterpart nodes for the EE boundary crossings.

Each EE crossing in ee_od_pairs_crossing_level.csv is a single boundary
node on a motorway/trunk road. Divided highways have separate one-way
carriageways, so most crossing nodes can only send traffic into the
network (entry) or only receive it (exit), not both. The choice-set
generator expands each undirected pair into both directions by swapping
the endpoint nodes, which fails wherever a node is one-way: only 37 of
76 directed zone pairs got paths, so EE traffic loads only some
highway corridors and leaves others with no EE at all.

This script gives every crossing BOTH an entry node and an exit node:
the original node where it already has the needed capability, otherwise
a boundary node with the missing capability (the other carriageway's
endpoint). Counterpart candidates are ranked pure endpoint first (a
node with highway links in the needed direction only), then same road
name, then distance. Pure-endpoint-first matters: on the 2026-12-15
real-data run the two crossings whose entry counterpart was a
non-endpoint mid-highway node (NE3 I-95 Express Toll Lanes node
131406, W1 MD-32 node 92789) produced all 21 zero-path EE pairs,
because paths could not leave those nodes toward the rest of the
network. A pure endpoint on a differently named road (the JFK
mainline, the Patuxent Freeway) is the correct entry. It writes:

  ee_crossings_entry_exit.csv   one row per crossing
  ee_od_pairs_directed.csv      158 directed pairs using entry -> exit

Feed the directed pairs to build_ee_choice_sets.py with --directed.

Usage:
  python find_ee_counterparts.py --src baltimore_base_input_files ^
      --pairs baltimore_base_input_files\\ee_od_pairs_crossing_level.csv
"""

import argparse
import csv
import math
import os
import sys
from collections import defaultdict

HIGHWAY_TYPES = ("motorway", "trunk")
MI_PER_DEG_LAT = 69.0


def _clean(v):
    return (v or "").strip()


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _i(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def dist_mi(a, b):
    return math.hypot((a[0] - b[0]) * 53.0, (a[1] - b[1]) * MI_PER_DEG_LAT)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True,
                    help="folder with input_link.csv and input_node.csv")
    ap.add_argument("--pairs", required=True,
                    help="crossing-level EE pairs CSV (undirected)")
    ap.add_argument("--radius-mi", type=float, default=2.0,
                    help="counterpart search radius (default 2.0 mi)")
    ap.add_argument("--out-dir", default=".",
                    help="where to write the two output CSVs")
    args = ap.parse_args(argv)

    # --- nodes ---
    node_xy = {}
    with open(os.path.join(args.src, "input_node.csv"),
              newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            nid = _i(row.get("node_id"))
            lon = _f(row.get("lon"))
            lat = _f(row.get("lat"))
            if nid is not None and lon is not None and lat is not None:
                node_xy[nid] = (lon, lat)
    print("nodes with coords: %d" % len(node_xy))

    # --- links: per-node highway direction capability and road names ---
    out_hw = defaultdict(list)   # node -> [(other, name)] outgoing highway
    in_hw = defaultdict(list)    # node -> [(other, name)] incoming highway
    out_all = defaultdict(int)
    in_all = defaultdict(int)
    n_links = 0
    with open(os.path.join(args.src, "input_link.csv"),
              newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            u = _i(row.get("from_node_id"))
            v = _i(row.get("to_node_id"))
            if u is None or v is None:
                continue
            n_links += 1
            out_all[u] += 1
            in_all[v] += 1
            if _clean(row.get("link_type_name")).lower() in HIGHWAY_TYPES:
                name = _clean(row.get("name"))
                out_hw[u].append((v, name))
                in_hw[v].append((u, name))
    print("links: %d rows, highway endpoints out %d / in %d"
          % (n_links, len(out_hw), len(in_hw)))

    # --- crossings from the pairs file ---
    crossings = {}   # crossing_id -> {zone, node, sector}
    pair_rows = []
    with open(args.pairs, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            pair_rows.append(row)
            for side in ("from", "to"):
                cid = _clean(row.get(side + "_crossing"))
                if cid and cid not in crossings:
                    crossings[cid] = {
                        "zone": _i(row.get(side + "_zone")),
                        "node": _i(row.get(side + "_node")),
                        "sector": _clean(row.get(side + "_sector")),
                    }
    print("crossings: %d from %d undirected pairs"
          % (len(crossings), len(pair_rows)))
    crossing_nodes = {c["node"] for c in crossings.values()}

    def capability(nid):
        return bool(out_hw.get(nid)), bool(in_hw.get(nid))

    def road_names(nid):
        names = {name for _o, name in out_hw.get(nid, [])}
        names |= {name for _o, name in in_hw.get(nid, [])}
        return {n for n in names if n}

    # --- resolve entry/exit per crossing ---
    resolved = {}
    problems = []
    for cid in sorted(crossings):
        c = crossings[cid]
        node = c["node"]
        xy = node_xy.get(node)
        can_enter, can_exit = capability(node)
        names = road_names(node)
        print("\n%s zone %s sector %s node %s: entry=%s exit=%s roads=%s"
              % (cid, c["zone"], c["sector"], node,
                 "yes" if can_enter else "NO",
                 "yes" if can_exit else "NO",
                 ", ".join(sorted(names)) or "(unnamed)"))
        entry = node if can_enter else None
        exit_ = node if can_exit else None
        entry_src = "original" if entry else ""
        exit_src = "original" if exit_ else ""
        cp_dist = ""
        for need in ("entry", "exit"):
            if (need == "entry" and entry) or (need == "exit" and exit_):
                continue
            pool = out_hw if need == "entry" else in_hw
            cands = []
            for cand in pool:
                if cand == node or cand in crossing_nodes:
                    continue
                cxy = node_xy.get(cand)
                if cxy is None or xy is None:
                    continue
                d = dist_mi(xy, cxy)
                if d > args.radius_mi:
                    continue
                same_road = bool(names & road_names(cand))
                # A true carriageway endpoint has highway links in
                # one direction only. Pure endpoints outrank same-road
                # non-endpoints: a mid-highway node can have the
                # needed direction on paper yet no usable path into
                # the rest of the network (NE3/W1, 2026-12-15).
                c_enter, c_exit = capability(cand)
                endpoint = c_enter != c_exit
                cands.append((0 if endpoint else 1,
                              0 if same_road else 1, d, cand))
            cands.sort()
            print("  needs %s counterpart: %d candidate(s) within %.1f mi"
                  % (need, len(cands), args.radius_mi))
            for _ep, _sr, d, cand in cands[:5]:
                print("    node %d  %.2f mi  roads=%s  out_hw=%d in_hw=%d"
                      "  out_all=%d in_all=%d%s"
                      % (cand, d,
                         ", ".join(sorted(road_names(cand))) or "(unnamed)",
                         len(out_hw.get(cand, [])), len(in_hw.get(cand, [])),
                         out_all[cand], in_all[cand],
                         "  [pure endpoint]" if not _ep else ""))
            if not cands:
                problems.append("%s: no %s counterpart within %.1f mi"
                                % (cid, need, args.radius_mi))
                continue
            chosen = cands[0][3]
            cp_dist = "%.2f" % cands[0][2]
            print("  chose %s counterpart node %d (%s, %s road, %.2f mi)"
                  % (need, chosen,
                     "pure endpoint" if not cands[0][0]
                     else "NON-endpoint (no pure endpoint in radius)",
                     "same" if not cands[0][1] else "different",
                     cands[0][2]))
            if need == "entry":
                entry, entry_src = chosen, "counterpart"
            else:
                exit_, exit_src = chosen, "counterpart"
        resolved[cid] = {
            "crossing": cid, "zone": c["zone"], "sector": c["sector"],
            "orig_node": node, "entry_node": entry, "exit_node": exit_,
            "entry_source": entry_src, "exit_source": exit_src,
            "counterpart_dist_mi": cp_dist,
            "roads": "; ".join(sorted(names)),
        }

    if problems:
        print("\nUNRESOLVED:")
        for p in problems:
            print("  " + p)
        print("Widen --radius-mi or inspect those crossings by hand; "
              "outputs not written.")
        return 1

    # --- write crossings table ---
    cross_path = os.path.join(args.out_dir, "ee_crossings_entry_exit.csv")
    with open(cross_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "crossing", "zone", "sector", "orig_node", "entry_node",
            "exit_node", "entry_source", "exit_source",
            "counterpart_dist_mi", "roads"])
        w.writeheader()
        for cid in sorted(resolved):
            w.writerow(resolved[cid])
    print("\nwrote %s (%d crossings)" % (cross_path, len(resolved)))

    # --- write directed pairs: entry of A -> exit of B, both ways ---
    directed_path = os.path.join(args.out_dir, "ee_od_pairs_directed.csv")
    n_dir = 0
    with open(directed_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["from_crossing", "from_zone", "from_node",
                    "to_crossing", "to_zone", "to_node",
                    "straight_line_mi"])
        for row in pair_rows:
            a = resolved[_clean(row.get("from_crossing"))]
            b = resolved[_clean(row.get("to_crossing"))]
            w.writerow([a["crossing"], a["zone"], a["entry_node"],
                        b["crossing"], b["zone"], b["exit_node"],
                        _clean(row.get("straight_line_mi"))])
            w.writerow([b["crossing"], b["zone"], b["entry_node"],
                        a["crossing"], a["zone"], a["exit_node"],
                        _clean(row.get("straight_line_mi"))])
            n_dir += 2
    print("wrote %s (%d directed pairs)" % (directed_path, n_dir))
    print("next: python build_ee_choice_sets.py --src %s "
          "--pairs %s --directed --data-dir <folder with choice_sets.pkl>"
          % (args.src, directed_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
