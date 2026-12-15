#!/usr/bin/env python3
"""build_ee_choice_sets.py -- generate k-path choice sets for the EE OD pairs.

The v3 choice set (choice_set_noKB_k5_v3.mat) only covers internal OD pairs,
so the 79 crossing-level EE pairs have no paths and the parametric agent
generator refuses to build EE agents ("all 158 OD pairs lack a choice set").
This script computes diverse paths for the EE pairs and merges them into
choice_sets.pkl so the generator can build EE agents.

Method (Halbert-style, per origin):
  For each distinct EE origin node, run repeated Dijkstra shortest paths
  (travel time = length / speed, speed = free_speed where present else a
  default by link type). After each round, multiply the travel time of
  every link used by a found path by 1.5, so the next round finds a
  different route. A candidate path is accepted only if it shares at most
  85% of its links with each already-accepted path for that OD pair.
  Rounds continue until every destination from that origin has k paths
  (or a round cap is hit). Paths for crossing pairs that share the same
  (from_zone, to_zone) are unioned into one choice-set entry, because the
  choice set is keyed by zone pair. EE agents take their from/to nodes
  from the sampled path's endpoints, not from the EE distribution row
  (the distribution row's crossing nodes only affect sampling weight);
  DTALite requires from/to to match the path's first/last nodes.

Run from the phd-dtalite folder:
  python build_ee_choice_sets.py --src baltimore_base_input_files ^
      --pairs baltimore_base_input_files\\ee_od_pairs_crossing_level.csv ^
      --data-dir baltimore_files_full --k 5

The script backs up choice_sets.pkl before merging (a timestamped
backup every run, plus a plain choice_sets.pkl.bak the first time only --
the pristine backup is never overwritten), writes the EE-only entries
to ee_choice_sets.pkl in the data dir, and prints a summary. It never
modifies the .mat file or any other input. Stdlib only.
"""

import argparse
import csv
import heapq
import math
import os
import pickle
import sys
import time
from collections import defaultdict

PENALTY = 1.5
MAX_OVERLAP = 0.85

# Default free-flow speed (mph) by link_type_name when free_speed is missing.
DEFAULT_SPEED = {
    "motorway": 65.0,
    "trunk": 60.0,
    "primary": 45.0,
    "secondary": 35.0,
    "tertiary": 30.0,
    "unclassified": 25.0,
    "residential": 25.0,
    "connector": 30.0,
    "service": 15.0,
    "footway": 3.0,
    "track": 15.0,
    "cycleway": 12.0,
}
FALLBACK_SPEED = 25.0


def log(msg):
    print("[ee-choice] %s" % msg, flush=True)


def fail(msg):
    print("[ee-choice] ERROR: %s" % msg, file=sys.stderr)
    sys.exit(1)


def _f(text, default=None):
    if text is None:
        return default
    text = str(text).strip().replace(",", "")
    if text == "" or text.lower() in ("na", "n/a", "none"):
        return default
    try:
        return float(text)
    except ValueError:
        return default


def _i(text, default=None):
    v = _f(text, None)
    if v is None:
        return default
    return int(v)


def load_links(path):
    """Read input_link.csv. Returns (adj, link_cost, n_links, n_skipped).

    adj: {from_node: [(to_node, base_cost, link_id), ...]}.
    link_cost: {link_id: base_cost}. base_cost is travel time in hours
    (length / speed). Links with no usable length or no endpoints are
    skipped and counted.
    """
    adj = defaultdict(list)
    link_cost = {}
    n_links = 0
    n_skipped = 0
    skip_reasons = {"bad_id_or_nodes": 0, "bad_length": 0, "bad_cost": 0}
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        rows = csv.DictReader(fh)
        need = ["link_id", "from_node_id", "to_node_id", "length"]
        for col in need:
            if col not in (rows.fieldnames or []):
                fail("column '%s' missing from %s" % (col, path))
        for row in rows:
            n_links += 1
            lid = _i(row.get("link_id"))
            u = _i(row.get("from_node_id"))
            v = _i(row.get("to_node_id"))
            length = _f(row.get("length"))
            if lid is None or u is None or v is None or u == v:
                n_skipped += 1
                skip_reasons["bad_id_or_nodes"] += 1
                continue
            if length is None or length <= 0:
                n_skipped += 1
                skip_reasons["bad_length"] += 1
                continue
            speed = _f(row.get("free_speed"))
            if speed is None or speed <= 0:
                ltype = str(row.get("link_type_name") or "").strip().lower()
                speed = DEFAULT_SPEED.get(ltype, FALLBACK_SPEED)
            cost = length / speed
            if not (cost > 0) or not math.isfinite(cost):
                n_skipped += 1
                skip_reasons["bad_cost"] += 1
                continue
            adj[u].append((v, cost, lid))
            link_cost[lid] = cost
    return adj, link_cost, n_links, n_skipped, skip_reasons


def load_nodes(path):
    """Return the set of node ids from input_node.csv (empty set if the
    file is absent, so the caller can fall back to link endpoints)."""
    nodes = set()
    if not os.path.isfile(path):
        return nodes
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        rows = csv.DictReader(fh)
        if "node_id" not in (rows.fieldnames or []):
            return nodes
        for row in rows:
            nid = _i(row.get("node_id"))
            if nid is not None:
                nodes.add(nid)
    return nodes


def load_ee_pairs(path):
    """Read the crossing-level EE pairs CSV. Returns a list of
    (from_zone, from_node, to_zone, to_node)."""
    pairs = []
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        rows = csv.DictReader(fh)
        need = ["from_zone", "from_node", "to_zone", "to_node"]
        for col in need:
            if col not in (rows.fieldnames or []):
                fail("column '%s' missing from %s" % (col, path))
        for row in rows:
            fz = _i(row.get("from_zone"))
            fn = _i(row.get("from_node"))
            tz = _i(row.get("to_zone"))
            tn = _i(row.get("to_node"))
            if None in (fz, fn, tz, tn):
                fail("bad EE pair row in %s: %r" % (path, row))
            pairs.append((fz, fn, tz, tn))
    if not pairs:
        fail("no EE pairs in %s" % path)
    return pairs


def dijkstra(adj, penalized, origin, targets):
    """Shortest paths from origin to every node in targets.

    adj: {u: [(v, base_cost, link_id), ...]}.
    penalized: {link_id: current (penalized) cost}; falls back to the
    base cost when a link is not in the dict.
    Returns (dist, parent) with parent[node] = (prev_node, link_id).
    Stops as soon as every target has been settled (popped from the
    heap), so it does not explore the whole graph when the targets
    are reached early.
    """
    dist = {origin: 0.0}
    parent = {origin: None}
    heap = [(0.0, origin)]
    remaining = set(targets)
    remaining.discard(origin)
    while heap and remaining:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, math.inf):
            continue
        if u in remaining:
            remaining.discard(u)
            if not remaining:
                break
        for v, base, lid in adj.get(u, ()):  # neighbours
            w = penalized.get(lid, base)
            nd = d + w
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                parent[v] = (u, lid)
                heapq.heappush(heap, (nd, v))
    return dist, parent


def reconstruct(parent, origin, dest):
    """Rebuild the node list and link-id list from origin to dest using
    the parent map. Returns (nodes, link_ids) or (None, None) if dest
    is unreachable."""
    if dest not in parent:
        return None, None
    nodes = []
    lids = []
    cur = dest
    while cur is not None:
        nodes.append(cur)
        step = parent[cur]
        if step is None:
            break
        prev, lid = step
        lids.append(lid)
        cur = prev
    nodes.reverse()
    lids.reverse()
    if not nodes or nodes[0] != origin:
        return None, None
    return nodes, lids


def overlap_frac(cand_lids, chosen_lids):
    """Fraction of the candidate path's links shared with a chosen path."""
    if not cand_lids:
        return 1.0
    shared = len(set(cand_lids) & set(chosen_lids))
    return shared / float(len(cand_lids))


def build_ee_choices(adj, link_cost, pairs, k):
    """Compute k diverse paths per EE pair. Returns
    (ee_choice, report) where ee_choice is {(oz, dz): [[nodes], ...]}
    and report is a list of per-pair summaries."""
    # Group pairs by origin node so one Dijkstra run per round serves
    # every destination from that origin.
    by_origin = defaultdict(list)
    for (fz, fn, tz, tn) in pairs:
        by_origin[fn].append((tz, tn, fz))
    ee_choice = {}
    report = []
    for origin in sorted(by_origin):
        dests = by_origin[origin]
        # dest node -> list of (to_zone, from_zone) for pairs ending there
        targets = sorted({tn for (_, tn, _) in dests})
        chosen = {tn: [] for tn in targets}       # dest -> [(nodes, lids)]
        penalized = {}
        rounds = 0
        max_rounds = max(2 * k, 4)
        while rounds < max_rounds:
            rounds += 1
            need = [tn for tn in targets if len(chosen[tn]) < k]
            if not need:
                break
            dist, parent = dijkstra(adj, penalized, origin, need)
            progressed = False
            # Collect this round's used links first, then penalize each
            # once: penalizing inside the per-destination loop
            # multiplied the penalty for a link used by two
            # destinations' paths in the same round (x1.5 then x1.5 =
            # x2.25), so common initial links (the highway out of an
            # origin) were penalized exponentially.
            round_lids = set()
            for tn in need:
                nodes, lids = reconstruct(parent, origin, tn)
                if nodes is None:
                    continue
                progressed = True
                # Accept if it is diverse enough vs every accepted path
                # for this destination; always penalize its links so the
                # next round looks elsewhere.
                ok = all(overlap_frac(lids, old_lids) <= MAX_OVERLAP
                         for (_, old_lids) in chosen[tn])
                if ok:
                    chosen[tn].append((nodes, lids))
                # Penalize this path's links (accepted or not) so the
                # next round looks elsewhere.
                round_lids.update(lids)
            _penalize(penalized, link_cost, sorted(round_lids))
            if not progressed:
                break
        # Guarantee at least one path per reachable destination: if a
        # destination got nothing (all rounds too overlapping), fall back
        # to the plain shortest path.
        for tn in targets:
            if not chosen[tn]:
                dist, parent = dijkstra(adj, {}, origin, [tn])
                nodes, lids = reconstruct(parent, origin, tn)
                if nodes is not None:
                    chosen[tn].append((nodes, lids))
        # Union into the zone-pair choice set. Several crossings can
        # share one (oz, dz); union their paths and dedupe identical
        # node sequences. A zone pair is only added if at least one
        # path was found (an empty entry would fail merge verification
        # and would be dropped by the agent generator anyway).
        for (tz, tn, fz) in dests:
            key = (fz, tz)
            if not chosen[tn]:
                continue
            paths = ee_choice.setdefault(key, [])
            seen = {tuple(p) for p in paths}
            for (nodes, _lids) in chosen[tn]:
                if tuple(nodes) in seen:
                    continue
                # Skip near-duplicates already in this zone-pair entry.
                # Crossings that share a zone pair often funnel onto the
                # same route; keeping both would leave the entry with
                # two copies of one corridor.
                cand_links = {(a, b) for a, b in zip(nodes, nodes[1:])}
                dup = False
                for old in paths:
                    old_links = {(a, b) for a, b in zip(old, old[1:])}
                    denom = min(len(cand_links), len(old_links))
                    if denom and (len(cand_links & old_links) / denom
                                 > MAX_OVERLAP):
                        dup = True
                        break
                if dup:
                    continue
                paths.append(list(nodes))
                seen.add(tuple(nodes))
            report.append({
                "from_zone": fz, "from_node": origin,
                "to_zone": tz, "to_node": tn,
                "n_paths": len(chosen[tn]),
            })
    return ee_choice, report


def _penalize(penalized, base_cost, lids):
    for lid in lids:
        if lid in penalized:
            penalized[lid] *= PENALTY
        elif lid in base_cost:
            penalized[lid] = base_cost[lid] * PENALTY


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Generate k-path choice sets for the EE OD pairs "
                    "and merge them into choice_sets.pkl.")
    ap.add_argument("--src", required=True,
                    help="folder with input_link.csv and input_node.csv")
    ap.add_argument("--pairs", required=True,
                    help="crossing-level EE pairs CSV")
    ap.add_argument("--directed", action="store_true",
                    help="pairs CSV rows are already directed "
                         "(entry node -> exit node, e.g. from "
                         "find_ee_counterparts.py); do not expand each "
                         "row into both directions")
    ap.add_argument("--data-dir", required=True,
                    help="folder with choice_sets.pkl (gets merged)")
    ap.add_argument("--k", type=int, default=5,
                    help="paths per EE pair (default 5)")
    ap.add_argument("--no-merge", action="store_true",
                    help="write ee_choice_sets.pkl only; do not merge "
                         "into choice_sets.pkl")
    args = ap.parse_args(argv)
    if args.k < 1:
        fail("--k must be >= 1")

    link_path = os.path.join(args.src, "input_link.csv")
    node_path = os.path.join(args.src, "input_node.csv")
    cs_path = os.path.join(args.data_dir, "choice_sets.pkl")
    if not os.path.isfile(link_path):
        fail("input_link.csv not found: %s" % link_path)
    if not os.path.isfile(cs_path):
        fail("choice_sets.pkl not found: %s" % cs_path)

    log("loading network from %s ..." % link_path)
    adj, link_cost, n_links, n_skipped, skip_reasons = load_links(link_path)
    log("links: %d rows, %d usable directed edges, %d skipped %s"
        % (n_links, sum(len(v) for v in adj.values()), n_skipped,
           skip_reasons))
    nodes = load_nodes(node_path)
    if nodes:
        log("nodes: %d in %s" % (len(nodes), node_path))

    pairs = load_ee_pairs(args.pairs)
    n_undirected = len(pairs)
    # Expand each undirected pair into BOTH directed pairs: the EE
    # distribution has 158 directed rows (both directions per pair), so
    # the choice set needs paths in both directions. (v1 only generated
    # the single direction listed in the CSV, which left the reverse
    # directions without a choice set.)
    if args.directed:
        log("EE pairs: %d directed rows (no expansion)" % len(pairs))
    else:
        directed = []
        for (fz, fn, tz, tn) in pairs:
            directed.append((fz, fn, tz, tn))
            directed.append((tz, tn, fz, fn))
        pairs = directed
        log("EE pairs: %d undirected rows -> %d directed pairs"
            % (n_undirected, len(pairs)))
    # Validate that every EE endpoint node is in the network, and
    # report how many outgoing / incoming links each one has. An origin
    # with no outgoing links cannot start a path (Dijkstra finds
    # nothing), which is the usual cause of "0 path(s)" -- typically
    # the picked endpoint node is on the outbound carriageway, so it
    # can only receive traffic, not send it into the network.
    net_nodes = set(adj.keys())
    in_count = defaultdict(int)
    for v_list in adj.values():
        for (v, _c, _l) in v_list:
            net_nodes.add(v)
            in_count[v] += 1
    out_count = {u: len(v_list) for u, v_list in adj.items()}
    endpoints = sorted({n for (_fz, fn, _tz, tn) in pairs
                        for n in (fn, tn)})
    for n in endpoints:
        o = out_count.get(n, 0)
        i = in_count.get(n, 0)
        flag = ""
        if o == 0:
            flag = "  <-- NO OUTGOING LINKS (cannot be a path origin)"
        elif i == 0:
            flag = "  <-- no incoming links (cannot be a path destination)"
        log("endpoint node %d: %d outgoing, %d incoming links%s"
            % (n, o, i, flag))
    missing = sorted({n for (_fz, fn, _tz, tn) in pairs for n in (fn, tn)
                      if n not in net_nodes})
    if missing:
        fail("EE endpoint nodes not in the network: %s"
             % (missing[:10],))
    if nodes:
        missing_n = sorted({n for (_fz, fn, _tz, tn) in pairs
                            for n in (fn, tn) if n not in nodes})
        if missing_n:
            log("WARNING: EE endpoint nodes not in input_node.csv: %s"
                % (missing_n[:10],))

    log("computing up to k=%d paths per pair (penalty x%.1f, "
        "max overlap %.2f) ..." % (args.k, PENALTY, MAX_OVERLAP))
    ee_choice, report = build_ee_choices(adj, link_cost, pairs, args.k)
    n_zone_pairs = len(ee_choice)
    n_paths = sum(len(v) for v in ee_choice.values())
    short = [r for r in report if r["n_paths"] < args.k]
    log("EE choice entries: %d distinct (from_zone, to_zone) pairs, "
        "%d paths total" % (n_zone_pairs, n_paths))
    if short:
        log("WARNING: %d pair(s) got fewer than k=%d paths:"
            % (len(short), args.k))
        for r in short[:10]:
            log("  zone %s node %s -> zone %s node %s: %d path(s)"
                % (r["from_zone"], r["from_node"], r["to_zone"],
                   r["to_node"], r["n_paths"]))

    # Write the EE-only file first (always).
    ee_path = os.path.join(args.data_dir, "ee_choice_sets.pkl")
    with open(ee_path, "wb") as fh:
        pickle.dump(ee_choice, fh, protocol=4)
    log("wrote %s (%d zone pairs)" % (ee_path, n_zone_pairs))

    if args.no_merge:
        log("not merging (--no-merge); choice_sets.pkl untouched")
        return 0

    with open(cs_path, "rb") as fh:
        choice = pickle.load(fh)
    if not isinstance(choice, dict):
        fail("choice_sets.pkl is not a dict: %s" % cs_path)
    n_before = len(choice)
    overlap_keys = [key for key in ee_choice if key in choice]
    if overlap_keys:
        log("WARNING: %d EE zone pair(s) already in choice_sets.pkl; "
            "their EE paths will be appended"
            % len(overlap_keys))
    # Timestamped backup every run; the plain .bak is written only
    # the first time and never overwritten, so the pristine 23,016-entry
    # original is not lost on re-run (the old code overwrote .bak on
    # every run, so a second run's backup was the first run's merged
    # file).
    ts_bak = cs_path + ".bak." + time.strftime("%Y%m%d-%H%M%S")
    with open(ts_bak, "wb") as fh:
        pickle.dump(choice, fh, protocol=4)
    log("backup of choice_sets.pkl written to %s" % ts_bak)
    bak_path = cs_path + ".bak"
    if not os.path.exists(bak_path):
        with open(bak_path, "wb") as fh:
            pickle.dump(choice, fh, protocol=4)
        log("pristine backup written to %s (kept; never overwritten)"
            % bak_path)
    else:
        log("pristine backup %s already exists; kept (not overwritten)"
            % bak_path)
    for key, paths in ee_choice.items():
        if key in choice:
            seen = {tuple(p) for p in choice[key]}
            # Same 85% overlap rule as generation: an EE path that
            # shares >85% of its links with an existing internal path
            # is a near-duplicate and is not appended. (The old code
            # only checked for exact duplicates, so a merged entry
            # could contain near-duplicate paths.)
            existing_links = [{(a, b) for a, b in zip(old, old[1:])}
                              for old in choice[key]]
            n_overlap_skipped = 0
            for p in paths:
                if tuple(p) in seen:
                    continue
                cand_links = {(a, b) for a, b in zip(p, p[1:])}
                if cand_links and any(
                        len(cand_links & old_links) / float(len(cand_links))
                        > MAX_OVERLAP for old_links in existing_links):
                    n_overlap_skipped += 1
                    continue
                choice[key].append(list(p))
                seen.add(tuple(p))
                existing_links.append(cand_links)
            if n_overlap_skipped:
                log("  %s: skipped %d EE path(s) overlapping >85%% with "
                    "existing internal paths" % (key, n_overlap_skipped))
        else:
            choice[key] = [list(p) for p in paths]
    with open(cs_path, "wb") as fh:
        pickle.dump(choice, fh, protocol=4)
    log("merged: choice_sets.pkl %d -> %d zone pairs "
        "(+%d EE pairs)" % (n_before, len(choice), n_zone_pairs))
    # Verify the merged file loads and the EE pairs are all present.
    with open(cs_path, "rb") as fh:
        check = pickle.load(fh)
    missing_keys = [key for key in ee_choice if key not in check
                    or not check[key]]
    if missing_keys:
        fail("merge verification failed; missing EE keys: %s"
             % (missing_keys[:5],))
    log("verified: merged choice_sets.pkl loads, all %d EE zone pairs "
        "present with >=1 path" % n_zone_pairs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
