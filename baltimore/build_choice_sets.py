#!/usr/bin/env python3
"""build_choice_sets.py -- k-path choice sets for the rebuilt Baltimore demand.

One script for every category, replacing the old split where internal
paths came from a .mat file and EE paths were merged in afterwards by
build_ee_choice_sets.py. The algorithm is the build_ee_choice_sets.py
one, unchanged in semantics:

  * link cost = length / speed (free_speed, else a default by link
    type), the same table build_ee_choice_sets.py uses;
  * tasks are grouped by origin NODE, so one multi-destination
    Dijkstra per round serves every destination from that origin;
  * after each round, every link used by a path found that round is
    penalized once by x1.5 (the round's links are collected first, so
    a link shared by two destinations is not penalized twice);
  * a candidate is accepted only if it shares at most 85% of ITS OWN
    links with each already-accepted path for that destination
    (build_ee_choice_sets.py's overlap_frac; note the older
    choiceset.py divided by the longer path instead);
  * rounds stop when every destination has k paths, or after
    max(2k, 4) rounds; a reachable destination always ends with at
    least the plain shortest path;
  * paths are unioned into the (from_zone, to_zone) entry the runner
    looks up, dropping exact duplicates and near-duplicates (over 85%
    shared links, min-length denominator, as in the EE union).

What is new is only which origin/destination node pairs get asked for.
Every request is a task: (category, from_zone, to_zone, from_node,
to_node). Internal pairs run centroid to centroid, EI pairs run
crossing entry node to centroid, IE centroid to crossing exit node,
EE entry to exit, and intrazonal pairs run between representative
real trip-end nodes inside the zone. Because the runner keys choice
sets by zone pair and takes each agent's from/to nodes from the
sampled path's endpoints (agent_generation.py, msa.py, msa_ue.py,
preference_reaction.py all do this), diagonal (z, z) entries and
crossing-zone entries need no runner change: guided vs frozen is
decided by agent ID band (< 60M guided, 60M+ frozen), not by category.
So EI/IE and intrazonal agents must be generated in the internal ID
band, EE in the 60M band, warmup in the 70M band.

Inputs (demand folder, written by the demand rebuild; every file is
optional on its own, at least one must yield tasks):

  internal_od_distribution.csv   from_zone_id, to_zone_id, share
      Centroid to centroid. Optional from_node_id/to_node_id columns
      override the centroids. Diagonal rows (from == to) are only
      usable with explicit endpoint nodes; a diagonal row without
      them is reported as a zero-path pair, never silently turned
      into a centroid loop.
  warmup_od_distribution.csv     same columns. Warmup pairs that
      duplicate internal pairs share the same paths.
  ei_ie_od_distribution.csv      from_zone_id, to_zone_id,
      from_node_id, to_node_id, share
      Node columns are required: one end is a crossing entry/exit
      node, the other is normally the internal zone's centroid (the
      demand script may also put the centroid in the node column
      itself). ei_od_distribution.csv / ie_od_distribution.csv with
      the same columns are accepted instead of, or as well as, the
      combined file.
  ee_od_pairs_directed.csv       from_zone, from_node, to_zone,
      to_node (find_ee_counterparts.py output; looked for in the
      audit folder, then the demand folder, or given with --ee-pairs).
      Preferred over ee_od_distribution.csv, whose crossing nodes
      predate the entry/exit counterpart fix and can be one-way the
      wrong way. ee_od_distribution.csv (from_zone_id, to_zone_id,
      from_node_id, to_node_id, share) is the fallback.
  intrazonal_endpoint_samples.csv
      zone_id, from_node_id, to_node_id, weight
      Representative real trip-end pairs per zone, sampled by the
      demand script from actual trip-end coordinates and snapped to
      network nodes there. weight (or share/count) ranks pairs when
      a zone has more rows than --intrazonal-endpoint-pairs keeps.
      Instead of node ids, from_lon/from_lat/to_lon/to_lat columns
      are accepted and snapped here to the nearest node that can
      start (outgoing links) resp. end (incoming links) a path,
      within --snap-max-mi. Pairs whose endpoints snap to the same
      node are reported as zero-path, not faked.

Zone centroids come from input_node.csv (the node whose zone_id is
the zone; exactly one per zone is expected) unless --centroids points
at a zone_id,node_id CSV, which then wins.

Centroid connector repair: some centroid nodes cannot start or end a
path at all (no outgoing resp. incoming usable links -- one-way
centroid connectors), and a few are unreachable even with links in
both directions (2026-12-15 real-data run: destination zones 125 and
174, centroid nodes 127862 and 109288, unreachable from everywhere;
348 internal pairs whose origin centroid had no outgoing links).
For internal/warmup/EI/IE tasks, a centroid that cannot start (resp.
end) a path is replaced by the nearest node that can, within
--centroid-repair-max-mi (default 2.0 mi; beyond that the centroid is
left alone and flagged). Pairs still pathless after that get up to
three retries with the next-nearest substitute for their centroid
endpoint. Healthy centroids are never changed, EE crossing nodes are
never substituted here (that is find_ee_counterparts.py's job), and
every substitution is recorded in audit/centroid_substitutions.csv
and in the coverage report.

Outputs:
  choice_sets/choice_sets.pkl     {(oz, dz): [[nodes], ...]} merged
                                  over all categories (protocol 4,
                                  the format the runner already loads)
  choice_sets/ee_choice_sets.pkl  the EE-generated entries only
  audit/choice_set_coverage_report.txt
  audit/choice_set_coverage.csv   one row per category
  audit/choice_set_zero_pairs.csv every requested pair with no path
  audit/centroid_substitutions.csv every centroid connector repair

Zone-key collisions: if two categories (or two crossings) share one
(oz, dz) key -- EE/EI/IE crossing zones are ordinary zone ids, so
this happens -- their paths union into one entry, internal/EI/IE/
intrazonal/warmup first and EE last, matching the old merge order.
An agent sampled from a collided entry can then start at either
end's node. The coverage report lists every collided key so the
coordinator can see the size of that effect; giving crossings
distinct pseudo-zone ids would avoid it, but only if DTALite accepts
zone ids outside input_zone.csv, which is untested.

Usage:
  python build_choice_sets.py --root baltimore_files
  python build_choice_sets.py --network-dir baltimore_files\\network ^
      --demand-dir baltimore_files\\demand ^
      --choice-dir baltimore_files\\choice_sets ^
      --audit-dir baltimore_files\\audit --workers 8

Exit code is 3 when any requested pair got zero paths (outputs are
still written), unless --allow-zero-pairs is given. Stdlib only.
"""

import argparse
import csv
import heapq
import math
import os
import pickle
import sys
import time
from collections import Counter, defaultdict

PENALTY = 1.5
MAX_OVERLAP = 0.85
DEFAULT_K = 5
# Centroid connector repair: substitutes must lie within this many
# miles of the centroid they replace (see module docstring).
CENTROID_REPAIR_MAX_MI = 2.0

# Same default speeds as build_ee_choice_sets.py (mph by link type,
# used when free_speed is missing or unusable).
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

# Union order into a shared (oz, dz) entry: guided categories first,
# EE last, as in the old internal-then-EE merge.
CATEGORY_ORDER = {"internal": 0, "ei_ie": 1, "intrazonal": 2,
                  "warmup": 3, "ee": 4}


def log(msg):
    print("[choice] %s" % msg, flush=True)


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
    return default if v is None else int(v)


def _col(row, *names):
    for name in names:
        if row.get(name) not in (None, ""):
            return row.get(name)
    return None


# ----------------------------------------------------------------------
# Network loading (adapted from build_ee_choice_sets.py)
# ----------------------------------------------------------------------

def load_links(path):
    """Read input_link.csv. Returns (adj, link_cost, stats).

    adj: {from_node: [(to_node, base_cost, link_id), ...]} with
    base_cost = length / speed in hours. Unusable rows are skipped
    and counted by reason, as in build_ee_choice_sets.py.
    """
    adj = defaultdict(list)
    link_cost = {}
    stats = {"rows": 0, "skipped": 0, "bad_id_or_nodes": 0,
             "bad_length": 0, "bad_cost": 0}
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        rows = csv.DictReader(fh)
        for col in ("link_id", "from_node_id", "to_node_id", "length"):
            if col not in (rows.fieldnames or []):
                raise ValueError("column '%s' missing from %s" % (col, path))
        for row in rows:
            stats["rows"] += 1
            lid = _i(row.get("link_id"))
            u = _i(row.get("from_node_id"))
            v = _i(row.get("to_node_id"))
            length = _f(row.get("length"))
            if lid is None or u is None or v is None or u == v:
                stats["skipped"] += 1
                stats["bad_id_or_nodes"] += 1
                continue
            if length is None or length <= 0:
                stats["skipped"] += 1
                stats["bad_length"] += 1
                continue
            speed = _f(row.get("free_speed"))
            if speed is None or speed <= 0:
                ltype = str(row.get("link_type_name") or "").strip().lower()
                speed = DEFAULT_SPEED.get(ltype, FALLBACK_SPEED)
            cost = length / speed
            if not (cost > 0) or not math.isfinite(cost):
                stats["skipped"] += 1
                stats["bad_cost"] += 1
                continue
            adj[u].append((v, cost, lid))
            link_cost[lid] = cost
    stats["usable_edges"] = sum(len(v) for v in adj.values())
    stats["distinct_node_pairs"] = len(
        {(u, v) for u, nbrs in adj.items() for (v, _c, _l) in nbrs})
    return dict(adj), link_cost, stats


def load_nodes(path):
    """Read input_node.csv. Returns (coords, centroids, dup_zones):
    coords {node_id: (lon, lat)} for rows that have them, centroids
    {zone_id: node_id} from rows with zone_id > 0, and the list of
    zones claimed by more than one node."""
    coords = {}
    centroids = {}
    dup_zones = []
    if not os.path.isfile(path):
        return coords, centroids, dup_zones
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            nid = _i(row.get("node_id"))
            if nid is None:
                continue
            lon = _f(_col(row, "lon", "longitude", "x"))
            lat = _f(_col(row, "lat", "latitude", "y"))
            if lon is not None and lat is not None:
                coords[nid] = (lon, lat)
            zid = _i(row.get("zone_id"))
            if zid is not None and zid > 0:
                if zid in centroids and centroids[zid] != nid:
                    dup_zones.append(zid)
                else:
                    centroids[zid] = nid
    return coords, centroids, sorted(set(dup_zones))


def load_centroid_csv(path):
    """zone_id,node_id CSV -> {zone_id: node_id}."""
    out = {}
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            zid = _i(_col(row, "zone_id", "from_zone_id", "zone"))
            nid = _i(_col(row, "node_id", "centroid_node_id", "node"))
            if zid is None or nid is None:
                raise ValueError("bad centroid row in %s: %r" % (path, row))
            out[zid] = nid
    if not out:
        raise ValueError("no centroids in %s" % path)
    return out


# ----------------------------------------------------------------------
# Centroid connector repair
# ----------------------------------------------------------------------

def _dist_mi(a, b):
    return math.hypot((a[0] - b[0]) * 53.0, (a[1] - b[1]) * 69.0)


def _in_nodes(adj):
    out = set()
    for nbrs in adj.values():
        for (v, _c, _l) in nbrs:
            out.add(v)
    return out


def nearest_usable_nodes(coords, adj, point, need_outgoing,
                         exclude=(), limit=5):
    """Nearest nodes to a (lon, lat) point that can start a path
    (outgoing links) or end one (incoming links), nearest first.
    Returns [(dist_mi, node_id), ...], at most limit entries.
    Brute force over usable nodes: called only for the handful of
    broken centroids, so no grid index is needed."""
    usable = set(adj) if need_outgoing else _in_nodes(adj)
    excluded = set(exclude)
    scored = []
    for nid in usable:
        if nid in excluded:
            continue
        xy = coords.get(nid)
        if xy is None or point is None:
            continue
        scored.append((_dist_mi(point, xy), nid))
    scored.sort()
    return scored[:limit]


def repair_centroids(centroids, coords, adj,
                     max_mi=CENTROID_REPAIR_MAX_MI):
    """Substitute nodes for centroids that cannot start/end a path.

    Returns (origin_nodes, dest_nodes, substitutions, notes):
    origin_nodes/dest_nodes map zone -> node to use as origin resp.
    destination (only zones that changed are present; callers fall
    back to the centroid itself). substitutions is a list of audit
    dicts, notes human-readable lines for the coverage report.
    A centroid with no usable substitute within max_mi is left
    unchanged and flagged in notes, never silently moved farther.
    """
    in_nodes = _in_nodes(adj)
    origin_nodes = {}
    dest_nodes = {}
    substitutions = []
    notes = []
    for zid in sorted(centroids):
        node = centroids[zid]
        point = coords.get(node)
        for direction, usable, target in (
                ("origin", node in adj, origin_nodes),
                ("destination", node in in_nodes, dest_nodes)):
            if usable:
                continue
            cands = nearest_usable_nodes(
                coords, adj, point, direction == "origin",
                exclude=(node,), limit=1)
            if cands and cands[0][0] <= max_mi:
                dist, sub = cands[0]
                target[zid] = sub
                substitutions.append({
                    "zone": zid, "direction": direction,
                    "centroid_node": node, "substitute_node": sub,
                    "dist_mi": round(dist, 3),
                    "reason": "centroid has no %s links" % (
                        "outgoing" if direction == "origin"
                        else "incoming")})
                notes.append(
                    "centroid repair: zone %d %s node %d has no %s "
                    "links; using node %d (%.2f mi away)"
                    % (zid, direction, node,
                       "outgoing" if direction == "origin"
                       else "incoming", sub, dist))
            else:
                nearest = ("%.2f mi" % cands[0][0]) if cands else "none"
                notes.append(
                    "centroid repair FLAGGED: zone %d %s node %d has "
                    "no %s links and no usable substitute within "
                    "%.1f mi (nearest: %s); left unchanged"
                    % (zid, direction, node,
                       "outgoing" if direction == "origin"
                       else "incoming", max_mi, nearest))
    return origin_nodes, dest_nodes, substitutions, notes


# ----------------------------------------------------------------------
# Shortest paths (build_ee_choice_sets.py semantics)
# ----------------------------------------------------------------------

def dijkstra(adj, penalized, origin, targets):
    """Shortest paths from origin to every node in targets.

    penalized: {link_id: current cost}; base cost otherwise. Stops
    once every target is settled. Returns (dist, parent) with
    parent[node] = (prev_node, link_id).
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
        for v, base, lid in adj.get(u, ()):
            nd = d + penalized.get(lid, base)
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                parent[v] = (u, lid)
                heapq.heappush(heap, (nd, v))
    return dist, parent


def reconstruct(parent, origin, dest):
    """(nodes, link_ids) from origin to dest, or (None, None)."""
    if dest not in parent or dest == origin:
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
    if not nodes or nodes[0] != origin or len(nodes) < 2:
        return None, None
    return nodes, lids


def overlap_frac(cand_lids, chosen_lid_set):
    """Fraction of the candidate's links shared with a chosen path."""
    if not cand_lids:
        return 1.0
    return len(set(cand_lids) & chosen_lid_set) / float(len(cand_lids))


def _penalize(penalized, base_cost, lids):
    for lid in lids:
        if lid in penalized:
            penalized[lid] *= PENALTY
        elif lid in base_cost:
            penalized[lid] = base_cost[lid] * PENALTY


def paths_from_origin(adj, link_cost, origin, dest_targets, max_rounds):
    """Diverse paths from one origin node to several destinations.

    dest_targets: {dest_node: k_target}. Returns
    ({dest_node: [(nodes, lids), ...]}, n_dijkstra_runs). This is
    build_ee_choices' per-origin loop, generalized so different
    destinations can ask for different counts (intrazonal endpoint
    pairs ask for 1 by default, everything else for k).
    """
    chosen = {tn: [] for tn in dest_targets}
    chosen_sets = {tn: [] for tn in dest_targets}
    penalized = {}
    runs = 0
    for _round in range(max_rounds):
        need = [tn for tn in dest_targets
                if len(chosen[tn]) < dest_targets[tn] and tn != origin]
        if not need:
            break
        runs += 1
        _dist, parent = dijkstra(adj, penalized, origin, need)
        progressed = False
        round_lids = set()
        for tn in need:
            nodes, lids = reconstruct(parent, origin, tn)
            if nodes is None:
                continue
            progressed = True
            if all(overlap_frac(lids, old) <= MAX_OVERLAP
                   for old in chosen_sets[tn]):
                chosen[tn].append((nodes, lids))
                chosen_sets[tn].append(set(lids))
            round_lids.update(lids)
        _penalize(penalized, link_cost, sorted(round_lids))
        if not progressed:
            break
    # Guarantee at least one path per reachable destination.
    for tn in dest_targets:
        if not chosen[tn] and tn != origin:
            runs += 1
            _dist, parent = dijkstra(adj, {}, origin, [tn])
            nodes, lids = reconstruct(parent, origin, tn)
            if nodes is not None:
                chosen[tn].append((nodes, lids))
    return chosen, runs


# Worker state for --workers > 1 (set once per process).
_WORKER = {}


def _worker_init(adj, link_cost, max_rounds):
    _WORKER["adj"] = adj
    _WORKER["link_cost"] = link_cost
    _WORKER["max_rounds"] = max_rounds


def _worker_run(job):
    origin, dest_targets = job
    chosen, runs = paths_from_origin(
        _WORKER["adj"], _WORKER["link_cost"], origin, dest_targets,
        _WORKER["max_rounds"])
    return origin, chosen, runs


# ----------------------------------------------------------------------
# Tasks: what the demand files ask for
# ----------------------------------------------------------------------

class Task(object):
    """One requested node pair under one zone-pair key.

    categories is a set because the same node pair can be asked for
    by two categories (warmup duplicating internal, say); it is
    computed once and credited to both in the coverage report.
    k_target is how many paths this task wants before the union.
    """

    __slots__ = ("oz", "dz", "from_node", "to_node", "categories",
                 "k_target", "n_paths", "zero_reason")

    def __init__(self, oz, dz, from_node, to_node, category, k_target):
        self.oz = oz
        self.dz = dz
        self.from_node = from_node
        self.to_node = to_node
        self.categories = {category}
        self.k_target = k_target
        self.n_paths = 0
        self.zero_reason = ""

    def key(self):
        return (self.oz, self.dz, self.from_node, self.to_node)


def _read_rows(path):
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def _zone_pair(row):
    oz = _i(_col(row, "from_zone_id", "from_zone", "origin_zone_id"))
    dz = _i(_col(row, "to_zone_id", "to_zone", "dest_zone_id"))
    return oz, dz


def _node_pair(row):
    fn = _i(_col(row, "from_node_id", "from_node", "origin_node_id"))
    tn = _i(_col(row, "to_node_id", "to_node", "dest_node_id"))
    return fn, tn


class TaskCollector(object):
    """Collects tasks plus the pairs that cannot even be attempted
    (missing centroid, diagonal without endpoints, unsnappable
    coordinates). Those are kept as zero-path records so the
    coverage report lists them instead of dropping them silently."""

    def __init__(self, centroids, k, origin_nodes=None,
                 dest_nodes=None):
        self.centroids = centroids
        # Centroid connector repair substitutes, zone -> node, for
        # centroids that cannot start resp. end a path. Applied to
        # every non-EE task whose endpoint is the zone centroid
        # (looked up or written explicitly in the node column).
        self.origin_nodes = origin_nodes or {}
        self.dest_nodes = dest_nodes or {}
        self.k = k
        self.tasks = {}          # key -> Task
        self.zero = []           # dicts: category, oz, dz, nodes, reason
        self.notes = []

    def add(self, category, oz, dz, from_node, to_node, k_target=None):
        if k_target is None:
            k_target = self.k
        key = (oz, dz, from_node, to_node)
        task = self.tasks.get(key)
        if task is None:
            task = Task(oz, dz, from_node, to_node, category, k_target)
            self.tasks[key] = task
        else:
            task.categories.add(category)
            task.k_target = max(task.k_target, k_target)
        return task

    def add_zero(self, category, oz, dz, from_node, to_node, reason):
        self.zero.append({"category": category, "from_zone": oz,
                          "to_zone": dz, "from_node": from_node,
                          "to_node": to_node, "reason": reason})

    def add_distribution(self, path, category, nodes_required):
        """Read one OD distribution CSV into tasks. Returns row count."""
        rows = _read_rows(path)
        kept = 0
        for row in rows:
            share = _f(row.get("share"))
            if share is not None and share <= 0:
                continue
            oz, dz = _zone_pair(row)
            if oz is None or dz is None:
                self.add_zero(category, oz, dz, None, None,
                              "unparseable zone ids")
                continue
            fn, tn = _node_pair(row)
            explicit_fn, explicit_tn = fn, tn
            if fn is None and not nodes_required:
                fn = self.centroids.get(oz)
            if tn is None and not nodes_required:
                tn = self.centroids.get(dz)
            if category != "ee":
                # Centroid connector repair. EE endpoints are
                # crossing nodes chosen by find_ee_counterparts.py
                # and are never substituted here.
                if fn is not None and fn == self.centroids.get(oz):
                    fn = self.origin_nodes.get(oz, fn)
                if tn is not None and tn == self.centroids.get(dz):
                    tn = self.dest_nodes.get(dz, tn)
            if fn is None or tn is None:
                if oz == dz and not nodes_required:
                    reason = ("intrazonal pair without endpoint nodes; "
                              "needs intrazonal_endpoint_samples.csv")
                elif nodes_required:
                    reason = "missing from/to node ids"
                else:
                    reason = "no centroid node for zone %s" % (
                        oz if fn is None else dz)
                self.add_zero(category, oz, dz, fn, tn, reason)
                continue
            if (oz == dz and not nodes_required
                    and (explicit_fn is None or explicit_tn is None)):
                # Diagonal distribution row: paths come from the
                # intrazonal endpoint samples, not centroid ->
                # centroid (repaired or not). Not a zero-path
                # failure.
                continue
            if fn == tn:
                if oz == dz and not nodes_required:
                    # Diagonal distribution row: paths come from the
                    # intrazonal endpoint samples, not centroid ->
                    # centroid. Not a zero-path failure.
                    continue
                self.add_zero(category, oz, dz, fn, tn,
                              "origin and destination are the same node")
                continue
            self.add(category, oz, dz, fn, tn)
            kept += 1
        self.notes.append("%s: %d rows, %d tasks from %s"
                          % (category, len(rows), kept,
                             os.path.basename(path)))
        return len(rows)


def snap_nodes(coords, adj, points, need_outgoing, max_mi):
    """Snap (lon, lat) points to the nearest usable network node.

    Usable means the node can start a path (has outgoing links) when
    need_outgoing, else end one (has incoming links). Grid buckets
    keep this fast on the full network. Returns a list of node ids
    or None per point (nothing usable within max_mi).
    """
    in_nodes = set()
    for nbrs in adj.values():
        for (v, _c, _l) in nbrs:
            in_nodes.add(v)
    usable = set(adj) if need_outgoing else in_nodes
    cell = 0.02  # degrees, ~1.4 mi of latitude
    grid = defaultdict(list)
    for nid, (lon, lat) in coords.items():
        if nid in usable:
            grid[(int(math.floor(lon / cell)),
                  int(math.floor(lat / cell)))].append(nid)

    def dist_mi(a, b):
        return math.hypot((a[0] - b[0]) * 53.0, (a[1] - b[1]) * 69.0)

    out = []
    for pt in points:
        if pt is None:
            out.append(None)
            continue
        cx = int(math.floor(pt[0] / cell))
        cy = int(math.floor(pt[1] / cell))
        best = None
        best_d = max_mi
        ring = 0
        # Expand ring by ring; stop when the next ring cannot beat
        # the best distance found (a ring is at least ring*cell
        # degrees away, ~53 mi per degree of longitude here).
        while ring == 0 or (ring - 1) * cell * 53.0 <= best_d:
            for gx in range(cx - ring, cx + ring + 1):
                for gy in range(cy - ring, cy + ring + 1):
                    if max(abs(gx - cx), abs(gy - cy)) != ring:
                        continue
                    for nid in grid.get((gx, gy), ()):
                        d = dist_mi(pt, coords[nid])
                        if d <= best_d:
                            best, best_d = nid, d
            ring += 1
            if ring > 10:
                break
        out.append(best)
    return out


def add_intrazonal_samples(collector, path, coords, adj,
                           endpoint_pairs, paths_per_pair, snap_max_mi):
    """Read intrazonal_endpoint_samples.csv into tasks.

    Keeps at most endpoint_pairs pairs per zone, highest weight
    first (ties broken by node ids so the choice is deterministic).
    The demand script owns how representative the sample is; this
    only caps it.
    """
    rows = _read_rows(path)
    by_zone = defaultdict(list)
    for row in rows:
        zid = _i(_col(row, "zone_id", "from_zone_id", "zone"))
        if zid is None:
            collector.add_zero("intrazonal", None, None, None, None,
                               "unparseable zone id in endpoint samples")
            continue
        fn, tn = _node_pair(row)
        weight = _f(_col(row, "weight", "share", "count"), 0.0)
        by_zone[zid].append((row, fn, tn, weight))
    n_kept = 0
    for zid in sorted(by_zone):
        entries = by_zone[zid]
        # Snap coordinate-only rows before ranking, so ranking uses
        # real node ids for the tie-break.
        need_from = [( _f(_col(r, "from_lon", "origin_lon")),
                       _f(_col(r, "from_lat", "origin_lat")))
                     if fn is None else None
                     for (r, fn, _tn, _w) in entries]
        need_to = [(_f(_col(r, "to_lon", "dest_lon")),
                    _f(_col(r, "to_lat", "dest_lat")))
                   if tn is None else None
                   for (r, _fn, tn, _w) in entries]
        snapped_from = snap_nodes(
            coords, adj,
            [p if (p is not None and p[0] is not None
                   and p[1] is not None) else None
             for p in need_from], True, snap_max_mi)
        snapped_to = snap_nodes(
            coords, adj,
            [p if (p is not None and p[0] is not None
                   and p[1] is not None) else None
             for p in need_to], False, snap_max_mi)
        resolved = []
        for idx, (_row, fn, tn, weight) in enumerate(entries):
            if fn is None:
                fn = snapped_from[idx]
            if tn is None:
                tn = snapped_to[idx]
            resolved.append((fn, tn, weight))
        resolved.sort(key=lambda e: (-e[2],
                                     e[0] if e[0] is not None else -1,
                                     e[1] if e[1] is not None else -1))
        for fn, tn, _w in resolved[:endpoint_pairs]:
            if fn is None or tn is None:
                collector.add_zero(
                    "intrazonal", zid, zid, fn, tn,
                    "endpoint coordinates did not snap to a usable "
                    "node within %.2f mi" % snap_max_mi)
            elif fn == tn:
                collector.add_zero(
                    "intrazonal", zid, zid, fn, tn,
                    "both endpoints are the same node")
            else:
                collector.add("intrazonal", zid, zid, fn, tn,
                              k_target=paths_per_pair)
                n_kept += 1
        dropped = len(resolved) - min(len(resolved), endpoint_pairs)
        if dropped > 0:
            collector.notes.append(
                "intrazonal zone %d: kept %d of %d endpoint pairs"
                % (zid, min(len(resolved), endpoint_pairs),
                   len(resolved)))
    collector.notes.append(
        "intrazonal: %d rows over %d zones, %d endpoint-pair tasks"
        % (len(rows), len(by_zone), n_kept))
    return len(rows)


def collect_tasks(demand_dir, audit_dir, centroids, coords, adj, k,
                  intrazonal_endpoint_pairs=5,
                  intrazonal_paths_per_pair=1, snap_max_mi=1.0,
                  ee_pairs_path=None, extra_pairs=(),
                  origin_nodes=None, dest_nodes=None):
    """Find and read every demand file that exists. Returns the
    TaskCollector. extra_pairs is a list of (category, path) generic
    pair CSVs (from_zone_id, to_zone_id, from_node_id, to_node_id).
    origin_nodes/dest_nodes are centroid connector repair
    substitutes from repair_centroids()."""
    collector = TaskCollector(centroids, k, origin_nodes, dest_nodes)

    def maybe(name):
        path = os.path.join(demand_dir, name)
        return path if os.path.isfile(path) else None

    internal = maybe("internal_od_distribution.csv")
    if internal:
        collector.add_distribution(internal, "internal",
                                   nodes_required=False)
    warmup = maybe("warmup_od_distribution.csv")
    if warmup:
        collector.add_distribution(warmup, "warmup",
                                   nodes_required=False)
    for name in ("ei_ie_od_distribution.csv", "ei_od_distribution.csv",
                 "ie_od_distribution.csv"):
        path = maybe(name)
        if path:
            collector.add_distribution(path, "ei_ie",
                                       nodes_required=True)
    # EE: directed entry->exit pairs win over the older distribution.
    ee_path = ee_pairs_path
    if not ee_path:
        for folder in (audit_dir, demand_dir):
            cand = os.path.join(folder, "ee_od_pairs_directed.csv")
            if os.path.isfile(cand):
                ee_path = cand
                break
    if ee_path and os.path.isfile(ee_path):
        collector.add_distribution(ee_path, "ee", nodes_required=True)
    else:
        ee_dist = maybe("ee_od_distribution.csv")
        if ee_dist:
            collector.notes.append(
                "WARNING: using ee_od_distribution.csv; its crossing "
                "nodes may be one-way the wrong way (run "
                "find_ee_counterparts.py for directed entry/exit "
                "pairs)")
            collector.add_distribution(ee_dist, "ee",
                                       nodes_required=True)
    intra = maybe("intrazonal_endpoint_samples.csv")
    if intra:
        add_intrazonal_samples(collector, intra, coords, adj,
                               intrazonal_endpoint_pairs,
                               intrazonal_paths_per_pair, snap_max_mi)
    for category, path in extra_pairs:
        collector.add_distribution(path, category, nodes_required=True)
    return collector


# ----------------------------------------------------------------------
# Building and merging
# ----------------------------------------------------------------------

def _union_paths(entry, paths, max_per_key):
    """Append paths to a zone-pair entry with the EE union rules:
    skip exact duplicates and paths sharing over 85% of the shorter
    path's links with one already in the entry. Returns how many
    were appended."""
    seen = {tuple(p) for p in entry}
    entry_links = [{(a, b) for a, b in zip(p, p[1:])} for p in entry]
    added = 0
    for nodes in paths:
        if max_per_key and len(entry) >= max_per_key:
            break
        if tuple(nodes) in seen:
            continue
        cand = {(a, b) for a, b in zip(nodes, nodes[1:])}
        dup = False
        for old in entry_links:
            denom = min(len(cand), len(old))
            if denom and len(cand & old) / float(denom) > MAX_OVERLAP:
                dup = True
                break
        if dup:
            continue
        entry.append(list(nodes))
        seen.add(tuple(nodes))
        entry_links.append(cand)
        added += 1
    return added


def build_choice_sets(adj, link_cost, tasks, k=DEFAULT_K, max_rounds=0,
                      workers=1, max_paths_per_key=0, progress=True):
    """Compute paths for every task and union them by zone pair.

    tasks: list of Task. Returns (choice, ee_choice, stats) where
    choice is the merged {(oz, dz): [[nodes], ...]}, ee_choice holds
    only the paths generated for EE tasks, and stats carries the
    Dijkstra run count, origin count, covered links, and collisions.
    Each task's n_paths is filled in (paths generated for its node
    pair, before union dedupe).
    """
    if max_rounds <= 0:
        max_rounds = max(2 * k, 4)
    by_origin = defaultdict(list)
    for task in tasks:
        by_origin[task.from_node].append(task)
    jobs = []
    for origin in sorted(by_origin):
        dest_targets = {}
        for task in by_origin[origin]:
            dest_targets[task.to_node] = max(
                dest_targets.get(task.to_node, 0), task.k_target)
        jobs.append((origin, dest_targets))

    started = time.time()
    results = {}
    total_runs = 0
    if workers and workers > 1 and len(jobs) > 1:
        import multiprocessing
        with multiprocessing.Pool(
                processes=workers, initializer=_worker_init,
                initargs=(adj, link_cost, max_rounds)) as pool:
            for done, (origin, chosen, runs) in enumerate(
                    pool.imap(_worker_run, jobs), 1):
                results[origin] = chosen
                total_runs += runs
                if progress and (done % 50 == 0 or done == len(jobs)):
                    log("origins %d/%d (%.0f s elapsed)"
                        % (done, len(jobs), time.time() - started))
    else:
        for done, (origin, dest_targets) in enumerate(jobs, 1):
            chosen, runs = paths_from_origin(
                adj, link_cost, origin, dest_targets, max_rounds)
            results[origin] = chosen
            total_runs += runs
            if progress and (done % 50 == 0 or done == len(jobs)):
                log("origins %d/%d (%.0f s elapsed)"
                    % (done, len(jobs), time.time() - started))

    # Credit each task with the paths found for its node pair.
    task_paths = {}
    for task in tasks:
        found = results.get(task.from_node, {}).get(task.to_node, [])
        task.n_paths = len(found)
        if not found:
            if task.from_node not in adj:
                task.zero_reason = ("origin node has no outgoing links "
                                    "(wrong carriageway endpoint?)")
            else:
                task.zero_reason = "no path in the network"
        task_paths[task.key()] = [nodes for (nodes, _lids) in found]

    # Union into zone-pair entries, guided categories before EE.
    def task_order(task):
        return (min(CATEGORY_ORDER.get(c, 9) for c in task.categories),
                task.oz, task.dz, task.from_node, task.to_node)

    choice = {}
    ee_choice = {}
    key_categories = defaultdict(set)
    for task in sorted(tasks, key=task_order):
        paths = task_paths[task.key()]
        if not paths:
            continue
        key = (task.oz, task.dz)
        key_categories[key].update(task.categories)
        _union_paths(choice.setdefault(key, []), paths,
                     max_paths_per_key)
        if "ee" in task.categories:
            _union_paths(ee_choice.setdefault(key, []), paths,
                         max_paths_per_key)
    # An entry can only be empty if every path was deduped against
    # itself, which cannot happen for the first path; guard anyway,
    # because an empty entry crashes the agent generator.
    choice = {key: paths for key, paths in choice.items() if paths}
    ee_choice = {key: paths for key, paths in ee_choice.items() if paths}

    covered = set()
    for paths in choice.values():
        for nodes in paths:
            covered.update(zip(nodes, nodes[1:]))
    collisions = {key: sorted(cats) for key, cats in key_categories.items()
                  if len(cats) > 1}
    stats = {
        "origins": len(jobs),
        "dijkstra_runs": total_runs,
        "max_rounds": max_rounds,
        "seconds": time.time() - started,
        "covered_links": covered,
        "collisions": collisions,
    }
    return choice, ee_choice, stats


# ----------------------------------------------------------------------
# Coverage report
# ----------------------------------------------------------------------

def coverage_rows(tasks, zero_records):
    """Per-category requested/covered counts. A pair is requested
    once per category that asked for it; covered means at least one
    path was generated for its node pair."""
    cats = {}
    for task in tasks:
        for cat in task.categories:
            row = cats.setdefault(cat, {"category": cat, "requested": 0,
                                        "covered": 0, "zero": 0,
                                        "path_hist": Counter()})
            row["requested"] += 1
            row["path_hist"][task.n_paths] += 1
            if task.n_paths > 0:
                row["covered"] += 1
            else:
                row["zero"] += 1
    for rec in zero_records:
        row = cats.setdefault(rec["category"],
                              {"category": rec["category"],
                               "requested": 0, "covered": 0, "zero": 0,
                               "path_hist": Counter()})
        row["requested"] += 1
        row["zero"] += 1
        row["path_hist"][0] += 1
    return [cats[c] for c in sorted(
        cats, key=lambda c: CATEGORY_ORDER.get(c, 9))]


def write_coverage(audit_dir, tasks, zero_records, choice, ee_choice,
                   stats, link_stats, notes, k):
    os.makedirs(audit_dir, exist_ok=True)
    rows = coverage_rows(tasks, zero_records)
    zero_all = list(zero_records)
    for task in tasks:
        if task.n_paths == 0:
            for cat in sorted(task.categories):
                zero_all.append({
                    "category": cat, "from_zone": task.oz,
                    "to_zone": task.dz, "from_node": task.from_node,
                    "to_node": task.to_node,
                    "reason": task.zero_reason or "no path"})
    zero_all.sort(key=lambda r: (CATEGORY_ORDER.get(r["category"], 9),
                                 r["from_zone"] or -1,
                                 r["to_zone"] or -1))

    summary_path = os.path.join(audit_dir, "choice_set_coverage.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\r\n")
        w.writerow(["category", "pairs_requested", "pairs_with_paths",
                    "pairs_zero", "paths_per_pair_distribution"])
        for row in rows:
            hist = ";".join("%d:%d" % (n, row["path_hist"][n])
                            for n in sorted(row["path_hist"]))
            w.writerow([row["category"], row["requested"],
                        row["covered"], row["zero"], hist])

    zero_path = os.path.join(audit_dir, "choice_set_zero_pairs.csv")
    with open(zero_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\r\n")
        w.writerow(["category", "from_zone", "to_zone", "from_node",
                    "to_node", "reason"])
        for rec in zero_all:
            w.writerow([rec["category"], rec["from_zone"],
                        rec["to_zone"], rec["from_node"],
                        rec["to_node"], rec["reason"]])

    key_hist = Counter(len(paths) for paths in choice.values())
    n_paths = sum(len(paths) for paths in choice.values())
    covered = stats["covered_links"]
    lines = []
    lines.append("Choice-set coverage report")
    lines.append("==========================")
    lines.append("k=%d, penalty x%.1f, max overlap %.2f, max rounds %d"
                 % (k, PENALTY, MAX_OVERLAP, stats["max_rounds"]))
    lines.append("origins grouped: %d, Dijkstra runs: %d, build time "
                 "%.1f s" % (stats["origins"], stats["dijkstra_runs"],
                             stats["seconds"]))
    lines.append("network: %d link rows, %d usable directed edges, "
                 "%d skipped, %d distinct node pairs"
                 % (link_stats["rows"], link_stats["usable_edges"],
                    link_stats["skipped"],
                    link_stats["distinct_node_pairs"]))
    lines.append("")
    lines.append("Per category (pairs requested / with >=1 path / zero):")
    for row in rows:
        hist = ", ".join("%d paths: %d" % (n, row["path_hist"][n])
                         for n in sorted(row["path_hist"]))
        lines.append("  %-11s %7d / %7d / %d   (%s)"
                     % (row["category"], row["requested"],
                        row["covered"], row["zero"], hist))
    lines.append("")
    lines.append("Merged choice_sets.pkl: %d zone pairs, %d paths"
                 % (len(choice), n_paths))
    lines.append("  paths per zone pair: %s"
                 % ", ".join("%d: %d" % (n, key_hist[n])
                             for n in sorted(key_hist)))
    lines.append("EE-only ee_choice_sets.pkl: %d zone pairs, %d paths"
                 % (len(ee_choice),
                    sum(len(p) for p in ee_choice.values())))
    if link_stats["distinct_node_pairs"]:
        lines.append("Links covered by at least one path: %d of %d "
                     "distinct directed node pairs (%.1f%%)"
                     % (len(covered),
                        link_stats["distinct_node_pairs"],
                        100.0 * len(covered)
                        / link_stats["distinct_node_pairs"]))
    collisions = stats["collisions"]
    lines.append("")
    lines.append("Zone keys shared by more than one category: %d"
                 % len(collisions))
    for key in sorted(collisions)[:50]:
        lines.append("  %s: %s" % (key, "+".join(collisions[key])))
    if len(collisions) > 50:
        lines.append("  ... and %d more" % (len(collisions) - 50))
    if notes:
        lines.append("")
        lines.append("Input notes:")
        for note in notes:
            lines.append("  " + note)
    lines.append("")
    lines.append("Zero-path pairs: %d (full list in "
                 "choice_set_zero_pairs.csv)" % len(zero_all))
    for rec in zero_all[:50]:
        lines.append("  %s zone %s node %s -> zone %s node %s: %s"
                     % (rec["category"], rec["from_zone"],
                        rec["from_node"], rec["to_zone"],
                        rec["to_node"], rec["reason"]))
    if len(zero_all) > 50:
        lines.append("  ... and %d more" % (len(zero_all) - 50))
    report_path = os.path.join(audit_dir,
                               "choice_set_coverage_report.txt")
    with open(report_path, "w", newline="", encoding="utf-8") as fh:
        fh.write("\r\n".join(lines) + "\r\n")
    return {"rows": rows, "zero": zero_all,
            "report_path": report_path, "summary_path": summary_path,
            "zero_path": zero_path}


def retry_zero_centroid_tasks(adj, link_cost, tasks, choice, stats,
                              centroids, origin_nodes, dest_nodes,
                              coords, k, max_rounds, workers,
                              max_paths_per_key, max_mi, progress=True):
    """Retry pathless non-EE/intrazonal tasks with substitute
    centroid endpoints.

    Covers centroids that have links in both directions yet are
    unreachable (destination zones 125/174 on the 2026-12-15 run):
    the pre-pass repair cannot see those, only the failed paths
    can. Each round advances the destination substitute to the
    next-nearest usable node (origin substitute once destination
    candidates run out), up to three rounds. Mutates the tasks'
    endpoints and n_paths, unions any paths found into choice, and
    returns (substitutions, notes) for the audit trail. Tasks whose
    endpoints are not zone centroids (crossing entry/exit nodes)
    are never touched.
    """
    substitutions = []
    notes = []
    tried = {}   # (zone, direction) -> set of nodes already used

    def endpoint_zone(task, direction):
        if direction == "origin":
            zone, node = task.oz, task.from_node
            known = {centroids.get(zone), origin_nodes.get(zone)}
        else:
            zone, node = task.dz, task.to_node
            known = {centroids.get(zone), dest_nodes.get(zone)}
        known.discard(None)
        known |= tried.get((zone, direction), set())
        return zone if node in known else None

    def next_substitute(zone, direction):
        centroid = centroids.get(zone)
        point = coords.get(centroid)
        if point is None:
            return None, None
        exclude = {centroid} | tried.get((zone, direction), set())
        cands = nearest_usable_nodes(
            coords, adj, point, direction == "origin",
            exclude=exclude, limit=1)
        if cands and cands[0][0] <= max_mi:
            return cands[0][1], cands[0][0]
        return None, None

    for round_no in range(1, 4):
        zero = [t for t in tasks if t.n_paths == 0
                and not t.categories <= {"ee", "intrazonal"}]
        if not zero:
            break
        retry = []
        for task in zero:
            # Destination first (the 125/174 pattern), origin once
            # destination substitutes are exhausted or inapplicable.
            moved = False
            for direction in ("destination", "origin"):
                zone = endpoint_zone(task, direction)
                if zone is None:
                    continue
                sub, dist = next_substitute(zone, direction)
                if sub is None:
                    continue
                old = (task.to_node if direction == "destination"
                       else task.from_node)
                tried.setdefault((zone, direction), set()).add(old)
                tried[(zone, direction)].add(sub)
                if direction == "destination":
                    task.to_node = sub
                else:
                    task.from_node = sub
                substitutions.append({
                    "zone": zone, "direction": direction,
                    "centroid_node": centroids.get(zone),
                    "substitute_node": sub,
                    "dist_mi": round(dist, 3),
                    "reason": "retry round %d after zero path "
                              "(replaced node %d)" % (round_no, old)})
                notes.append(
                    "centroid repair retry %d: zone %d %s node %d "
                    "-> node %d (%.2f mi from centroid) for pair "
                    "(%d, %d)" % (round_no, zone, direction, old,
                                  sub, dist, task.oz, task.dz))
                moved = True
                break
            if moved:
                task.zero_reason = ""
                retry.append(task)
        if not retry:
            break
        if progress:
            log("centroid repair retry %d: %d zero-path task(s) with "
                "substitute endpoints" % (round_no, len(retry)))
        found, _ee, retry_stats = build_choice_sets(
            adj, link_cost, retry, k=k, max_rounds=max_rounds,
            workers=workers, max_paths_per_key=max_paths_per_key,
            progress=progress)
        for key, paths in found.items():
            _union_paths(choice.setdefault(key, []), paths,
                         max_paths_per_key)
        stats["dijkstra_runs"] += retry_stats["dijkstra_runs"]
        stats["seconds"] += retry_stats["seconds"]
    covered = set()
    for paths in choice.values():
        for nodes in paths:
            covered.update(zip(nodes, nodes[1:]))
    stats["covered_links"] = covered
    return substitutions, notes


def write_centroid_substitutions(audit_dir, substitutions):
    os.makedirs(audit_dir, exist_ok=True)
    path = os.path.join(audit_dir, "centroid_substitutions.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\r\n")
        w.writerow(["zone", "direction", "centroid_node",
                    "substitute_node", "dist_mi", "reason"])
        for rec in substitutions:
            w.writerow([rec["zone"], rec["direction"],
                        rec["centroid_node"], rec["substitute_node"],
                        rec["dist_mi"], rec["reason"]])
    return path


# ----------------------------------------------------------------------
# Top level
# ----------------------------------------------------------------------

def build_all(network_dir, demand_dir, choice_dir, audit_dir,
              k=DEFAULT_K, workers=1, max_rounds=0,
              intrazonal_endpoint_pairs=5, intrazonal_paths_per_pair=1,
              snap_max_mi=1.0, ee_pairs_path=None, centroids_path=None,
              extra_pairs=(), max_paths_per_key=0, progress=True,
              centroid_repair_max_mi=CENTROID_REPAIR_MAX_MI):
    """Read network + demand, build, write pickles and coverage.

    Returns a result dict (choice, ee_choice, coverage, stats,
    paths written). Raises ValueError on unusable inputs; zero-path
    pairs are reported in the result, not raised, so the caller
    decides whether they are fatal.
    """
    link_path = os.path.join(network_dir, "input_link.csv")
    node_path = os.path.join(network_dir, "input_node.csv")
    if not os.path.isfile(link_path):
        raise ValueError("input_link.csv not found: %s" % link_path)
    if progress:
        log("loading network from %s ..." % link_path)
    adj, link_cost, link_stats = load_links(link_path)
    coords, centroids, dup_zones = load_nodes(node_path)
    if centroids_path:
        centroids = load_centroid_csv(centroids_path)
        dup_zones = []
    elif dup_zones:
        raise ValueError(
            "zones with more than one centroid node in %s: %s "
            "(pass --centroids with a zone_id,node_id CSV to choose)"
            % (node_path, dup_zones[:20]))
    if progress:
        log("links: %d rows, %d usable, %d skipped; %d zone "
            "centroids, %d nodes with coordinates"
            % (link_stats["rows"], link_stats["usable_edges"],
               link_stats["skipped"], len(centroids), len(coords)))

    origin_nodes, dest_nodes, substitutions, repair_notes = \
        repair_centroids(centroids, coords, adj,
                         max_mi=centroid_repair_max_mi)
    if progress:
        for note in repair_notes:
            log(note)
    collector = collect_tasks(
        demand_dir, audit_dir, centroids, coords, adj, k,
        intrazonal_endpoint_pairs=intrazonal_endpoint_pairs,
        intrazonal_paths_per_pair=intrazonal_paths_per_pair,
        snap_max_mi=snap_max_mi, ee_pairs_path=ee_pairs_path,
        extra_pairs=extra_pairs, origin_nodes=origin_nodes,
        dest_nodes=dest_nodes)
    collector.notes = repair_notes + collector.notes
    tasks = list(collector.tasks.values())
    if not tasks and not collector.zero:
        raise ValueError(
            "no demand files found in %s (looked for internal/"
            "warmup/ei_ie/ee distributions, ee_od_pairs_directed.csv "
            "in %s, intrazonal_endpoint_samples.csv)"
            % (demand_dir, audit_dir))
    if progress:
        for note in collector.notes:
            log(note)
        log("tasks: %d distinct node pairs, %d pairs not attemptable"
            % (len(tasks), len(collector.zero)))

    choice, ee_choice, stats = build_choice_sets(
        adj, link_cost, tasks, k=k, max_rounds=max_rounds,
        workers=workers, max_paths_per_key=max_paths_per_key,
        progress=progress)

    retry_subs, retry_notes = retry_zero_centroid_tasks(
        adj, link_cost, tasks, choice, stats, centroids,
        origin_nodes, dest_nodes, coords, k, max_rounds, workers,
        max_paths_per_key, centroid_repair_max_mi,
        progress=progress)
    substitutions = substitutions + retry_subs
    collector.notes.extend(retry_notes)
    if progress:
        for note in retry_notes:
            log(note)
    write_centroid_substitutions(audit_dir, substitutions)

    os.makedirs(choice_dir, exist_ok=True)
    choice_path = os.path.join(choice_dir, "choice_sets.pkl")
    with open(choice_path, "wb") as fh:
        pickle.dump(choice, fh, protocol=4)
    ee_path = os.path.join(choice_dir, "ee_choice_sets.pkl")
    with open(ee_path, "wb") as fh:
        pickle.dump(ee_choice, fh, protocol=4)
    # Verify what was written loads back in the runner's format.
    for path, expect in ((choice_path, choice), (ee_path, ee_choice)):
        with open(path, "rb") as fh:
            check = pickle.load(fh)
        if len(check) != len(expect) or any(
                not paths or any(len(p) < 2 for p in paths)
                for paths in check.values()):
            raise ValueError("verification failed for %s" % path)
    coverage = write_coverage(audit_dir, tasks, collector.zero, choice,
                              ee_choice, stats, link_stats,
                              collector.notes, k)
    if progress:
        log("wrote %s (%d zone pairs) and %s (%d EE zone pairs)"
            % (choice_path, len(choice), ee_path, len(ee_choice)))
        log("coverage: %s" % coverage["report_path"])
        for row in coverage["rows"]:
            log("  %-11s %d/%d pairs with paths, %d zero"
                % (row["category"], row["covered"], row["requested"],
                   row["zero"]))
    return {"choice": choice, "ee_choice": ee_choice, "tasks": tasks,
            "coverage": coverage, "stats": stats,
            "link_stats": link_stats, "choice_path": choice_path,
            "ee_path": ee_path, "notes": collector.notes,
            "centroid_substitutions": substitutions}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Build k-path choice sets for the rebuilt "
                    "Baltimore demand (see module docstring).")
    ap.add_argument("--root", default=None,
                    help="baltimore_files folder; network/, demand/, "
                         "choice_sets/, audit/ are taken from it "
                         "unless overridden below")
    ap.add_argument("--network-dir", default=None,
                    help="folder with input_link.csv/input_node.csv")
    ap.add_argument("--demand-dir", default=None,
                    help="folder with the distribution CSVs")
    ap.add_argument("--choice-dir", default=None,
                    help="where choice_sets.pkl/ee_choice_sets.pkl go")
    ap.add_argument("--audit-dir", default=None,
                    help="where the coverage report goes (also where "
                         "ee_od_pairs_directed.csv is looked for)")
    ap.add_argument("--k", type=int, default=DEFAULT_K,
                    help="paths per OD pair (default 5)")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel origin workers (default 1; results "
                         "are identical, merging stays in this process)")
    ap.add_argument("--max-rounds", type=int, default=0,
                    help="penalty rounds per origin (default max(2k,4), "
                         "as in build_ee_choice_sets.py)")
    ap.add_argument("--intrazonal-endpoint-pairs", type=int, default=5,
                    help="representative endpoint pairs kept per zone "
                         "(default 5)")
    ap.add_argument("--intrazonal-paths-per-pair", type=int, default=1,
                    help="paths per intrazonal endpoint pair "
                         "(default 1, so a zone gets about k paths "
                         "spread over distinct real endpoints)")
    ap.add_argument("--snap-max-mi", type=float, default=1.0,
                    help="max distance to snap intrazonal endpoint "
                         "coordinates to a node (default 1.0 mi)")
    ap.add_argument("--ee-pairs", default=None,
                    help="directed EE pairs CSV (entry node -> exit "
                         "node); default: audit/ee_od_pairs_directed.csv")
    ap.add_argument("--centroids", default=None,
                    help="zone_id,node_id CSV overriding the "
                         "input_node.csv zone_id centroids")
    ap.add_argument("--pairs-csv", action="append", default=[],
                    metavar="CATEGORY=PATH",
                    help="extra generic pair CSV with from_zone_id, "
                         "to_zone_id, from_node_id, to_node_id "
                         "(repeatable)")
    ap.add_argument("--max-paths-per-key", type=int, default=0,
                    help="cap paths in one merged zone-pair entry "
                         "(default 0 = no cap, as in the EE union)")
    ap.add_argument("--centroid-repair-max-mi", type=float,
                    default=CENTROID_REPAIR_MAX_MI,
                    help="max distance for a substitute node when a "
                         "zone centroid cannot start/end a path "
                         "(default 2.0 mi)")
    ap.add_argument("--allow-zero-pairs", action="store_true",
                    help="exit 0 even if some requested pairs got "
                         "zero paths (default: exit 3)")
    args = ap.parse_args(argv)
    if args.k < 1:
        ap.error("--k must be >= 1")

    def folder(explicit, sub):
        if explicit:
            return explicit
        if args.root:
            return os.path.join(args.root, sub)
        return None

    network_dir = folder(args.network_dir, "network")
    demand_dir = folder(args.demand_dir, "demand")
    choice_dir = folder(args.choice_dir, "choice_sets")
    audit_dir = folder(args.audit_dir, "audit")
    if not all((network_dir, demand_dir, choice_dir, audit_dir)):
        ap.error("give --root or all of --network-dir/--demand-dir/"
                 "--choice-dir/--audit-dir")
    extra_pairs = []
    for spec in args.pairs_csv:
        if "=" not in spec:
            ap.error("--pairs-csv needs CATEGORY=PATH, got %r" % spec)
        category, path = spec.split("=", 1)
        extra_pairs.append((category.strip(), path.strip()))
    try:
        result = build_all(
            network_dir, demand_dir, choice_dir, audit_dir, k=args.k,
            workers=args.workers, max_rounds=args.max_rounds,
            intrazonal_endpoint_pairs=args.intrazonal_endpoint_pairs,
            intrazonal_paths_per_pair=args.intrazonal_paths_per_pair,
            snap_max_mi=args.snap_max_mi, ee_pairs_path=args.ee_pairs,
            centroids_path=args.centroids, extra_pairs=extra_pairs,
            max_paths_per_key=args.max_paths_per_key,
            centroid_repair_max_mi=args.centroid_repair_max_mi)
    except (ValueError, OSError) as e:
        print("[choice] ERROR: %s" % e, file=sys.stderr)
        return 1
    n_zero = len(result["coverage"]["zero"])
    if n_zero and not args.allow_zero_pairs:
        print("[choice] ERROR: %d requested pair(s) got zero paths; "
              "see audit/choice_set_zero_pairs.csv (outputs were "
              "still written; --allow-zero-pairs to accept)"
              % n_zero, file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
