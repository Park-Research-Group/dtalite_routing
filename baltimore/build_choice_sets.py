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
to_node). Internal pairs run centroid to centroid (or between
distributed real-endpoint connectors when endpoint_samples.csv is
present; see below), EI pairs run crossing entry node to centroid
(or to a distributed internal connector), IE the mirror, EE entry
to exit, and intrazonal pairs run between representative real
trip-end nodes inside the zone. Because the runner keys choice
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
  endpoint_samples.csv  (optional; absent = centroid loading,
      exactly as before distributed endpoints existed)
      category, from_zone_id, to_zone_id, from_node_id, to_node_id,
      from_lon, from_lat, to_lon, to_lat, weight
      Real trip-end coordinates per distribution pair, so interzonal
      trips do not all load at one centroid node. category is
      internal, warmup, ei_ie, or ei_ie_warmup. internal/warmup rows
      carry both trip ends as lon/lat (node ids blank, oz != dz);
      ei_ie/ei_ie_warmup rows carry the distribution row's zone and
      node ids, where the external zone is a pseudo zone from
      ei_ie_gateways.py. Gateway rows (tiers 2/3) carry lon/lat only
      on the internal end, because the gateway node is the external
      end. Tier-1 rows carry both ends, and this builder snaps and
      clusters the external end exactly like an internal trip end:
      same direction-aware snap, same connectors per zone, same
      connector-pair cap per zone pair. weight
      sums per pair to the leg count. Samples are matched to
      distribution pairs by (oz, dz, from_node, to_node) identity
      across categories, because the rebuild folds EI/IE rows into
      the internal/warmup distributions while their samples keep the
      ei_ie category.

Distributed endpoints: the runner picks a path uniformly at random
from the (oz, dz) list and takes the agent's endpoints from that
path, so endpoint frequency is encoded as path multiplicity in the
list (duplicates are intentional and bypass the union dedupe).
Sample ends snap direction-aware (origin needs outgoing links, dest
incoming) to the nearest usable node within --snap-max-mi (1.0 mi);
snap failures drop the sample's weight and are counted. Per
zone-direction, the top --connectors-per-zone (8) snapped nodes by
weight become that zone's connectors and every other snapped node
maps to its nearest selected connector, which bounds the distinct
origin nodes the Dijkstra grouping sees. Per (category, oz, dz,
crossing identity) the top --endpoint-connector-pairs (5) connector
pairs by weight share --endpoint-slots (20) list slots in proportion
to weight (largest remainder, at least one slot each); each pair
generates up to that many distinct penalty-alternate paths and any
remaining slots duplicate its best path. Slot lists concatenate
across categories sharing a key, so an internal+warmup key carries
both mixes and peak and warmup agents draw from the combined list
(an approximation: the endpoint mix is shared between periods).
Distribution pairs with no usable samples fall back to the centroid
task (k paths, repair/retry unchanged); if every connector pair for
a pair fails to find a path, it likewise falls back to a centroid
task with retry. A pair counts as zero-path only when it ends with
no paths at all. EE and intrazonal handling is unchanged, and
--max-paths-per-key caps only non-endpoint paths, never slot lists.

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
left alone and flagged). Pairs still pathless after that are retried
with next-nearest substitutes for their centroid endpoints:
destination first, then origin and destination alternating, each
capped at five candidates per task (origin advancement covers an
origin centroid trapped in a directed component that reaches some
destinations but not others). Healthy centroids are never changed,
EE crossing nodes are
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

Zone-key collisions: EI/IE doesn't have them any more. Gateways and
snapped external zones carry their own pseudo zone ids, allocated
above every id in input_zone.csv and then written into the output
copy of that file by the coordinator. That last step is the whole
trick, because the engine silently skips an agent whose zone isn't
defined there; a defined zone with real endpoint nodes needs
nothing else. So an EI/IE zone pair can't collide with an internal
or EE zone pair, and two gateways can't union into one entry. Peak
and warmup still share a key when they share a zone pair, by design,
EE doesn't enter the merged file at all now. Its crossing zones
are ordinary zone ids, so the old union put highway-stub paths
under internal zone pairs; EE agents have always read the separate
ee_choice_sets.pkl, and downstream loaders treat them as frozen
background by id band.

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
# Zero-path retry: destination substitutes advance first (the
# unreachable-destination pattern), then origin and destination
# alternate, each capped per task. Origin advancement matters when
# the origin centroid sits in a directed component that reaches
# some destinations but not others (zone 139, 2026-12-15 run: all
# 334 remaining internal zero pairs shared from_zone 139).
RETRY_MAX_ROUNDS = 12
RETRY_MAX_ORIGIN_CANDIDATES = 5
RETRY_MAX_DEST_CANDIDATES = 5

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

# Distributed endpoints (endpoint_samples.csv). Sample categories map
# to the distribution category whose agents draw from their slots;
# ei_ie_warmup agents are warmup agents. A distribution category is
# "served" by its own sample categories (folded EI/IE rows sit in the
# internal/warmup distributions but keep ei_ie samples).
SAMPLE_CATEGORY_ORDER = {"internal": 0, "ei_ie": 1, "warmup": 3,
                         "ei_ie_warmup": 3}
SAMPLE_TO_CATEGORY = {"internal": "internal", "warmup": "warmup",
                      "ei_ie": "ei_ie", "ei_ie_warmup": "warmup"}
CATEGORY_SAMPLES = {"internal": {"internal", "ei_ie"},
                    "warmup": {"warmup", "ei_ie_warmup"},
                    "ei_ie": {"ei_ie"}}
ENDPOINT_CATEGORIES = ("internal", "warmup", "ei_ie")
CONNECTORS_PER_ZONE = 8
ENDPOINT_SLOTS = 20
ENDPOINT_CONNECTOR_PAIRS = 5
# Endpoint mode only: stop penalty rounds for an origin after this
# many consecutive rounds accept no new path for any remaining
# destination. Without it, an origin whose destinations ask for up
# to 20 distinct paths runs every round to the cap even when the
# overlap rule has long stopped accepting alternates. Centroid-only
# builds keep the original round behaviour exactly.
ENDPOINT_STAGNATION_ROUNDS = 3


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


def _header_index(header):
    """Column name -> index, replicating csv.DictReader semantics:
    when a header name repeats, the LAST occurrence wins (DictReader
    builds each row dict by zipping fieldnames with the row)."""
    index = {}
    for i, name in enumerate(header or ()):
        index[name] = i
    return index


def _cell(row, idx):
    """row[idx] with DictReader's restval: short rows read as None,
    absent columns (idx None) read as None."""
    if idx is None or idx >= len(row):
        return None
    return row[idx]


def _col_idx(row, indices):
    """_col() over pre-resolved column indices: first value that is
    not None and not empty, else None."""
    for idx in indices:
        value = _cell(row, idx)
        if value not in (None, ""):
            return value
    return None


# ----------------------------------------------------------------------
# Network loading (adapted from build_ee_choice_sets.py)
# ----------------------------------------------------------------------

def load_links(path):
    """Read input_link.csv. Returns (adj, link_cost, stats).

    adj: {from_node: [(to_node, base_cost, link_id), ...]} with
    base_cost = length / speed in hours. Unusable rows are skipped
    and counted by reason. The filter also matches the engine's
    reader (mode and type codes, zero lanes/capacity/speed limit),
    because a choice-set path over a link the engine doesn't load
    is a path no agent can drive. Duplicate directed links keep
    the first row, the pipeline's standing rule.
    """
    link_type_codes = {}
    type_path = os.path.join(os.path.dirname(os.path.abspath(path)),
                             "input_link_type.csv")
    if os.path.isfile(type_path):
        with open(type_path, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                if _i(r.get("link_type")) is not None:
                    link_type_codes[_i(r.get("link_type"))] = (
                        r.get("type_code") or "a").strip()
    seen_pairs = set()
    adj = defaultdict(list)
    link_cost = {}
    stats = {"rows": 0, "skipped": 0, "bad_id_or_nodes": 0,
             "bad_length": 0, "bad_cost": 0, "engine_skipped": 0,
             "duplicates": 0}
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        rows = csv.reader(fh)
        header = next(rows, None)
        index = _header_index(header)
        for col in ("link_id", "from_node_id", "to_node_id", "length"):
            if col not in index:
                raise ValueError("column '%s' missing from %s" % (col, path))
        i_lid = index["link_id"]
        i_u = index["from_node_id"]
        i_v = index["to_node_id"]
        i_length = index["length"]
        i_speed = index.get("free_speed")
        i_ltype = index.get("link_type_name")
        i_mode = index.get("mode_code")
        i_type = index.get("link_type")
        i_lanes = index.get("number_of_lanes")
        i_cap = index.get("lane_capacity_in_vhc_per_hour")
        i_limit = index.get("speed_limit")
        i_dir = index.get("direction")
        for row in rows:
            if not row:
                continue    # DictReader skips blank rows
            stats["rows"] += 1
            lid = _i(_cell(row, i_lid))
            u = _i(_cell(row, i_u))
            v = _i(_cell(row, i_v))
            length = _f(_cell(row, i_length))
            if lid is None or u is None or v is None or u == v:
                stats["skipped"] += 1
                stats["bad_id_or_nodes"] += 1
                continue
            if length is None or length <= 0:
                stats["skipped"] += 1
                stats["bad_length"] += 1
                continue
            mode = str(_cell(row, i_mode) or "").strip().lower()
            code = link_type_codes.get(_i(_cell(row, i_type)), "a")
            lanes = _f(_cell(row, i_lanes))
            lane_cap = _f(_cell(row, i_cap))
            limit = _f(_cell(row, i_limit))
            if (mode in ("w", "t", "b", "n") or "n" in code
                    or "b" in code
                    or (i_lanes is not None and not (lanes and lanes > 0))
                    or (i_cap is not None
                        and not (lane_cap and lane_cap >= 1))
                    or (i_limit is not None
                        and not (limit and limit >= 1))):
                stats["skipped"] += 1
                stats["engine_skipped"] += 1
                continue
            speed = _f(_cell(row, i_speed))
            if speed is None or speed <= 0:
                ltype = str(_cell(row, i_ltype) or "").strip().lower()
                speed = DEFAULT_SPEED.get(ltype, FALLBACK_SPEED)
            cost = length / speed
            if not (cost > 0) or not math.isfinite(cost):
                stats["skipped"] += 1
                stats["bad_cost"] += 1
                continue
            direction = _i(_cell(row, i_dir))
            pairs = ([(u, v), (v, u)] if direction == 0
                     else [(v, u)] if direction == -1 else [(u, v)])
            for a, b in pairs:
                if (a, b) in seen_pairs:
                    stats["duplicates"] += 1
                    continue
                seen_pairs.add((a, b))
                adj[a].append((b, cost, lid))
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
        rows = csv.reader(fh)
        index = _header_index(next(rows, None))
        i_nid = index.get("node_id")
        i_lon = tuple(index.get(n) for n in ("lon", "longitude", "x"))
        i_lat = tuple(index.get(n) for n in ("lat", "latitude", "y"))
        i_zid = index.get("zone_id")
        for row in rows:
            if not row:
                continue    # DictReader skips blank rows
            nid = _i(_cell(row, i_nid))
            if nid is None:
                continue
            lon = _f(_col_idx(row, i_lon))
            lat = _f(_col_idx(row, i_lat))
            if lon is not None and lat is not None:
                coords[nid] = (lon, lat)
            zid = _i(_cell(row, i_zid))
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
    adj_get = adj.get
    penalized_get = penalized.get
    dist_get = dist.get
    heappop = heapq.heappop
    heappush = heapq.heappush
    inf = math.inf
    while heap and remaining:
        d, u = heappop(heap)
        if d > dist_get(u, inf):
            continue
        if u in remaining:
            remaining.discard(u)
            if not remaining:
                break
        for v, base, lid in adj_get(u, ()):
            nd = d + penalized_get(lid, base)
            if nd < dist_get(v, inf):
                dist[v] = nd
                parent[v] = (u, lid)
                heappush(heap, (nd, v))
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


def paths_from_origin(adj, link_cost, origin, dest_targets, max_rounds,
                      stagnation_limit=None):
    """Diverse paths from one origin node to several destinations.

    dest_targets: {dest_node: k_target}. Returns
    ({dest_node: [[nodes], ...]}, n_dijkstra_runs); link ids are
    only needed for the overlap rule and stay local, which also
    keeps worker results small. This is
    build_ee_choices' per-origin loop, generalized so different
    destinations can ask for different counts (intrazonal endpoint
    pairs ask for 1 by default, endpoint connector pairs for their
    slot count, everything else for k). stagnation_limit (endpoint
    mode only) stops after that many consecutive rounds accept no
    new path; None keeps the original behaviour.
    """
    chosen = {tn: [] for tn in dest_targets}
    chosen_sets = {tn: [] for tn in dest_targets}
    penalized = {}
    runs = 0
    stagnant = 0
    for _round in range(max_rounds):
        need = [tn for tn in dest_targets
                if len(chosen[tn]) < dest_targets[tn] and tn != origin]
        if not need:
            break
        runs += 1
        _dist, parent = dijkstra(adj, penalized, origin, need)
        progressed = False
        accepted = 0
        round_lids = set()
        for tn in need:
            nodes, lids = reconstruct(parent, origin, tn)
            if nodes is None:
                continue
            progressed = True
            cand = set(lids)
            if all(len(cand & old) <= MAX_OVERLAP * len(lids)
                   for old in chosen_sets[tn]):
                chosen[tn].append((nodes, lids))
                chosen_sets[tn].append(cand)
                accepted += 1
            round_lids.update(lids)
        _penalize(penalized, link_cost, sorted(round_lids))
        if not progressed:
            break
        if stagnation_limit:
            stagnant = stagnant + 1 if accepted == 0 else 0
            if stagnant >= stagnation_limit:
                break
    # Guarantee at least one path per reachable destination. One
    # Dijkstra for every guarantee target, not one per destination:
    # parent updates require strict improvement (nd < dist), so a
    # target's parent chain is final the moment it is settled and
    # settling further targets cannot change it. The paths are
    # therefore identical to per-destination runs; only the run
    # count in stats drops.
    guarantee = [tn for tn in dest_targets
                 if not chosen[tn] and tn != origin]
    if guarantee:
        runs += 1
        _dist, parent = dijkstra(adj, {}, origin, guarantee)
        for tn in guarantee:
            nodes, lids = reconstruct(parent, origin, tn)
            if nodes is not None:
                chosen[tn].append((nodes, lids))
    return ({tn: [nodes for (nodes, _lids) in paths]
             for tn, paths in chosen.items()}, runs)


# Worker state for --workers > 1 (set once per process).
_WORKER = {}


def _worker_init(adj, link_cost, max_rounds, stagnation_limit=None):
    _WORKER["adj"] = adj
    _WORKER["link_cost"] = link_cost
    _WORKER["max_rounds"] = max_rounds
    _WORKER["stagnation_limit"] = stagnation_limit


def _worker_run(job):
    origin, dest_targets = job
    chosen, runs = paths_from_origin(
        _WORKER["adj"], _WORKER["link_cost"], origin, dest_targets,
        _WORKER["max_rounds"], _WORKER.get("stagnation_limit"))
    return origin, chosen, runs


# ----------------------------------------------------------------------
# Tasks: what the demand files ask for
# ----------------------------------------------------------------------

class Task(object):
    """One requested node pair under one zone-pair key.

    categories is a set because the same node pair can be asked for
    by two categories (warmup duplicating internal, say); it is
    computed once and credited to both in the coverage report.
    k_target is how many distinct paths this task wants before the
    union. kind is "centroid" (distribution pair loaded at its
    centroid/crossing identity nodes), "endpoint" (one connector
    pair of a distributed-endpoint group; slots is its list
    multiplicity, k_target the distinct paths to generate for it),
    "ee", "intrazonal", or "extra" (--pairs-csv). paths holds the
    distinct paths found for this task, filled in by the build.
    """

    __slots__ = ("oz", "dz", "from_node", "to_node", "categories",
                 "k_target", "n_paths", "zero_reason", "kind",
                 "slots", "group_category", "paths")

    def __init__(self, oz, dz, from_node, to_node, category, k_target,
                 kind="centroid", slots=0, group_category=None):
        self.oz = oz
        self.dz = dz
        self.from_node = from_node
        self.to_node = to_node
        self.categories = ({category} if isinstance(category, str)
                           else set(category))
        self.k_target = k_target
        self.n_paths = 0
        self.zero_reason = ""
        self.kind = kind
        self.slots = slots
        self.group_category = group_category
        self.paths = []

    def key(self):
        return (self.oz, self.dz, self.from_node, self.to_node)


class PairRecord(object):
    """One requested distribution pair, by node identity.

    Keyed by (oz, dz, from_node, to_node) after centroid repair, so
    a folded EI/IE row (internal category, crossing/centroid nodes)
    and the same row in ei_ie_od_distribution.csv are one record
    with both categories, and endpoint samples match it by identity
    whatever their category. Coverage counts records, not tasks: a
    record is covered when any of its tasks produced paths (slot
    lists, centroid fallback, EE, intrazonal), zero only when none
    did. groups maps a sample category to its selected connector
    pairs [(from_node, to_node, slots, weight), ...].
    """

    __slots__ = ("oz", "dz", "from_node", "to_node", "categories",
                 "shares", "eligible", "groups", "tasks", "fallback",
                 "fallback_reason", "endpoint_fallback", "n_paths",
                 "zero_reason")

    def __init__(self, oz, dz, from_node, to_node):
        self.oz = oz
        self.dz = dz
        self.from_node = from_node
        self.to_node = to_node
        self.categories = set()
        self.shares = {}
        self.eligible = False   # internal/warmup/ei_ie distribution
        self.groups = {}
        self.tasks = []
        self.fallback = False
        self.fallback_reason = ""
        self.endpoint_fallback = False
        self.n_paths = 0
        self.zero_reason = ""

    def key(self):
        return (self.oz, self.dz, self.from_node, self.to_node)

    def refresh_paths(self):
        """Recompute contributed path count from associated tasks.
        Endpoint groups contribute their slots (duplicate fill makes
        a successful connector task contribute exactly its slots);
        other tasks contribute their distinct paths. Without groups
        the count is the best task's, as when one merged task served
        every category asking for this identity."""
        slot_paths = sum(t.slots for t in self.tasks
                         if t.kind == "endpoint" and t.n_paths > 0)
        other = [t.n_paths for t in self.tasks if t.kind != "endpoint"]
        if self.groups:
            self.n_paths = slot_paths + sum(other)
        else:
            self.n_paths = max(other) if other else 0
        return self.n_paths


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
    """Collects pair records, tasks, and the pairs that cannot even
    be attempted (missing centroid, diagonal without endpoints,
    unsnappable coordinates). Those are kept as zero-path records so
    the coverage report lists them instead of dropping them
    silently. Internal/warmup/EI-IE distribution pairs become pair
    records first; whether they get endpoint connector tasks or a
    centroid task is decided once endpoint_samples.csv (if any) has
    been read, in finish_endpoint_pairs()."""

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
        self.tasks = []          # every Task, in creation order
        self.pairs = {}          # identity key -> PairRecord
        self.zero = []           # dicts: category, oz, dz, nodes, reason
        self.notes = []
        # Sum of distribution shares per category (rows with a
        # positive share), the denominator for fallback demand share.
        self.category_share_total = defaultdict(float)
        self.endpoint_stats = {"present": False}

    def pair_record(self, oz, dz, from_node, to_node):
        key = (oz, dz, from_node, to_node)
        record = self.pairs.get(key)
        if record is None:
            record = PairRecord(oz, dz, from_node, to_node)
            self.pairs[key] = record
        return record

    def add_task(self, oz, dz, from_node, to_node, categories,
                 k_target=None, kind="centroid", slots=0,
                 group_category=None, record=None):
        if k_target is None:
            k_target = self.k
        task = Task(oz, dz, from_node, to_node, categories, k_target,
                    kind=kind, slots=slots,
                    group_category=group_category)
        self.tasks.append(task)
        if record is not None:
            record.tasks.append(task)
        return task

    def add(self, category, oz, dz, from_node, to_node, k_target=None,
            kind="centroid", record=None):
        return self.add_task(oz, dz, from_node, to_node, category,
                             k_target=k_target, kind=kind,
                             record=record)

    def repaired_identity(self, oz, dz, from_node, to_node):
        """Apply centroid connector repair to identity nodes exactly
        as add_distribution does, so endpoint samples written with
        the raw centroid node match the repaired distribution pair."""
        if from_node is not None and from_node == self.centroids.get(oz):
            from_node = self.origin_nodes.get(oz, from_node)
        if to_node is not None and to_node == self.centroids.get(dz):
            to_node = self.dest_nodes.get(dz, to_node)
        return from_node, to_node

    def add_zero(self, category, oz, dz, from_node, to_node, reason):
        self.zero.append({"category": category, "from_zone": oz,
                          "to_zone": dz, "from_node": from_node,
                          "to_node": to_node, "reason": reason})

    def add_distribution(self, path, category, nodes_required,
                         endpoint_eligible=False):
        """Read one OD distribution CSV into pair records. Returns
        row count. Endpoint-eligible pairs (internal/warmup/ei_ie)
        get no task yet: finish_endpoint_pairs() gives them endpoint
        connector tasks or a centroid fallback task once the endpoint
        samples are known. EE and generic pairs get their task here,
        as before."""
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
            if share is not None:
                self.category_share_total[category] += share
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
                fn, tn = self.repaired_identity(oz, dz, fn, tn)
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
                if not (endpoint_eligible and oz != dz):
                    self.add_zero(category, oz, dz, fn, tn,
                                  "origin and destination are the same node")
                    continue
                # A tier-1 representative node (or a gateway) can
                # coincide with the internal centroid when the
                # external end sits right beside that zone. The
                # identity nodes aren't the endpoints here, the
                # sampled coordinates are, so keep the record and
                # let the connector pairs decide. If no sample is
                # usable, the fallback task is same-node and the
                # pair reports zero with its reason, as it should.
            record = self.pair_record(oz, dz, fn, tn)
            record.categories.add(category)
            if share is not None:
                record.shares[category] = (
                    record.shares.get(category, 0.0) + share)
            if endpoint_eligible:
                record.eligible = True
            elif category == "ee":
                self.add(category, oz, dz, fn, tn, kind="ee",
                         record=record)
            else:
                self.add(category, oz, dz, fn, tn, kind="extra",
                         record=record)
            kept += 1
        self.notes.append("%s: %d rows, %d pairs from %s"
                          % (category, len(rows), kept,
                             os.path.basename(path)))
        return len(rows)

    def finish_endpoint_pairs(self, attempted_identities=(),
                              endpoint_present=False):
        """Give every eligible pair record its tasks: endpoint
        connector tasks were already created from its groups by
        add_endpoint_samples(); a record with no usable group gets
        the centroid task (k paths, repair already in its identity
        nodes, retry later), exactly the pre-endpoint behaviour.
        Fallback counts/shares are recorded per category only when
        an endpoint file was present; without one every pair is a
        centroid pair by design, not a fallback."""
        stats = self.endpoint_stats
        fallback_counts = Counter()
        fallback_shares = defaultdict(float)
        shared_counts = Counter()
        for record in self.pairs.values():
            if not record.eligible:
                continue
            cats = [c for c in record.categories
                    if c in ENDPOINT_CATEGORIES]
            if record.groups:
                for cat in cats:
                    if not (CATEGORY_SAMPLES[cat] & set(record.groups)):
                        # Served only by another period's samples
                        # sharing this identity/key (internal samples
                        # covering a warmup pair, say).
                        shared_counts[cat] += 1
                continue
            record.fallback = endpoint_present
            if record.key() in attempted_identities:
                record.fallback_reason = (
                    "endpoint samples present but none usable "
                    "(snap failure or invalid rows)")
            else:
                record.fallback_reason = "no endpoint samples"
            if endpoint_present:
                for cat in cats:
                    fallback_counts[cat] += 1
                    fallback_shares[cat] += record.shares.get(cat, 0.0)
            self.add_task(record.oz, record.dz, record.from_node,
                          record.to_node, cats, kind="centroid",
                          record=record)
        stats["fallback_counts"] = dict(fallback_counts)
        stats["fallback_shares"] = dict(fallback_shares)
        stats["shared_sample_counts"] = dict(shared_counts)


# snap_nodes grid cache: (id(adj), id(coords), need_outgoing, cell)
# -> (adj, coords, grid). Holding adj/coords references prevents id
# reuse after garbage collection from aliasing a different network.
# Callers must not mutate adj/coords between calls (none do: the
# network is loaded once and only read). Grid construction iterates
# coords.items() in the original order, so bucket contents and the
# exact-distance tie behaviour (d <= best_d, last wins) are
# identical to rebuilding the grid on every call.
_SNAP_GRID_CACHE = {}


def _snap_grid(coords, adj, need_outgoing, cell):
    key = (id(adj), id(coords), need_outgoing, cell)
    cached = _SNAP_GRID_CACHE.get(key)
    if cached is not None:
        return cached[2]
    if need_outgoing:
        usable = set(adj)
    else:
        usable = set()
        for nbrs in adj.values():
            for (v, _c, _l) in nbrs:
                usable.add(v)
    grid = defaultdict(list)
    for nid, (lon, lat) in coords.items():
        if nid in usable:
            grid[(int(math.floor(lon / cell)),
                  int(math.floor(lat / cell)))].append(nid)
    _SNAP_GRID_CACHE[key] = (adj, coords, grid)
    return grid


def snap_nodes(coords, adj, points, need_outgoing, max_mi,
               cell=0.02):
    """Snap (lon, lat) points to the nearest usable network node.

    Usable means the node can start a path (has outgoing links) when
    need_outgoing, else end one (has incoming links). Grid buckets
    keep this fast on the full network. Returns a list of node ids
    or None per point (nothing usable within max_mi).
    """
    # cell is in degrees (~1.4 mi of latitude at the default 0.02).
    # Endpoint snapping passes a finer cell: the nearest usable node
    # is usually a few hundred feet away, so scanning a whole
    # 1.4-mile cell per trip end would dominate the build. Only
    # exact-distance ties can resolve differently.
    grid = _snap_grid(coords, adj, need_outgoing, cell)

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
        # Keep scanning past unusable pairs until endpoint_pairs
        # usable tasks are collected: taking the top endpoint_pairs
        # first and then discarding snap failures / same-node pairs
        # left heavy diagonal zones (266, 267, 223, ...) with zero
        # intrazonal paths, dropping ~4.4% of peak demand.
        kept_zone = 0
        for fn, tn, _w in resolved:
            if kept_zone >= endpoint_pairs:
                break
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
                record = collector.pair_record(zid, zid, fn, tn)
                record.categories.add("intrazonal")
                collector.add("intrazonal", zid, zid, fn, tn,
                              k_target=paths_per_pair,
                              kind="intrazonal", record=record)
                n_kept += 1
                kept_zone += 1
        if kept_zone == 0:
            # Diagonal rescue: a zone whose sampled pairs all failed
            # to snap (or snapped to one node) would otherwise lose
            # its entire intrazonal demand to renormalization.
            # Re-snap its coordinates with a wider radius and keep
            # the first usable distinct pairs, audited in notes.
            rescue_from = snap_nodes(
                coords, adj,
                [p if (p is not None and p[0] is not None
                       and p[1] is not None) else None
                 for p in need_from], True, snap_max_mi * 5.0)
            rescue_to = snap_nodes(
                coords, adj,
                [p if (p is not None and p[0] is not None
                       and p[1] is not None) else None
                 for p in need_to], False, snap_max_mi * 5.0)
            order = sorted(range(len(entries)),
                           key=lambda i: -entries[i][3])
            for idx in order:
                if kept_zone >= endpoint_pairs:
                    break
                fn = entries[idx][1]
                tn = entries[idx][2]
                if fn is None:
                    fn = rescue_from[idx]
                if tn is None:
                    tn = rescue_to[idx]
                if fn is None or tn is None or fn == tn:
                    continue
                record = collector.pair_record(zid, zid, fn, tn)
                record.categories.add("intrazonal")
                collector.add("intrazonal", zid, zid, fn, tn,
                              k_target=paths_per_pair,
                              kind="intrazonal", record=record)
                n_kept += 1
                kept_zone += 1
            collector.notes.append(
                "intrazonal zone %d: diagonal rescue at %.1f mi "
                "snap kept %d endpoint pair(s)"
                % (zid, snap_max_mi * 5.0, kept_zone))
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


def _largest_remainder(weights, total, minimum=0):
    """Split total across weights proportionally (largest remainder).
    minimum=1 gives every positive-weight entry at least one when
    feasible (len <= total); otherwise plain proportional, entries
    may get zero. Returns a parallel list summing to total."""
    n = len(weights)
    if n == 0 or total <= 0:
        return [0] * n
    wsum = float(sum(weights))
    if wsum <= 0:
        weights = [1.0] * n
        wsum = float(n)
    quotas = [total * w / wsum for w in weights]
    alloc = [int(math.floor(q)) for q in quotas]
    remainder = total - sum(alloc)
    order = sorted(range(n), key=lambda i: (-(quotas[i] - alloc[i]),
                                            -weights[i], i))
    for i in order[:remainder]:
        alloc[i] += 1
    if minimum and n <= total:
        for i in range(n):
            if alloc[i] < minimum and weights[i] > 0:
                donor = max(range(n), key=lambda j: (alloc[j],
                                                     weights[j]))
                if alloc[donor] > minimum:
                    alloc[donor] -= 1
                    alloc[i] = minimum
    return alloc


def _allocate_slots(pair_weights, slots):
    """Split slots across connector pairs in proportion to weight
    (largest remainder), at least one slot per pair. pair_weights is
    [(from_node, to_node, weight), ...] already ranked; returns a
    parallel list of slot counts summing to slots. Caller keeps
    len(pair_weights) <= slots so the minimum is feasible."""
    total = sum(w for (_fn, _tn, w) in pair_weights)
    quotas = [slots * w / total for (_fn, _tn, w) in pair_weights]
    alloc = [int(math.floor(q)) for q in quotas]
    remainder = slots - sum(alloc)
    order = sorted(range(len(pair_weights)),
                   key=lambda i: (-(quotas[i] - alloc[i]),
                                  -pair_weights[i][2],
                                  pair_weights[i][0],
                                  pair_weights[i][1]))
    for i in order[:remainder]:
        alloc[i] += 1
    for i in range(len(alloc)):
        if alloc[i] == 0:
            donor = max(range(len(alloc)),
                        key=lambda j: (alloc[j], pair_weights[j][2]))
            alloc[donor] -= 1
            alloc[i] = 1
    return alloc


def _select_connectors(aggregated, per_zone):
    """Top per_zone snapped nodes by weight per (zone, direction);
    ties by node id. aggregated maps (zone, direction) to a Counter
    of node -> weight. Returns {(zone, direction): [nodes]}."""
    selected = {}
    for key, counter in aggregated.items():
        ranked = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
        selected[key] = [node for (node, _w) in ranked[:per_zone]]
    return selected


def add_endpoint_samples(collector, path, coords, adj, snap_max_mi,
                         connectors_per_zone=CONNECTORS_PER_ZONE,
                         endpoint_slots=ENDPOINT_SLOTS,
                         endpoint_connector_pairs=ENDPOINT_CONNECTOR_PAIRS,
                         endpoint_max_distinct=0):
    """Read endpoint_samples.csv, snap and aggregate it, and create
    endpoint connector tasks on the matching pair records.

    Matching is by (oz, dz, from_node, to_node) identity after
    centroid repair, across categories (folded EI/IE distribution
    rows carry the internal/warmup category, their samples ei_ie).
    Groups matching no eligible distribution pair are counted as
    orphans and dropped, never turned into new pairs. Returns the
    set of identities samples attempted (usable or not), so fallback
    reporting can tell "no samples" from "samples all unusable".
    Statistics land in collector.endpoint_stats.
    """
    stats = {"present": True, "path": path, "rows": 0,
             "rows_by_category": Counter(),
             "weight_by_category": defaultdict(float),
             "snap_fail_rows": Counter(),
             "snap_fail_weight": defaultdict(float),
             "invalid_rows": 0, "invalid_weight": 0.0,
             "orphan_groups": 0, "orphan_weight": 0.0,
             "groups": 0, "connector_pairs_selected": 0,
             "slots_allocated": 0, "group_weight": 0.0,
             "selected_pair_weight": 0.0, "remapped_weight": 0.0,
             "remap_dist_weighted_mi": 0.0, "remap_max_mi": 0.0,
             "remap_beyond_cap_rows": 0,
             "remap_beyond_cap_weight": 0.0,
             "remap_cap_mi": snap_max_mi,
             "same_node_dropped_weight": 0.0,
             "ei_ie_both_ends_rows": 0,
             "ei_ie_both_ends_weight": 0.0,
             "ei_ie_gateway_rows": 0}
    collector.endpoint_stats = stats
    # Samples as tuples (category, oz, dz, identity, weight,
    # from_pt, to_pt, fixed_from, fixed_to); the file can carry a
    # row per distinct trip end, so it is streamed, not loaded.
    samples = []
    attempted = set()
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        rows = csv.reader(fh)
        index = _header_index(next(rows, None))
        i_category = index.get("category")
        i_weight = index.get("weight")
        # _zone_pair / _node_pair column alternatives, resolved once.
        i_oz = tuple(index.get(n) for n in
                     ("from_zone_id", "from_zone", "origin_zone_id"))
        i_dz = tuple(index.get(n) for n in
                     ("to_zone_id", "to_zone", "dest_zone_id"))
        i_fn = tuple(index.get(n) for n in
                     ("from_node_id", "from_node", "origin_node_id"))
        i_tn = tuple(index.get(n) for n in
                     ("to_node_id", "to_node", "dest_node_id"))
        i_from_lon = tuple(index.get(n) for n in
                           ("from_lon", "origin_lon"))
        i_from_lat = tuple(index.get(n) for n in
                           ("from_lat", "origin_lat"))
        i_to_lon = tuple(index.get(n) for n in ("to_lon", "dest_lon"))
        i_to_lat = tuple(index.get(n) for n in ("to_lat", "dest_lat"))
        for row in rows:
            if not row:
                continue    # DictReader skips blank rows
            stats["rows"] += 1
            category = str(_cell(row, i_category) or "").strip()
            oz = _i(_col_idx(row, i_oz))
            dz = _i(_col_idx(row, i_dz))
            weight = _f(_cell(row, i_weight))
            if (category not in SAMPLE_TO_CATEGORY or oz is None
                    or dz is None or weight is None or weight <= 0):
                stats["invalid_rows"] += 1
                if weight and weight > 0:
                    stats["invalid_weight"] += weight
                continue
            from_pt = (_f(_col_idx(row, i_from_lon)),
                       _f(_col_idx(row, i_from_lat)))
            to_pt = (_f(_col_idx(row, i_to_lon)),
                     _f(_col_idx(row, i_to_lat)))
            from_pt = from_pt if None not in from_pt else None
            to_pt = to_pt if None not in to_pt else None
            fn_id = _i(_col_idx(row, i_fn))
            tn_id = _i(_col_idx(row, i_tn))
            if category in ("internal", "warmup"):
                if oz == dz or from_pt is None or to_pt is None:
                    stats["invalid_rows"] += 1
                    stats["invalid_weight"] += weight
                    continue
                if (collector.centroids.get(oz) is None
                        or collector.centroids.get(dz) is None):
                    stats["invalid_rows"] += 1
                    stats["invalid_weight"] += weight
                    continue
                identity = collector.repaired_identity(
                    oz, dz, collector.centroids[oz],
                    collector.centroids[dz])
                fixed_from = fixed_to = None
            else:
                if fn_id is None or tn_id is None or (
                        from_pt is None and to_pt is None):
                    # Identity nodes missing, or no coordinates at
                    # all. One end's coordinates means a gateway row
                    # (the fixed node is the external end); both ends
                    # means tier 1, where the external end is a real
                    # street location and gets distributed endpoints.
                    if fn_id is not None and tn_id is not None:
                        attempted.add((oz, dz) + collector.repaired_identity(
                            oz, dz, fn_id, tn_id))
                    if from_pt is None and to_pt is None:
                        stats["snap_fail_rows"][category] += 1
                        stats["snap_fail_weight"][category] += weight
                    else:
                        stats["invalid_rows"] += 1
                        stats["invalid_weight"] += weight
                    continue
                if from_pt is not None and to_pt is not None:
                    stats["ei_ie_both_ends_rows"] += 1
                    stats["ei_ie_both_ends_weight"] += weight
                else:
                    stats["ei_ie_gateway_rows"] += 1
                identity = collector.repaired_identity(oz, dz, fn_id, tn_id)
                fixed_from = fn_id if from_pt is None else None
                fixed_to = tn_id if to_pt is None else None
                # A fixed end keeps its distribution node exactly
                # (the gateway node; centroid repair never
                # substitutes it, because a pseudo zone has no
                # centroid, and identity already carries any repair
                # of the internal end for matching). Tier-1 rows
                # have no fixed end at all.
                if fixed_from is not None:
                    fixed_from = identity[0]
                if fixed_to is not None:
                    fixed_to = identity[1]
            attempted.add((oz, dz) + identity)
            stats["rows_by_category"][category] += 1
            stats["weight_by_category"][category] += weight
            samples.append((category, oz, dz, identity, weight,
                            from_pt, to_pt, fixed_from, fixed_to))

    # Snap each distinct coordinate once per direction; trip ends
    # repeat (home/work locations), so this is the cheap path on a
    # large sample file. Direction-aware: origins need outgoing
    # links, destinations incoming (snap_nodes).
    snapped = {}
    for direction, idx, need_outgoing in (
            ("origin", 5, True), ("destination", 6, False)):
        points = {}
        for sample in samples:
            if sample[idx] is not None:
                points.setdefault(sample[idx], None)
        nodes = snap_nodes(coords, adj, list(points), need_outgoing,
                           snap_max_mi, cell=0.005)
        snapped[direction] = dict(zip(points, nodes))

    # usable tuples: (category, oz, dz, identity, weight,
    # from_node, to_node, from_distributed, to_distributed)
    usable = []
    aggregated = defaultdict(Counter)   # (zone, direction) -> node wt
    for (category, oz, dz, identity, weight, from_pt, to_pt,
         fixed_from, fixed_to) in samples:
        from_node = (snapped["origin"][from_pt] if from_pt is not None
                     else fixed_from)
        to_node = (snapped["destination"][to_pt] if to_pt is not None
                   else fixed_to)
        if from_node is None or to_node is None:
            stats["snap_fail_rows"][category] += 1
            stats["snap_fail_weight"][category] += weight
            continue
        usable.append((category, oz, dz, identity, weight,
                       from_node, to_node, from_pt is not None,
                       to_pt is not None))
        if from_pt is not None:
            aggregated[(oz, "origin")][from_node] += weight
        if to_pt is not None:
            aggregated[(dz, "destination")][to_node] += weight
    del samples

    connectors = _select_connectors(aggregated, connectors_per_zone)
    stats["origin_connectors_per_zone"] = [
        len(v) for (zone, direction), v in connectors.items()
        if direction == "origin"]
    stats["dest_connectors_per_zone"] = [
        len(v) for (zone, direction), v in connectors.items()
        if direction == "destination"]
    stats["distinct_origin_connectors"] = len({
        node for (zone, direction), v in connectors.items()
        if direction == "origin" for node in v})
    stats["distinct_dest_connectors"] = len({
        node for (zone, direction), v in connectors.items()
        if direction == "destination" for node in v})

    map_cache = {}

    def map_connector(zone, direction, node, exclude=None):
        """Nearest selected connector for a snapped node (itself when
        selected), capped at snap_max_mi (1 mi, matching the snap):
        beyond the cap the original snapped node is kept rather than
        moving the endpoint miles to a connector. exclude skips one
        node (same-node pair repair); an excluded node whose only
        alternatives are beyond the cap yields None. Returns
        (node_or_None, remap_distance_mi, beyond_cap)."""
        key = (zone, direction, node, exclude)
        if key not in map_cache:
            cands = [c for c in connectors.get((zone, direction), [])
                     if c != exclude]
            if not cands:
                map_cache[key] = (None, 0.0, False)
            else:
                best = min(cands,
                           key=lambda c: (_dist_mi(coords[node],
                                                   coords[c]), c))
                dist = _dist_mi(coords[node], coords[best])
                if dist <= snap_max_mi:
                    map_cache[key] = (best, dist, False)
                elif exclude == node:
                    map_cache[key] = (None, dist, True)
                else:
                    map_cache[key] = (node, dist, True)
        return map_cache[key]

    groups = {}   # (category, oz, dz, id_fn, id_tn) -> [Counter, wt]
    for (category, oz, dz, identity, weight, from_node, to_node,
         from_distributed, to_distributed) in usable:
        co, cd = from_node, to_node
        remapped = False
        beyond_cap = False
        if from_distributed:
            co, dist, beyond = map_connector(oz, "origin", co)
            beyond_cap = beyond_cap or beyond
            if co != from_node:
                remapped = True
                stats["remap_dist_weighted_mi"] += weight * dist
                stats["remap_max_mi"] = max(stats["remap_max_mi"],
                                            dist)
        if to_distributed:
            cd, dist, beyond = map_connector(dz, "destination", cd)
            beyond_cap = beyond_cap or beyond
            if cd != to_node:
                remapped = True
                stats["remap_dist_weighted_mi"] += weight * dist
                stats["remap_max_mi"] = max(stats["remap_max_mi"],
                                            dist)
        if beyond_cap:
            stats["remap_beyond_cap_rows"] += 1
            stats["remap_beyond_cap_weight"] += weight
        if remapped:
            stats["remapped_weight"] += weight
        if co == cd:
            # A path needs two distinct endpoints. Shift a
            # distributed end to its next-nearest selected connector
            # rather than dropping the weight; drop only when no
            # alternative connector exists.
            if to_distributed:
                alt, _d, _b = map_connector(dz, "destination",
                                            to_node, exclude=co)
                if alt is not None:
                    cd = alt
            if co == cd and from_distributed:
                alt, _d, _b = map_connector(oz, "origin", from_node,
                                            exclude=cd)
                if alt is not None:
                    co = alt
            if co == cd:
                stats["same_node_dropped_weight"] += weight
                continue
        gkey = (category, oz, dz, identity[0], identity[1])
        entry = groups.setdefault(gkey, [Counter(), 0.0])
        entry[0][(co, cd)] += weight
        entry[1] += weight
    n_usable = len(usable)
    del usable

    top_n = min(endpoint_connector_pairs, endpoint_slots)
    # Category slot weighting: groups sharing one (oz, dz) key (peak
    # + warmup, EI/IE folded in) split ONE endpoint_slots budget in
    # proportion to their leg counts (group weights), instead of
    # each category contributing a full 20 slots (the old 20+20 made
    # the shared list 50/50 regardless of demand). A group whose
    # budget rounds to zero creates no tasks; the key is still
    # served by the other groups sharing it.
    eligible = []
    for gkey in sorted(groups):
        category, oz, dz, id_fn, id_tn = gkey
        counter, group_weight = groups[gkey]
        record = collector.pairs.get((oz, dz, id_fn, id_tn))
        if record is None or not record.eligible:
            stats["orphan_groups"] += 1
            stats["orphan_weight"] += group_weight
            continue
        eligible.append((gkey, counter, group_weight, record))
    by_key = defaultdict(list)
    for idx, (gkey, _c, _w, _r) in enumerate(eligible):
        by_key[(gkey[1], gkey[2])].append(idx)
    budgets = [0] * len(eligible)
    for _key, idxs in by_key.items():
        alloc_b = _largest_remainder(
            [eligible[i][2] for i in idxs], endpoint_slots, minimum=1)
        for i, b in zip(idxs, alloc_b):
            budgets[i] = b
    stats["groups_zero_budget"] = sum(1 for b in budgets if b == 0)
    for (gkey, counter, group_weight, record), budget in zip(
            eligible, budgets):
        category, oz, dz, id_fn, id_tn = gkey
        if budget <= 0:
            continue
        ranked = sorted(counter.items(),
                        key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
        top = [(fn, tn, w)
               for ((fn, tn), w) in ranked[:min(top_n, budget)]]
        alloc = _allocate_slots(top, budget)
        record.groups[category] = [
            (fn, tn, slots, w)
            for (fn, tn, w), slots in zip(top, alloc)]
        stats["groups"] += 1
        stats["connector_pairs_selected"] += len(top)
        stats["slots_allocated"] += sum(alloc)
        stats["group_weight"] += group_weight
        stats["selected_pair_weight"] += sum(w for (_f, _t, w) in top)
        for (fn, tn, _w), slots in zip(top, alloc):
            k_target = (slots if endpoint_max_distinct <= 0
                        else min(slots, endpoint_max_distinct))
            collector.add_task(
                oz, dz, fn, tn, SAMPLE_TO_CATEGORY[category],
                k_target=k_target, kind="endpoint", slots=slots,
                group_category=category, record=record)
    collector.notes.append(
        "endpoint samples: %d rows from %s, %d usable, %d groups "
        "attached to distribution pairs, %d orphan groups"
        % (stats["rows"], os.path.basename(path), n_usable,
           stats["groups"], stats["orphan_groups"]))
    return attempted


def collect_tasks(demand_dir, audit_dir, centroids, coords, adj, k,
                  intrazonal_endpoint_pairs=5,
                  intrazonal_paths_per_pair=1, snap_max_mi=1.0,
                  ee_pairs_path=None, extra_pairs=(),
                  origin_nodes=None, dest_nodes=None,
                  endpoint_samples_path=None,
                  connectors_per_zone=CONNECTORS_PER_ZONE,
                  endpoint_slots=ENDPOINT_SLOTS,
                  endpoint_connector_pairs=ENDPOINT_CONNECTOR_PAIRS,
                  endpoint_max_distinct=0,
                  require_endpoint_samples=False):
    """Find and read every demand file that exists. Returns the
    TaskCollector. extra_pairs is a list of (category, path) generic
    pair CSVs (from_zone_id, to_zone_id, from_node_id, to_node_id).
    origin_nodes/dest_nodes are centroid connector repair
    substitutes from repair_centroids(). endpoint_samples_path
    overrides the default demand/endpoint_samples.csv; when neither
    exists, eligible pairs load at their centroids exactly as
    before distributed endpoints."""
    collector = TaskCollector(centroids, k, origin_nodes, dest_nodes)

    def maybe(name):
        path = os.path.join(demand_dir, name)
        return path if os.path.isfile(path) else None

    internal = maybe("internal_od_distribution.csv")
    if internal:
        collector.add_distribution(internal, "internal",
                                   nodes_required=False,
                                   endpoint_eligible=True)
    warmup = maybe("warmup_od_distribution.csv")
    if warmup:
        collector.add_distribution(warmup, "warmup",
                                   nodes_required=False,
                                   endpoint_eligible=True)
    for name in ("ei_ie_od_distribution.csv", "ei_od_distribution.csv",
                 "ie_od_distribution.csv"):
        path = maybe(name)
        if path:
            collector.add_distribution(path, "ei_ie",
                                       nodes_required=True,
                                       endpoint_eligible=True)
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
    endpoint_path = endpoint_samples_path or maybe(
        "endpoint_samples.csv")
    if endpoint_path:
        if not os.path.isfile(endpoint_path):
            raise ValueError("endpoint samples file not found: %s"
                             % endpoint_path)
        attempted = add_endpoint_samples(
            collector, endpoint_path, coords, adj, snap_max_mi,
            connectors_per_zone=connectors_per_zone,
            endpoint_slots=endpoint_slots,
            endpoint_connector_pairs=endpoint_connector_pairs,
            endpoint_max_distinct=endpoint_max_distinct)
        collector.finish_endpoint_pairs(attempted,
                                        endpoint_present=True)
    elif require_endpoint_samples:
        raise ValueError(
            "endpoint_samples.csv not found in %s and endpoint mode "
            "is required (--require-endpoint-samples): refusing to "
            "silently fall back to centroid loading" % demand_dir)
    else:
        collector.notes.append(
            "endpoint_samples.csv not found in demand folder; "
            "centroid loading as before distributed endpoints")
        collector.finish_endpoint_pairs(endpoint_present=False)
    return collector


# ----------------------------------------------------------------------
# Building and merging
# ----------------------------------------------------------------------

def _union_state():
    """Dedupe/coverage state for one merged dict: (seen, link_sets,
    covered_links, covered_ids). seen/link_sets are per key and
    built lazily, only when a non-endpoint path must dedupe against
    that entry: slot-only entries (the bulk of a distributed build)
    never pay for link sets of their distinct paths. covered_ids
    keeps each distinct path object's links counted once however
    many entries or slot lists share it."""
    return ({}, {}, set(), set())


def _count_covered(state, nodes):
    if id(nodes) not in state[3]:
        state[3].add(id(nodes))
        state[2].update(zip(nodes, nodes[1:]))


def _ensure_dedupe_state(choice, state, key):
    """Build seen/link_sets for a key from its current entry
    (distinct paths only; slot duplicates register once)."""
    seen, link_sets = state[0], state[1]
    if key in seen:
        return seen[key], link_sets[key]
    key_seen = set()
    key_links = []
    for nodes in choice.get(key, []):
        tup = tuple(nodes)
        if tup not in key_seen:
            key_seen.add(tup)
            key_links.append({(a, b) for a, b in zip(nodes, nodes[1:])})
            _count_covered(state, nodes)
    seen[key] = key_seen
    link_sets[key] = key_links
    return key_seen, key_links


def _union_paths(choice, state, key, paths, max_per_key):
    """Append paths to a zone-pair entry with the EE union rules:
    skip exact duplicates and paths sharing over 85% of the shorter
    path's links with a distinct path already in the entry. Returns
    how many were appended. Paths are appended as the same list
    objects (never mutated afterwards), so a path shared by several
    entries or slot lists is stored once in the pickle."""
    entry = choice.setdefault(key, [])
    key_seen, key_links = _ensure_dedupe_state(choice, state, key)
    added = 0
    for nodes in paths:
        if max_per_key and len(entry) >= max_per_key:
            break
        if tuple(nodes) in key_seen:
            continue
        cand = {(a, b) for a, b in zip(nodes, nodes[1:])}
        dup = False
        for old in key_links:
            denom = min(len(cand), len(old))
            if denom and len(cand & old) / float(denom) > MAX_OVERLAP:
                dup = True
                break
        if dup:
            continue
        entry.append(nodes)
        key_seen.add(tuple(nodes))
        key_links.append(cand)
        _count_covered(state, nodes)
        added += 1
    return added


def _append_slot_paths(choice, state, key, task, slots=None):
    """Append an endpoint task's slot list verbatim: its distinct
    paths, then duplicate fill spread proportionally (largest
    remainder, equal shares) across ALL distinct paths, not piled
    on the shortest. Multiplicity IS the endpoint frequency the
    runner's uniform choice reads, so this bypasses the union
    dedupe and the max-paths-per-key cap entirely. slots overrides
    task.slots (partial-failure rescaling). Returns
    (slots_contributed, duplicate_fill)."""
    if not task.paths:
        return 0, 0
    if slots is None:
        slots = task.slots
    entry = choice.setdefault(key, [])
    distinct = task.paths[:slots]
    fill = slots - len(distinct)
    entry.extend(distinct)
    if fill > 0:
        for nodes, extra in zip(
                distinct,
                _largest_remainder([1.0] * len(distinct), fill)):
            entry.extend([nodes] * extra)
    for nodes in distinct:
        _count_covered(state, nodes)
    return slots, fill


def _task_order(task):
    if task.kind == "endpoint":
        order = SAMPLE_CATEGORY_ORDER.get(task.group_category, 9)
    else:
        order = min(CATEGORY_ORDER.get(c, 9) for c in task.categories)
    return (order, task.oz, task.dz, task.from_node, task.to_node,
            task.kind, task.group_category or "")


def build_choice_sets(adj, link_cost, tasks, k=DEFAULT_K, max_rounds=0,
                      workers=1, max_paths_per_key=0, progress=True,
                      stagnation_limit=None, cap_task_paths=False,
                      choice=None, ee_choice=None, union_state=None,
                      ee_union_state=None):
    """Compute paths for every task and union them by zone pair.

    tasks: list of Task. Returns (choice, ee_choice, stats) where
    choice is the merged {(oz, dz): [[nodes], ...]}, ee_choice holds
    only the paths generated for EE tasks, and stats carries the
    Dijkstra run count, origin count, covered links, collisions,
    and slot accounting. Each task's n_paths/paths are filled in
    (distinct paths generated for its node pair, before union
    dedupe; endpoint tasks contribute their slots on top of that).

    cap_task_paths (endpoint mode) truncates each task's credited
    paths to its own k_target: destinations are grouped by origin
    node, so a connector pair asking for 12 distinct paths would
    otherwise hand 12 paths to a centroid task sharing its nodes.
    Without endpoint samples it stays off and behaviour is exactly
    the centroid build's. Passing choice/union_state continues
    merging into an existing build (fallback and retry phases).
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
        # Heaviest origins first (most destinations) so they do not
        # cluster at the tail; stable sort keeps origin order within
        # equal destination counts. Results are keyed by origin and
        # credited/unioned in task order below, so dispatch order
        # cannot change any output -- only progress log order.
        jobs.sort(key=lambda job: -len(job[1]))
        chunksize = max(1, len(jobs) // (workers * 8))
        with multiprocessing.Pool(
                processes=workers, initializer=_worker_init,
                initargs=(adj, link_cost, max_rounds,
                          stagnation_limit)) as pool:
            for done, (origin, chosen, runs) in enumerate(
                    pool.imap(_worker_run, jobs, chunksize), 1):
                results[origin] = chosen
                total_runs += runs
                if progress and (done % 50 == 0 or done == len(jobs)):
                    log("origins %d/%d (%.0f s elapsed)"
                        % (done, len(jobs), time.time() - started))
    else:
        for done, (origin, dest_targets) in enumerate(jobs, 1):
            chosen, runs = paths_from_origin(
                adj, link_cost, origin, dest_targets, max_rounds,
                stagnation_limit)
            results[origin] = chosen
            total_runs += runs
            if progress and (done % 50 == 0 or done == len(jobs)):
                log("origins %d/%d (%.0f s elapsed)"
                    % (done, len(jobs), time.time() - started))

    # Credit each task with the paths found for its node pair.
    for task in tasks:
        paths = results.get(task.from_node, {}).get(task.to_node, [])
        if cap_task_paths:
            paths = paths[:task.k_target]
        task.paths = paths
        task.n_paths = len(paths)
        if not paths:
            if task.from_node not in adj:
                task.zero_reason = ("origin node has no outgoing links "
                                    "(wrong carriageway endpoint?)")
            else:
                task.zero_reason = "no path in the network"
        else:
            task.zero_reason = ""
    n_origins = len(jobs)
    del results, by_origin, jobs

    # Union into zone-pair entries, guided categories before EE,
    # slot lists concatenated in category order.
    if choice is None:
        choice = {}
    if ee_choice is None:
        ee_choice = {}
    if union_state is None:
        union_state = _union_state()
    if ee_union_state is None:
        ee_union_state = _union_state()
    key_categories = defaultdict(set)
    slots_contributed = 0
    duplicate_fill = 0
    # Partial connector failure: endpoint tasks of one key whose
    # connector pair found no path lose their slots; rescale the
    # surviving tasks' slots (largest remainder, proportional to
    # their allocated slots) back to the key's full allocated total
    # so frequencies are not distorted by which pairs failed. Keys
    # where every endpoint task failed keep zero (centroid fallback
    # in build_all handles them).
    endpoint_by_key = defaultdict(list)
    for task in tasks:
        if task.kind == "endpoint":
            endpoint_by_key[(task.oz, task.dz)].append(task)
    slots_rescaled = 0
    for _key, key_tasks in endpoint_by_key.items():
        intended = sum(t.slots for t in key_tasks)
        surviving = [t for t in key_tasks if t.paths]
        survived = sum(t.slots for t in surviving)
        if surviving and 0 < survived < intended:
            alloc = _largest_remainder(
                [float(t.slots) for t in surviving], intended,
                minimum=1)
            for task, eff in zip(surviving, alloc):
                slots_rescaled += eff - task.slots
                task.slots = eff
    for task in sorted(tasks, key=_task_order):
        if not task.paths:
            continue
        key = (task.oz, task.dz)
        if task.kind == "ee":
            # EE stays out of the merged choice set entirely. Its
            # crossing zones are ordinary zone ids, so unioning its
            # paths in put highway-stub paths under internal zone
            # pairs, and guided agents drew them. No consumer needs
            # EE here: agent generation reads ee_choice_sets.pkl for
            # EE, and every downstream loader treats EE agents as
            # frozen background by id band, with a Dijkstra fallback
            # if an agent zone pair isn't in the guided dict.
            _union_paths(ee_choice, ee_union_state, key,
                         task.paths, max_paths_per_key)
            continue
        key_categories[key].update(task.categories)
        if task.kind == "endpoint":
            contributed, fill = _append_slot_paths(
                choice, union_state, key, task)
            slots_contributed += contributed
            duplicate_fill += fill
        else:
            _union_paths(choice, union_state, key, task.paths,
                         max_paths_per_key)
    # An entry can only be empty if every path was deduped against
    # itself, which cannot happen for the first path; guard anyway,
    # because an empty entry crashes the agent generator.
    for key in [key for key, paths in choice.items() if not paths]:
        del choice[key]
    for key in [key for key, paths in ee_choice.items() if not paths]:
        del ee_choice[key]

    covered = union_state[2]
    collisions = {key: sorted(cats) for key, cats in key_categories.items()
                  if len(cats) > 1}
    stats = {
        "origins": n_origins,
        "dijkstra_runs": total_runs,
        "max_rounds": max_rounds,
        "seconds": time.time() - started,
        "covered_links": covered,
        "collisions": collisions,
        "key_categories": {key: sorted(cats)
                           for key, cats in key_categories.items()},
        "slots_contributed": slots_contributed,
        "duplicate_fill": duplicate_fill,
        "slots_rescaled": slots_rescaled,
        "union_state": union_state,
        "ee_union_state": ee_union_state,
    }
    return choice, ee_choice, stats


# ----------------------------------------------------------------------
# Coverage report
# ----------------------------------------------------------------------

def coverage_rows(pairs, zero_records):
    """Per-category requested/covered counts over pair records. A
    pair is requested once per category that asked for it; covered
    means it ended with at least one path from any of its tasks
    (endpoint slots, centroid fallback, EE, intrazonal), zero only
    when it ended with none. The histogram counts paths contributed
    per pair, so distributed pairs show their slot totals (20, or
    40 when internal and warmup share a key)."""
    cats = {}
    for record in pairs:
        record.refresh_paths()
        for cat in record.categories:
            row = cats.setdefault(cat, {"category": cat, "requested": 0,
                                        "covered": 0, "zero": 0,
                                        "path_hist": Counter()})
            row["requested"] += 1
            row["path_hist"][record.n_paths] += 1
            if record.n_paths > 0:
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


def _min_median_max(values):
    if not values:
        return "none"
    ordered = sorted(values)
    mid = len(ordered) // 2
    median = (ordered[mid] if len(ordered) % 2
              else (ordered[mid - 1] + ordered[mid]) / 2.0)
    return "min %s, median %s, max %s over %d zones" % (
        ordered[0], median, ordered[-1], len(ordered))


def endpoint_report_lines(stats, share_totals, tasks, records):
    """Coverage-report lines for the distributed-endpoint build.
    stats is collector.endpoint_stats (sample-side accounting);
    task/record outcomes (slots contributed, duplicate fill, pairs
    whose connector tasks all failed) are read off the build."""
    if not stats.get("present"):
        return []
    lines = []
    by_cat = ", ".join(
        "%s %d rows / %.0f weight" % (
            cat, stats["rows_by_category"].get(cat, 0),
            stats["weight_by_category"].get(cat, 0.0))
        for cat in ("internal", "warmup", "ei_ie", "ei_ie_warmup")
        if stats["rows_by_category"].get(cat))
    lines.append("sample rows: %d (%s)" % (stats["rows"], by_cat))
    snap = ", ".join(
        "%s %d rows / %.0f weight lost" % (
            cat, stats["snap_fail_rows"].get(cat, 0),
            stats["snap_fail_weight"].get(cat, 0.0))
        for cat in ("internal", "warmup", "ei_ie", "ei_ie_warmup")
        if stats["snap_fail_rows"].get(cat))
    lines.append("snap failures: %s" % (snap or "none"))
    if stats.get("ei_ie_both_ends_rows") or stats.get("ei_ie_gateway_rows"):
        lines.append(
            "EI/IE sample rows: %d tier-1 with both ends distributed "
            "(%.0f weight), %d gateway rows with the gateway node "
            "fixed and the internal end distributed"
            % (stats["ei_ie_both_ends_rows"],
               stats["ei_ie_both_ends_weight"],
               stats["ei_ie_gateway_rows"]))
    if stats["invalid_rows"]:
        lines.append("invalid sample rows dropped: %d (%.0f weight)"
                     % (stats["invalid_rows"],
                        stats["invalid_weight"]))
    lines.append("origin connectors per zone: %s (%d distinct nodes)"
                 % (_min_median_max(
                     stats["origin_connectors_per_zone"]),
                    stats["distinct_origin_connectors"]))
    lines.append("destination connectors per zone: %s "
                 "(%d distinct nodes)"
                 % (_min_median_max(stats["dest_connectors_per_zone"]),
                    stats["distinct_dest_connectors"]))
    if stats["group_weight"]:
        lines.append(
            "groups attached: %d, connector pairs selected: %d, "
            "slots allocated: %d; top pairs hold %.1f%% of usable "
            "sample weight, %.1f%% of weight remapped to a selected "
            "connector"
            % (stats["groups"], stats["connector_pairs_selected"],
               stats["slots_allocated"],
               100.0 * stats["selected_pair_weight"]
               / stats["group_weight"],
               100.0 * stats["remapped_weight"]
               / stats["group_weight"]))
    if stats.get("remapped_weight"):
        lines.append(
            "connector remap distance: weight-mean %.3f mi, max "
            "%.3f mi (cap %.2f mi); beyond cap kept original node: "
            "%d rows / %.0f weight"
            % (stats["remap_dist_weighted_mi"]
               / stats["remapped_weight"],
               stats["remap_max_mi"], stats["remap_cap_mi"],
               stats["remap_beyond_cap_rows"],
               stats["remap_beyond_cap_weight"]))
    elif stats.get("remap_beyond_cap_rows"):
        lines.append(
            "connector remap beyond %.2f mi cap kept original "
            "node: %d rows / %.0f weight"
            % (stats["remap_cap_mi"],
               stats["remap_beyond_cap_rows"],
               stats["remap_beyond_cap_weight"]))
    if stats["orphan_groups"]:
        lines.append("orphan sample groups (no matching distribution "
                     "pair): %d, %.0f weight"
                     % (stats["orphan_groups"],
                        stats["orphan_weight"]))
    if stats["same_node_dropped_weight"]:
        lines.append("same-node connector weight dropped: %.0f"
                     % stats["same_node_dropped_weight"])
    endpoint_tasks = [t for t in tasks if t.kind == "endpoint"]
    contributed = sum(t.slots for t in endpoint_tasks if t.n_paths)
    # Failed tasks' slots were rescaled onto survivors of the same
    # key (build_choice_sets), so "lost" is only slots of keys where
    # every endpoint task failed.
    keys_with_paths = {(t.oz, t.dz) for t in endpoint_tasks
                       if t.n_paths}
    lost = sum(t.slots for t in endpoint_tasks
               if not t.n_paths
               and (t.oz, t.dz) not in keys_with_paths)
    fill = sum(t.slots - len(t.paths) for t in endpoint_tasks
               if t.n_paths)
    distinct = len({id(p) for t in endpoint_tasks for p in t.paths})
    lines.append(
        "slots contributed: %d (%d distinct endpoint paths, %d "
        "duplicate-fill); slots lost (all connector pairs of a "
        "key failed): %d "
        "over %d tasks"
        % (contributed, distinct, fill, lost,
           sum(1 for t in endpoint_tasks if not t.n_paths)))
    n_endpoint_fallback = sum(1 for r in records
                              if r.endpoint_fallback)
    if n_endpoint_fallback:
        lines.append("pairs whose connector pairs all failed and "
                     "fell back to the centroid task: %d"
                     % n_endpoint_fallback)
    for cat in ENDPOINT_CATEGORIES:
        count = stats.get("fallback_counts", {}).get(cat, 0)
        if count:
            share = stats.get("fallback_shares", {}).get(cat, 0.0)
            total = share_totals.get(cat, 0.0)
            lines.append(
                "centroid fallback pairs (%s): %d, demand share "
                "%.4f%s" % (cat, count, share,
                            " (%.2f%% of category share)"
                            % (100.0 * share / total) if total else ""))
    for cat in ENDPOINT_CATEGORIES:
        count = stats.get("shared_sample_counts", {}).get(cat, 0)
        if count:
            lines.append(
                "pairs served only by another category's samples "
                "(%s): %d (shared endpoint mix, not centroid "
                "fallback)" % (cat, count))
    return lines


def write_coverage(audit_dir, pairs, zero_records, choice, ee_choice,
                   stats, link_stats, notes, k, endpoint_lines=()):
    os.makedirs(audit_dir, exist_ok=True)
    rows = coverage_rows(pairs, zero_records)
    zero_all = list(zero_records)
    for record in pairs:
        if record.refresh_paths() == 0:
            # Node columns show the final attempted endpoints (the
            # centroid task's, after any repair retry substitutes),
            # as the pre-endpoint zero list did.
            attempted = next(
                (t for t in record.tasks
                 if t.kind in ("centroid", "extra")), None)
            if attempted is None and record.tasks:
                attempted = record.tasks[0]
            for cat in sorted(record.categories):
                zero_all.append({
                    "category": cat, "from_zone": record.oz,
                    "to_zone": record.dz,
                    "from_node": (attempted.from_node if attempted
                                  else record.from_node),
                    "to_node": (attempted.to_node if attempted
                                else record.to_node),
                    "reason": record.zero_reason or "no path"})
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
    if endpoint_lines:
        lines.append("")
        lines.append("Distributed endpoints (endpoint_samples.csv):")
        for line in endpoint_lines:
            lines.append("  " + line)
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
                              max_paths_per_key, max_mi, progress=True,
                              stagnation_limit=None,
                              cap_task_paths=False):
    """Retry pathless centroid tasks with substitute endpoints.
    Endpoint connector tasks are never retried here (their endpoints
    are real trip-end connectors, not centroids; a pair whose
    connector tasks all fail gets a centroid task instead, which
    this retry then covers). EE/intrazonal tasks are likewise
    untouched, as before.

    Covers centroids that have links in both directions yet are
    unreachable (destination zones 125/174 on the 2026-12-15 run)
    and origin centroids trapped in a directed component that
    reaches some destinations but not others (zone 139 on the same
    run: all 334 remaining internal zero pairs shared that origin,
    and destination-only retries never resolved them). The pre-pass
    repair cannot see either pattern; only the failed paths can.

    Round 1 advances the destination substitute (the 125/174
    pattern); after that origin and destination alternate, so a
    trapped origin advances even though destination candidates
    within max_mi never run out. Each direction is capped per task
    (RETRY_MAX_ORIGIN_CANDIDATES / RETRY_MAX_DEST_CANDIDATES).
    Within a round, every task sharing a zone endpoint gets the
    same substitute node, so one origin zone does not scatter its
    tasks over hundreds of candidate nodes. Mutates the tasks'
    endpoints and n_paths, unions any paths found into choice, and
    returns (substitutions, notes) for the audit trail. Tasks whose
    endpoints are not zone centroids (crossing entry/exit nodes)
    are never touched.
    """
    substitutions = []
    notes = []
    if not stats.get("union_state"):
        state = _union_state()
        for key, paths in choice.items():
            for nodes in paths:
                _count_covered(state, nodes)
        stats["union_state"] = state
    tried = {}   # (zone, direction) -> set of nodes already used
    advances = {}   # id(task) -> {"origin": n, "destination": n}
    caps = {"origin": RETRY_MAX_ORIGIN_CANDIDATES,
            "destination": RETRY_MAX_DEST_CANDIDATES}
    audited = set()   # (round, zone, direction, substitute) logged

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

    for round_no in range(1, RETRY_MAX_ROUNDS + 1):
        zero = [t for t in tasks if t.n_paths == 0
                and t.kind in ("centroid", "extra")]
        if not zero:
            break
        # Destination first (the unreachable-destination pattern),
        # then alternate so the origin substitute advances too.
        if round_no % 2 == 1:
            order = ("destination", "origin")
        else:
            order = ("origin", "destination")
        round_cache = {}   # (zone, direction) -> (sub, dist)
        retry = []
        for task in zero:
            counts = advances.setdefault(
                id(task), {"origin": 0, "destination": 0})
            moved = False
            for direction in order:
                if counts[direction] >= caps[direction]:
                    continue
                zone = endpoint_zone(task, direction)
                if zone is None:
                    continue
                key = (zone, direction)
                if key not in round_cache:
                    round_cache[key] = next_substitute(zone, direction)
                sub, dist = round_cache[key]
                if sub is None:
                    continue
                old = (task.to_node if direction == "destination"
                       else task.from_node)
                if sub == old:
                    continue
                tried.setdefault(key, set()).add(old)
                tried[key].add(sub)
                if direction == "destination":
                    task.to_node = sub
                else:
                    task.from_node = sub
                counts[direction] += 1
                audit_key = (round_no, zone, direction, sub)
                if audit_key not in audited:
                    audited.add(audit_key)
                    substitutions.append({
                        "zone": zone, "direction": direction,
                        "centroid_node": centroids.get(zone),
                        "substitute_node": sub,
                        "dist_mi": round(dist, 3),
                        "reason": "retry round %d after zero path "
                                  "(replaced node %d)"
                                  % (round_no, old)})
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
        _found, _ee, retry_stats = build_choice_sets(
            adj, link_cost, retry, k=k, max_rounds=max_rounds,
            workers=workers, max_paths_per_key=max_paths_per_key,
            progress=progress, stagnation_limit=stagnation_limit,
            cap_task_paths=cap_task_paths, choice=choice,
            union_state=stats.get("union_state"))
        stats["dijkstra_runs"] += retry_stats["dijkstra_runs"]
        stats["seconds"] += retry_stats["seconds"]
        stats["union_state"] = retry_stats["union_state"]
    stats["covered_links"] = stats["union_state"][2]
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
              centroid_repair_max_mi=CENTROID_REPAIR_MAX_MI,
              endpoint_samples_path=None,
              connectors_per_zone=CONNECTORS_PER_ZONE,
              endpoint_slots=ENDPOINT_SLOTS,
              endpoint_connector_pairs=ENDPOINT_CONNECTOR_PAIRS,
              endpoint_max_distinct=0,
              require_endpoint_samples=False):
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
        log("links: %d rows, %d usable, %d skipped (%d engine-skipped, "
            "%d duplicate directed); %d zone "
            "centroids, %d nodes with coordinates"
            % (link_stats["rows"], link_stats["usable_edges"],
               link_stats["skipped"], link_stats.get("engine_skipped", 0),
               link_stats.get("duplicates", 0), len(centroids),
               len(coords)))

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
        dest_nodes=dest_nodes,
        endpoint_samples_path=endpoint_samples_path,
        connectors_per_zone=connectors_per_zone,
        endpoint_slots=endpoint_slots,
        endpoint_connector_pairs=endpoint_connector_pairs,
        endpoint_max_distinct=endpoint_max_distinct,
        require_endpoint_samples=require_endpoint_samples)
    collector.notes = repair_notes + collector.notes
    tasks = collector.tasks
    records = list(collector.pairs.values())
    endpoint_present = bool(collector.endpoint_stats.get("present"))
    if endpoint_present and max_paths_per_key:
        collector.notes.append(
            "WARNING: --max-paths-per-key %d caps non-endpoint paths "
            "only; endpoint slot lists are exempt so endpoint "
            "frequency is not truncated" % max_paths_per_key)
    if not tasks and not collector.zero:
        raise ValueError(
            "no demand files found in %s (looked for internal/"
            "warmup/ei_ie/ee distributions, ee_od_pairs_directed.csv "
            "in %s, intrazonal_endpoint_samples.csv)"
            % (demand_dir, audit_dir))
    if progress:
        for note in collector.notes:
            log(note)
        log("tasks: %d node-pair tasks over %d pairs, %d pairs not "
            "attemptable" % (len(tasks), len(records),
                             len(collector.zero)))

    # Endpoint mode needs enough penalty rounds for a connector pair
    # to find up to its slot count of distinct paths, plus the
    # stagnation stop so origins do not run every round when the
    # overlap rule stops accepting alternates. Centroid-only builds
    # keep the original rounds exactly.
    effective_rounds = max_rounds
    stagnation_limit = None
    if endpoint_present:
        stagnation_limit = ENDPOINT_STAGNATION_ROUNDS
        if effective_rounds <= 0:
            effective_rounds = max(2 * k, 4, endpoint_slots)
    # EE tasks don't go in this call. Penalty rounds are shared by
    # every destination from one origin node, so an EE crossing
    # that also serves EI/IE gateways would get different alternate
    # paths depending on how much EI/IE demand happened to share
    # its origin. Eli wants EE completely separate, and the only
    # way to mean that is a separate build below, with EE's own
    # rounds and no endpoint-mode stagnation. Its crossings, pairs,
    # and frozen construction aren't touched either way; what
    # changes is that EI/IE can't reach into its paths any more,
    # which also means ee_choice_sets.pkl may differ from the
    # Dec 16 one, whose EE alternates were computed alongside the
    # old 15-crossing EI/IE tasks.
    ee_tasks = [t for t in tasks if t.kind == "ee"]
    guided_tasks = [t for t in tasks if t.kind != "ee"]
    choice, ee_choice, stats = build_choice_sets(
        adj, link_cost, guided_tasks, k=k, max_rounds=effective_rounds,
        workers=workers, max_paths_per_key=max_paths_per_key,
        progress=progress, stagnation_limit=stagnation_limit,
        cap_task_paths=endpoint_present)

    if endpoint_present:
        # A pair whose connector pairs all failed (and which has no
        # other paths) falls back to the centroid task, with the
        # repair/retry below. Pairs with some connector paths keep
        # them; their lost slots are reported, not replaced.
        fallback_tasks = []
        for record in records:
            if record.groups and record.refresh_paths() == 0:
                record.endpoint_fallback = True
                cats = [c for c in record.categories
                        if c in ENDPOINT_CATEGORIES]
                fallback_tasks.append(collector.add_task(
                    record.oz, record.dz, record.from_node,
                    record.to_node, cats, kind="centroid",
                    record=record))
        if fallback_tasks:
            if progress:
                log("endpoint fallback: %d pair(s) with no connector "
                    "paths get centroid tasks" % len(fallback_tasks))
            _c, _e, fb_stats = build_choice_sets(
                adj, link_cost, fallback_tasks, k=k,
                max_rounds=effective_rounds, workers=workers,
                max_paths_per_key=max_paths_per_key,
                progress=progress,
                stagnation_limit=stagnation_limit,
                cap_task_paths=True, choice=choice,
                ee_choice=ee_choice,
                union_state=stats["union_state"],
                ee_union_state=stats["ee_union_state"])
            stats["dijkstra_runs"] += fb_stats["dijkstra_runs"]
            stats["seconds"] += fb_stats["seconds"]

    retry_subs, retry_notes = retry_zero_centroid_tasks(
        adj, link_cost, tasks, choice, stats, centroids,
        origin_nodes, dest_nodes, coords, k, effective_rounds,
        workers, max_paths_per_key, centroid_repair_max_mi,
        progress=progress, stagnation_limit=stagnation_limit,
        cap_task_paths=endpoint_present)
    substitutions = substitutions + retry_subs
    if ee_tasks:
        if progress:
            log("EE: %d task(s) in a separate build, so EI/IE "
                "destinations can't share their penalty rounds"
                % len(ee_tasks))
        _c, ee_choice, ee_stats = build_choice_sets(
            adj, link_cost, ee_tasks, k=k,
            max_rounds=max_rounds if max_rounds > 0 else max(2 * k, 4),
            workers=workers, max_paths_per_key=max_paths_per_key,
            progress=progress, stagnation_limit=None,
            cap_task_paths=False, choice=choice, ee_choice=ee_choice,
            union_state=stats["union_state"],
            ee_union_state=stats["ee_union_state"])
        stats["dijkstra_runs"] += ee_stats["dijkstra_runs"]
        stats["origins"] += ee_stats["origins"]
        stats["seconds"] += ee_stats["seconds"]
        merged_cats = {key: set(cats) for key, cats
                       in stats.get("key_categories", {}).items()}
        for key, cats in ee_stats.get("key_categories", {}).items():
            merged_cats.setdefault(key, set()).update(cats)
        stats["key_categories"] = {key: sorted(cats) for key, cats
                                   in merged_cats.items()}
        stats["collisions"] = {key: cats for key, cats
                               in stats["key_categories"].items()
                               if len(cats) > 1}
        stats["covered_links"] = stats["union_state"][2]
    # Dedupe state is build-internal and can be large; covered_links
    # (kept in stats) is all the report needs from it.
    stats.pop("union_state", None)
    stats.pop("ee_union_state", None)
    collector.notes.extend(retry_notes)
    if progress:
        for note in retry_notes:
            log(note)
    write_centroid_substitutions(audit_dir, substitutions)

    os.makedirs(choice_dir, exist_ok=True)
    choice_path = os.path.join(choice_dir, "choice_sets.pkl")
    ee_path = os.path.join(choice_dir, "ee_choice_sets.pkl")
    # Atomic write: dump to a temp file in the same folder, verify
    # it loads back in the runner's format, then os.replace over
    # the previous good pickle. A crash mid-dump can no longer
    # destroy the prior usable choice set.
    for path, obj in ((choice_path, choice), (ee_path, ee_choice)):
        tmp_path = path + ".tmp"
        try:
            with open(tmp_path, "wb") as fh:
                pickle.dump(obj, fh, protocol=4)
            with open(tmp_path, "rb") as fh:
                check = pickle.load(fh)
            if len(check) != len(obj) or any(
                    not paths or any(len(p) < 2 for p in paths)
                    for paths in check.values()):
                raise ValueError("verification failed for %s" % path)
            os.replace(tmp_path, path)
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
    for record in records:
        if record.refresh_paths() == 0:
            reasons = [t.zero_reason for t in record.tasks
                       if t.kind != "endpoint" and t.zero_reason]
            if record.groups and record.endpoint_fallback:
                record.zero_reason = (
                    "no path from endpoint connectors or centroid "
                    "fallback (%s)" % (reasons[0] if reasons
                                       else "no path"))
            elif reasons:
                record.zero_reason = reasons[0]
            else:
                record.zero_reason = "no path in the network"
    endpoint_lines = endpoint_report_lines(
        collector.endpoint_stats, collector.category_share_total,
        tasks, records)
    coverage = write_coverage(audit_dir, records, collector.zero,
                              choice, ee_choice, stats, link_stats,
                              collector.notes, k,
                              endpoint_lines=endpoint_lines)
    if progress:
        log("wrote %s (%d zone pairs) and %s (%d EE zone pairs)"
            % (choice_path, len(choice), ee_path, len(ee_choice)))
        log("coverage: %s" % coverage["report_path"])
        for row in coverage["rows"]:
            log("  %-11s %d/%d pairs with paths, %d zero"
                % (row["category"], row["covered"], row["requested"],
                   row["zero"]))
    return {"choice": choice, "ee_choice": ee_choice, "tasks": tasks,
            "pairs": records, "coverage": coverage, "stats": stats,
            "link_stats": link_stats, "choice_path": choice_path,
            "ee_path": ee_path, "notes": collector.notes,
            "endpoint_stats": collector.endpoint_stats,
            "endpoint_lines": endpoint_lines,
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
                         "as in build_ee_choice_sets.py; with endpoint "
                         "samples, max(2k,4,--endpoint-slots))")
    ap.add_argument("--intrazonal-endpoint-pairs", type=int, default=5,
                    help="representative endpoint pairs kept per zone "
                         "(default 5)")
    ap.add_argument("--intrazonal-paths-per-pair", type=int, default=1,
                    help="paths per intrazonal endpoint pair "
                         "(default 1, so a zone gets about k paths "
                         "spread over distinct real endpoints)")
    ap.add_argument("--snap-max-mi", type=float, default=1.0,
                    help="max distance to snap endpoint coordinates "
                         "(intrazonal and endpoint_samples.csv) to a "
                         "usable node (default 1.0 mi)")
    ap.add_argument("--endpoint-samples", default=None,
                    help="distributed endpoint samples CSV (default: "
                         "demand/endpoint_samples.csv when it exists; "
                         "absent means centroid loading)")
    ap.add_argument("--connectors-per-zone", type=int,
                    default=CONNECTORS_PER_ZONE,
                    help="endpoint connector nodes kept per "
                         "zone-direction (default 8)")
    ap.add_argument("--endpoint-slots", type=int,
                    default=ENDPOINT_SLOTS,
                    help="list slots per distributed pair category, "
                         "split across connector pairs by weight "
                         "(default 20)")
    ap.add_argument("--endpoint-connector-pairs", type=int,
                    default=ENDPOINT_CONNECTOR_PAIRS,
                    help="connector pairs kept per distributed pair "
                         "category (default 5)")
    ap.add_argument("--endpoint-max-distinct-per-pair", type=int,
                    default=0,
                    help="cap distinct paths generated per connector "
                         "pair, duplicate-filling the rest of its "
                         "slots (default 0 = up to its slot count)")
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
                    help="cap non-endpoint paths in one merged "
                         "zone-pair entry (default 0 = no cap, as in "
                         "the EE union; endpoint slot lists are "
                         "exempt so frequency is not truncated)")
    ap.add_argument("--centroid-repair-max-mi", type=float,
                    default=CENTROID_REPAIR_MAX_MI,
                    help="max distance for a substitute node when a "
                         "zone centroid cannot start/end a path "
                         "(default 2.0 mi)")
    ap.add_argument("--require-endpoint-samples", action="store_true",
                    help="fail if endpoint_samples.csv is absent "
                         "instead of silently falling back to "
                         "centroid loading")
    ap.add_argument("--allow-zero-pairs", action="store_true",
                    help="exit 0 even if some requested pairs got "
                         "zero paths (default: exit 3)")
    args = ap.parse_args(argv)
    if args.k < 1:
        ap.error("--k must be >= 1")
    if args.connectors_per_zone < 1:
        ap.error("--connectors-per-zone must be >= 1")
    if args.endpoint_slots < 1:
        ap.error("--endpoint-slots must be >= 1")
    if args.endpoint_connector_pairs < 1:
        ap.error("--endpoint-connector-pairs must be >= 1")
    if args.endpoint_max_distinct_per_pair < 0:
        ap.error("--endpoint-max-distinct-per-pair must be >= 0")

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
            centroid_repair_max_mi=args.centroid_repair_max_mi,
            endpoint_samples_path=args.endpoint_samples,
            connectors_per_zone=args.connectors_per_zone,
            endpoint_slots=args.endpoint_slots,
            endpoint_connector_pairs=args.endpoint_connector_pairs,
            endpoint_max_distinct=args.endpoint_max_distinct_per_pair,
            require_endpoint_samples=args.require_endpoint_samples)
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
