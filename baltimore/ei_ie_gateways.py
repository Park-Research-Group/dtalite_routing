"""Three-tier EI/IE external-end gateways for the Baltimore demand rebuild.

Why this exists: the old demand builder sent every EI/IE leg through
the 15 EE highway crossings, one nearest crossing per external zone
by zone median. The full-demand calibration finished Dec 17 with
localized gridlock from that loading, including 20,664 peak agents
at a 5,400 veh/hr New York Avenue crossing. EI/IE now has its own
gateway logic here. EE does not come through this module at all: its
highway-only crossings and frozen construction stay where they were.

Eli approved three tiers on 2026-12-17. Each external leg end is
placed from its own trip-end coordinates:

  Tier 1  The end sits within snap range (default 1.0 mi) of a
          direction-usable network node, so it isn't really external
          to the streets. It keeps its coordinates and the
          choice-set builder handles it exactly like an internal
          distributed endpoint: direction-aware snap, connectors
          per zone, connector pairs per zone pair.
  Tier 2  A nearby end (nearest direction-capable crossing within
          25 mi by default) goes to the full topology-derived
          boundary crossing set: pure entries, pure exits, and
          two-way dead ends on motorway through tertiary roads.
          Nearest crossing first, with demand spilling to the next
          crossing once one reaches the target utilization
          (default 80% of hourly link capacity, external demand
          alone, which leaves some room for internal traffic on
          shared links).
  Tier 3  A far end (over 25 mi from every direction-capable
          crossing) only gets highway crossings, motorway or trunk,
          ranked by how far the crossing pulls the trip off the
          straight line to its internal end. A trip from deep
          Virginia enters on a freeway roughly on its way, not at
          the nearest local stub. The same capacity caps apply.

Keys: gateways and snapped external zones get their own zone ids,
allocated compactly above every id already in input_zone.csv, the
centroids, and the EE crossings. The rebuild writes those ids into
the output network's input_zone.csv, because the engine silently
skips an agent whose zone isn't defined there (the PySim port
mirrors Agent.cpp on this; see pysim/network.py _read_agent_record).
One pseudo zone per used gateway node and one per external zone
with tier-1 legs means a (from_zone, to_zone) zone pair can't
collide with an internal or EE zone pair, and two gateways can't
collide with each other. "OD pair" still means node-to-node in this
codebase; zone-to-zone is a "zone pair."

Nothing gets lost quietly. Tier counts have to sum to the external
leg total in every window and unplaced ends have to be zero, and
both are asserted rather than logged. Capacity targets are soft in
one specific way: if every crossing a leg could use is already at
the target, the leg still places, stepping through higher
utilization ceilings in ranked order, and the log names every
crossing that ends over target. Dropping the leg instead would
renormalize demand onto other crossings and hide the saturation.

Defaults a reader should know about, since each one moves traffic:

  - Candidate stubs must connect to the largest strongly connected
    component in the direction they'd serve. An entry that can't
    reach it, or an exit it can't reach, would only manufacture
    zero-path zone pairs. The audit's 465 candidates didn't have
    this filter, so expect a few fewer here; the log counts them.
  - Far legs claim highway capacity before nearby legs do. Far legs
    have no local-stub fallback, nearby ones do.
  - Spilling is bounded. Tier 2 may use at most 25 crossings
    within 5 mi beyond the nearest one's distance; tier 3 only
    highway crossings within 10 mi of the best detour. Saturated
    local crossings then overflow locally through stepped
    utilization ceilings, with a warning, instead of sending legs
    across the region at a tidy 80%.
  - Nearer demand claims local capacity first. Units (legs sharing
    a window, direction, external coordinate, and internal zone)
    sort by one-mile bands of distance to their best crossing, and
    bigger units go first only inside a band. A unit that splits
    keeps its internal destinations together, because the internal
    zone is part of the unit.
  - Tier 1 only snaps to screened streets: largest-SCC nodes that
    aren't stubs of any class. Legs whose only in-range nodes are
    cul-de-sacs, disconnected pairs, or freeway stubs fall through
    to tier 2 and its caps. Tier 1 itself stays uncapped, since the
    ends are real locations, but the log prints its busiest street
    nodes against directional capacity.
  - Peak and warmup loads are capped separately. Each is one hour
    of departures, so each gets the full hourly capacity; en-route
    overlap between the hours isn't modeled in the cap.
  - The caps are computed at full rebuilt demand. A scaled-down
    calibration inherits the same gateway shares, so its gateway
    utilizations scale down with the agent count.
  - Interior tertiary stubs stay in the candidate set, as approved.
    The candidate audit file carries distance to the nearest zone
    centroid so anyone can see how many look interior, and
    gateway_min_centroid_mi can filter them out if Eli ever wants
    that, but the default keeps the full set.
"""

import csv
import math
import os
from collections import Counter, defaultdict

CLASSES = ["motorway", "trunk", "primary", "secondary", "tertiary",
           "unclassified", "residential", "connector", "service"]
RANK = {c: i for i, c in enumerate(CLASSES)}
HIGHWAY_CLASSES = ("motorway", "trunk")
MI_LAT = 69.0
MI_LON = 53.0  # at Baltimore's latitude, matches the rest of the rebuild

# Utilization ceilings tried in order once the target is full. The
# last one always places the leg, which is what makes "unplaced = 0"
# an invariant instead of a hope.
_OVERFLOW_CEILINGS = (1.0, 1.25, 1.5, 2.0, float("inf"))


def dist_mi(a, b):
    return math.hypot((a[0] - b[0]) * MI_LON, (a[1] - b[1]) * MI_LAT)


def _f(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _i(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


class Grid:
    """Tiny spatial index, with the v2 audit script's fallback.

    The first audit version crashed when an external zone sat more
    than about 80 mi from the network, because the ring search gave
    up at max_ring and returned nothing. Here, if the ring search
    can't prove it found the k nearest points, the query falls back
    to brute force over every point. Far-external legs are exactly
    the case that needs it.
    """

    def __init__(self, points, cell_mi=2.0):
        self.cell = cell_mi
        self.buckets = defaultdict(list)
        self.points = dict(points)  # id -> (lon, lat)
        for pid, xy in self.points.items():
            self.buckets[self._key(xy)].append(pid)

    def _key(self, xy):
        return (int(xy[0] * MI_LON // self.cell),
                int(xy[1] * MI_LAT // self.cell))

    def nearest(self, xy, k=1, max_ring=40):
        if not self.points or k <= 0:
            return []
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
        # Not proven: too few points in range, or the k-th one is far
        # enough that an unsearched ring could hold a nearer point.
        # Brute force settles it.
        return sorted((dist_mi(xy, p), pid)
                      for pid, p in self.points.items())[:k]

    def nearest_within(self, xy, max_mi):
        """Nearest point within max_mi, or None. Snapping only ever
        needs this question answered, and asking it directly keeps
        a far-external leg from brute-forcing the whole network
        just to learn that no street is within a mile."""
        span = int(math.ceil(max_mi / self.cell)) + 1
        cx, cy = self._key(xy)
        best = None
        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                for pid in self.buckets.get((cx + dx, cy + dy), []):
                    d = dist_mi(xy, self.points[pid])
                    if d <= max_mi and (best is None or (d, pid) < best):
                        best = (d, pid)
        return best


def _read_link_types(link_path):
    """link_type -> (type_code, capacity_adjustment_factor), from the
    input_link_type.csv beside the link file when it's there."""
    path = os.path.join(os.path.dirname(os.path.abspath(link_path)),
                        "input_link_type.csv")
    types = {}
    if os.path.isfile(path):
        with open(path, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                lt = _i(row.get("link_type"))
                if lt is None:
                    continue
                adj = _f(row.get("capacity_adjustment_factor"), 1.0)
                types[lt] = ((row.get("type_code") or "a").strip(),
                             adj if adj > 0 else 1.0)
    return types


def read_links(link_path):
    """Engine-usable links from input_link.csv, split by direction.

    The filter follows the engine's own reader (pysim/network.py,
    mirroring DTALite), because a stub the engine doesn't load isn't
    a gateway and a capacity the engine doesn't see isn't a cap:
    walk/transit/bike mode codes go, link types coded n or b go,
    zero lanes, zero lane capacity, and zero speed limit go, and
    capacity carries the link type's capacity_adjustment_factor.
    Nothing gets an invented capacity. Duplicate directed links
    keep the first row only, which is the pipeline's standing rule
    since Eli verified the duplicates are OSM artifacts; summing
    them would invent lanes.
    """
    link_types = _read_link_types(link_path)
    out_links = defaultdict(list)
    in_links = defaultdict(list)
    seen = set()
    stats = {"rows": 0, "usable": 0, "skipped": 0, "duplicates": 0,
             "engine_skipped": 0}
    with open(link_path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fields = set(reader.fieldnames or [])
        for row in reader:
            stats["rows"] += 1
            u = _i(row.get("from_node_id"))
            v = _i(row.get("to_node_id"))
            length = _f(row.get("length"), None)
            if u is None or v is None or u == v or not length \
                    or length <= 0:
                stats["skipped"] += 1
                continue
            mode = (row.get("mode_code") or "").strip().lower()
            code, cap_adj = link_types.get(_i(row.get("link_type")),
                                           ("a", 1.0))
            lanes = _f(row.get("number_of_lanes"), 0.0)
            lane_cap = _f(row.get("lane_capacity_in_vhc_per_hour"), 0.0)
            speed = _f(row.get("speed_limit"), None)
            if speed is None and "speed_limit" not in fields:
                speed = _f(row.get("free_speed"), 0.0)
            if (mode in ("w", "t", "b", "n") or "n" in code or "b" in code
                    or lanes <= 0 or lane_cap < 1 or not speed
                    or speed < 1):
                stats["engine_skipped"] += 1
                continue
            direction = _i(row.get("direction"))
            pairs = ([(u, v), (v, u)] if direction == 0
                     else [(v, u)] if direction == -1 else [(u, v)])
            for a, b in pairs:
                if (a, b) in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add((a, b))
                link = {"u": a, "v": b,
                        "cls": (row.get("link_type_name") or "").strip().lower(),
                        "name": (row.get("name") or "").strip(),
                        "lanes": lanes,
                        "cap": lanes * lane_cap * cap_adj,
                        "length": length}
                out_links[a].append(link)
                in_links[b].append(link)
                stats["usable"] += 1
    if not stats["usable"]:
        raise ValueError("no engine-usable links in %s" % link_path)
    return dict(out_links), dict(in_links), stats


def stub_nodes(out_links, in_links):
    """Pure entries, pure exits, and one-neighbor dead ends, any
    road class. Gateways come from this set; tier-1 snapping stays
    out of it."""
    stubs = set()
    for nid in set(out_links) | set(in_links):
        outs, ins = out_links.get(nid, []), in_links.get(nid, [])
        neighbors = {l["v"] for l in outs} | {l["u"] for l in ins}
        if neighbors and not (ins and outs and len(neighbors) > 1):
            stubs.add(nid)
    return stubs

def _largest_scc(out_links, in_links):
    """Nodes in the largest strongly connected component (Kosaraju,
    iterative so a 140k-node network can't blow the stack)."""
    nodes = set(out_links) | set(in_links)
    visited = set()
    order = []
    for start in nodes:
        if start in visited:
            continue
        stack = [(start, iter([l["v"] for l in out_links.get(start, [])]))]
        visited.add(start)
        while stack:
            node, nbrs = stack[-1]
            advanced = False
            for nxt in nbrs:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append((nxt, iter(
                        [l["v"] for l in out_links.get(nxt, [])])))
                    advanced = True
                    break
            if not advanced:
                order.append(node)
                stack.pop()
    seen = set()
    best = set()
    for start in reversed(order):
        if start in seen:
            continue
        comp = set()
        stack = [start]
        seen.add(start)
        while stack:
            node = stack.pop()
            comp.add(node)
            for link in in_links.get(node, []):
                if link["u"] not in seen:
                    seen.add(link["u"])
                    stack.append(link["u"])
        if len(comp) > len(best):
            best = comp
    return best


def _reachable(seeds, links, key):
    """Nodes reachable from seeds following links[node][key]."""
    seen = set(seeds)
    stack = list(seeds)
    while stack:
        node = stack.pop()
        for link in links.get(node, []):
            if link[key] not in seen:
                seen.add(link[key])
                stack.append(link[key])
    return seen


def find_candidates(node_xy, centroids, out_links, in_links,
                    min_class="tertiary", min_centroid_mi=0.0):
    """Boundary stubs that can actually serve traffic.

    A candidate is a pure entry (no incoming links), a pure exit
    (no outgoing), or a two-way dead end (one undirected neighbor),
    on a road of min_class or better, which is what keeps
    residential cul-de-sacs out. On top of the audit script's
    topology, an entry has to be able to reach the largest strongly
    connected component and an exit has to be reachable from it.
    Returns (candidates, stats), candidates keyed by node.
    """
    if min_class not in RANK:
        raise ValueError("unknown gateway min class %r (one of %s)"
                         % (min_class, ", ".join(CLASSES)))
    scc = _largest_scc(out_links, in_links)
    can_reach_scc = _reachable(scc, in_links, "u")
    scc_can_reach = _reachable(scc, out_links, "v")
    cent_xy = {z: (lon, lat) for z, (_n, lon, lat) in centroids.items()}
    cent_grid = Grid(cent_xy) if cent_xy else None
    stats = {"scc_nodes": len(scc),
             "network_nodes": len(set(out_links) | set(in_links)),
             "stubs_by_class": Counter(), "excluded_class": 0,
             "excluded_disconnected": 0, "excluded_centroid_dist": 0,
             "excluded_no_coords": 0, "disconnected_nodes": []}
    cands = {}
    for nid in sorted(set(out_links) | set(in_links)):
        outs, ins = out_links.get(nid, []), in_links.get(nid, [])
        neighbors = {l["v"] for l in outs} | {l["u"] for l in ins}
        if not neighbors or (ins and outs and len(neighbors) > 1):
            continue  # ordinary interior node
        links = outs + ins
        best = min(links, key=lambda l: RANK.get(l["cls"], 99))
        stats["stubs_by_class"][best["cls"] or "(blank)"] += 1
        # Class is per direction. A stub that's a motorway coming
        # in and a tertiary road going out must not put its tertiary
        # exit in the tier-3 highway pool.
        entry_best = (min(outs, key=lambda l: RANK.get(l["cls"], 99))
                      if outs else None)
        exit_best = (min(ins, key=lambda l: RANK.get(l["cls"], 99))
                     if ins else None)
        entry_class_ok = (entry_best is not None and RANK.get(
            entry_best["cls"], 99) <= RANK[min_class])
        exit_class_ok = (exit_best is not None and RANK.get(
            exit_best["cls"], 99) <= RANK[min_class])
        if not entry_class_ok and not exit_class_ok:
            stats["excluded_class"] += 1
            continue
        if nid not in node_xy:
            stats["excluded_no_coords"] += 1
            continue
        xy = node_xy[nid]
        near = cent_grid.nearest(xy) if cent_grid else []
        dist_cent = near[0][0] if near else -1.0
        if min_centroid_mi and 0 <= dist_cent < min_centroid_mi:
            stats["excluded_centroid_dist"] += 1
            continue
        entry_ok = entry_class_ok and nid in can_reach_scc
        exit_ok = exit_class_ok and nid in scc_can_reach
        if not entry_ok and not exit_ok:
            stats["excluded_disconnected"] += 1
            stats["disconnected_nodes"].append(nid)
            continue
        cands[nid] = {
            "node": nid, "lon": xy[0], "lat": xy[1],
            "kind": ("entry" if not ins else
                     "exit" if not outs else "both"),
            "cls": best["cls"], "name": best["name"],
            "entry_cls": entry_best["cls"] if entry_best else "",
            "exit_cls": exit_best["cls"] if exit_best else "",
            "entry_name": entry_best["name"] if entry_best else "",
            "exit_name": exit_best["name"] if exit_best else "",
            "entry_cap": sum(l["cap"] for l in outs) if entry_ok else 0.0,
            "exit_cap": sum(l["cap"] for l in ins) if exit_ok else 0.0,
            "lanes_out": sum(l["lanes"] for l in outs),
            "lanes_in": sum(l["lanes"] for l in ins),
            "dist_centroid_mi": dist_cent,
            "nearest_zone": near[0][1] if near else "",
            "stub_links": len(links),
            "in_scc": nid in scc,
        }
    stats["_scc"] = scc
    if not cands:
        raise ValueError("no EI/IE gateway candidates at class >= %s; "
                         "check link_type_name in the link file"
                         % min_class)
    return cands, stats


def _allocate(ranked, demand, loads, window, direction, target_util):
    """Split demand legs over ranked (node, capacity) crossings.

    Nearest (or best-ranked) first up to the target utilization,
    then spill. If the whole ranked set is at target, the ceiling
    steps up rather than the legs disappearing, so this always
    places every leg. Returns [(node, count, over_target), ...] and
    updates loads in place.
    """
    left = demand
    placed = []
    ceilings = [target_util] + [c for c in _OVERFLOW_CEILINGS
                                if c > target_util]
    for ceiling in ceilings:
        if left <= 0:
            break
        for node, cap in ranked:
            if left <= 0:
                break
            if cap <= 0:
                continue
            if ceiling == float("inf"):
                room = left
            else:
                room = int(math.floor(ceiling * cap + 1e-9)) \
                    - loads[(window, direction, node)]
            take = min(left, max(room, 0))
            if take:
                loads[(window, direction, node)] += take
                placed.append((node, take, ceiling > target_util))
                left -= take
    if left:
        raise AssertionError(
            "gateway allocation left %d legs unplaced (%s %s); the "
            "ranked set must have been empty" % (left, window, direction))
    # One node can appear at two ceilings. Fold by (node, over) so
    # legs placed within the target don't get reported as overflow
    # just because later legs at the same crossing were.
    merged = {}
    for node, count, over in placed:
        merged[(node, over)] = merged.get((node, over), 0) + count
    order = {node: i for i, (node, _c) in enumerate(ranked)}
    return [(node, count, over) for (node, over), count
            in sorted(merged.items(),
                      key=lambda kv: (order[kv[0][0]], kv[0][1]))]


def _detour_mi(external_xy, gateway_xy, internal_xy):
    """Extra miles the gateway adds over the straight line between
    the trip ends. This is the bearing test for far legs: a freeway
    stub roughly on the way scores near zero, one behind the trip
    or past the destination scores the whole backtrack."""
    return (dist_mi(external_xy, gateway_xy)
            + dist_mi(gateway_xy, internal_xy)
            - dist_mi(external_xy, internal_xy))


def assign_external_legs(legs, node_xy, centroids, link_path,
                         existing_zone_ids=(), snap_mi=1.0, far_mi=25.0,
                         target_util=0.80, min_class="tertiary",
                         min_centroid_mi=0.0, spill_mi=5.0,
                         spill_detour_mi=10.0, spill_candidates=25,
                         pseudo_zone_start=None,
                         log=None):
    """Place every EI/IE leg's external end.

    legs are dicts with window, direction ("EI"/"IE"), external_zone,
    internal_zone, external_xy (lon/lat, required), internal_xy
    (lon/lat or None), and optionally external_xy_source. Each leg
    gains tier, pseudo_zone, gateway_node (tiers 2/3), snapped_node
    and snap_dist_mi (tier 1), assignment_dist_mi, and over_target.
    The input dicts are updated in place and also returned, because
    the demand builder keeps references to the same legs for its
    distribution rows and endpoint samples.

    Returns a result dict: legs, pseudo_zones (id -> record),
    candidates, loads, and stats with everything the log and the
    manifest print. Raises if a leg has no external coordinates or
    if conservation fails; there isn't a quiet path through here.
    """
    if snap_mi < 0 or far_mi <= 0:
        raise ValueError("snap distance must be >= 0 and far distance "
                         "> 0 (got %s, %s)" % (snap_mi, far_mi))
    if not 0 < target_util <= 2.0:
        raise ValueError("gateway target utilization must be in "
                         "(0, 2], got %s" % target_util)
    log = log or (lambda msg: None)
    for leg in legs:
        if leg.get("external_xy") is None:
            raise ValueError(
                "EI/IE leg from external zone %s has no external "
                "coordinates and no zone median to fall back on; "
                "refusing to drop it silently" % leg.get("external_zone"))
        leg["tier"] = None

    out_links, in_links, link_stats = read_links(link_path)
    candidates, cand_stats = find_candidates(
        node_xy, centroids, out_links, in_links, min_class,
        min_centroid_mi)
    log("gateways: %d candidates at class >= %s (%d links usable, "
        "largest SCC %d of %d nodes; excluded %d stubs below class, "
        "%d disconnected from the SCC, %d inside %.2f mi of a "
        "centroid, %d without coordinates)"
        % (len(candidates), min_class, link_stats["usable"],
           cand_stats["scc_nodes"], cand_stats["network_nodes"],
           cand_stats["excluded_class"],
           cand_stats["excluded_disconnected"],
           cand_stats["excluded_centroid_dist"], min_centroid_mi,
           cand_stats["excluded_no_coords"]))
    log("gateways: link reader matches the engine (%d rows, %d "
        "engine-skipped for mode/type/zero lanes/capacity/speed, %d "
        "duplicate directed links dropped first-keep, capacity "
        "includes capacity_adjustment_factor)"
        % (link_stats["rows"], link_stats["engine_skipped"],
           link_stats["duplicates"]))
    scc = cand_stats.pop("_scc")
    stubs = stub_nodes(out_links, in_links)

    # Direction pools. EI legs enter, so they need outgoing links at
    # the gateway; IE legs leave, so they need incoming ones. A
    # divided highway contributes a separate node to each pool.
    pools = {}
    for direction, cap_key in (("EI", "entry_cap"), ("IE", "exit_cap")):
        cls_key = "entry_cls" if direction == "EI" else "exit_cls"
        pool = {n: c for n, c in candidates.items() if c[cap_key] > 0}
        if not pool:
            raise ValueError("no %s-capable gateway candidates"
                             % direction)
        highway = {n: c for n, c in pool.items()
                   if c[cls_key] in HIGHWAY_CLASSES}
        if not highway:
            raise ValueError(
                "no highway (%s) gateway candidates for %s legs, so "
                "far-external legs would have nowhere to go"
                % ("/".join(HIGHWAY_CLASSES), direction))
        pools[direction] = {
            "pool": pool, "highway": highway, "cap_key": cap_key,
            "grid": Grid({n: (c["lon"], c["lat"])
                          for n, c in pool.items()}),
        }
    # Tier-1 snapping only accepts real streets: nodes in the
    # largest SCC that aren't stubs of any class. A cul-de-sac, a
    # disconnected pair, and a freeway entry all fail, and a leg
    # whose only in-range nodes fail falls through to tier 2 where
    # capacity caps apply, instead of loading thousands of legs
    # onto an unrecorded stub. The unscreened grids exist only to
    # count those fall-throughs in the log.
    screened = {n for n in scc if n not in stubs and n in node_xy}
    snap_grids = {
        "EI": Grid({n: node_xy[n] for n in screened if n in out_links},
                   cell_mi=1.0),
        "IE": Grid({n: node_xy[n] for n in screened if n in in_links},
                   cell_mi=1.0),
    }
    raw_grids = {
        "EI": Grid({n: node_xy[n] for n in out_links if n in node_xy},
                   cell_mi=1.0),
        "IE": Grid({n: node_xy[n] for n in in_links if n in node_xy},
                   cell_mi=1.0),
    }
    log("gateways: tier-1 snap pool is %d screened street nodes "
        "(largest SCC minus %d stubs of any class); legs with only "
        "stub or disconnected nodes in range fall through to tier 2"
        % (len(screened), len(stubs)))
    # --- tiering, per leg, from the leg's own coordinates ---
    snap_cache = {}
    near_cache = {}
    for leg in legs:
        direction = leg["direction"]
        xy = leg["external_xy"]
        key = (direction, round(xy[0], 7), round(xy[1], 7))
        if key not in snap_cache:
            found = snap_grids[direction].nearest_within(xy, snap_mi)
            fell = (found is None and raw_grids[direction]
                    .nearest_within(xy, snap_mi) is not None)
            snap_cache[key] = ((found if found else (float("inf"), None))
                               + (fell,))
            found = pools[direction]["grid"].nearest(xy)
            near_cache[key] = found[0][0] if found else float("inf")
        snap_dist, snap_node, fell_through = snap_cache[key]
        leg["snap_fell_through"] = fell_through
        leg["nearest_crossing_mi"] = near_cache[key]
        if snap_node is not None and snap_dist <= snap_mi:
            leg["tier"] = 1
            leg["snapped_node"] = snap_node
            leg["snap_dist_mi"] = snap_dist
            leg["gateway_node"] = None
            leg["assignment_dist_mi"] = snap_dist
            leg["over_target"] = False
            leg["spilled"] = False
            # Samples carry the screened node's own coordinates, so
            # the choice-set builder's independent snap lands on
            # the same street instead of rediscovering a stub.
            leg["snapped_xy"] = node_xy[snap_node]
            leg["snapped_cap"] = sum(
                l["cap"] for l in (out_links if direction == "EI"
                                   else in_links).get(snap_node, []))
        else:
            leg["tier"] = 3 if near_cache[key] > far_mi else 2
            leg["snapped_node"] = None
            leg["snap_dist_mi"] = snap_dist

    # --- capacity-aware assignment for tiers 2 and 3 ---
    loads = Counter()  # (window, direction, node) -> legs
    units = defaultdict(list)
    for leg in legs:
        if leg["tier"] == 1:
            continue
        xy = leg["external_xy"]
        units[(leg["window"], leg["direction"], leg["tier"],
               round(xy[0], 7), round(xy[1], 7),
               leg["internal_zone"])].append(leg)
    # Rank each unit's crossings, then bound the spill window
    # before any capacity gets claimed. The first version walked
    # the whole pool at the target, which meant saturated local
    # crossings quietly sent legs to a freeway 12 miles away while
    # the log still said zero over target. Tier 2 may spill only to
    # crossings within spill_mi of the nearest one's distance (and
    # at most spill_candidates of them, the audit script's count);
    # tier 3 may spill only within spill_detour_mi of the best
    # detour. Past that window the stepped ceilings fire locally,
    # so saturation shows up as utilization Eli can see rather than
    # geography he can't.
    ranking_cache = {}
    prepared = []
    for key, group in units.items():
        window, direction, tier, _lon, _lat, internal_zone = key
        xy = group[0]["external_xy"]
        pool_info = pools[direction]
        cache_key = (tier, direction, _lon, _lat,
                     internal_zone if tier == 3 else None)
        got = ranking_cache.get(cache_key)
        if got is None:
            if tier == 3:
                pts = [l["internal_xy"] for l in group
                       if l.get("internal_xy") is not None]
                if pts:
                    internal_xy = (sum(q[0] for q in pts) / len(pts),
                                   sum(q[1] for q in pts) / len(pts))
                else:
                    _n, clon, clat = centroids[internal_zone]
                    internal_xy = (clon, clat)
                scored = sorted(
                    ((_detour_mi(xy, (c["lon"], c["lat"]), internal_xy),
                      dist_mi(xy, (c["lon"], c["lat"])), n, c)
                     for n, c in pool_info["highway"].items()),
                    key=lambda t: (t[0], t[1], t[2]))
                priority = scored[0][0]
                bounded = [(n, c) for score, _d, n, c in scored
                           if score <= priority + spill_detour_mi]
            else:
                scored = sorted(
                    ((dist_mi(xy, (c["lon"], c["lat"])), n, c)
                     for n, c in pool_info["pool"].items()),
                    key=lambda t: (t[0], t[1]))
                priority = scored[0][0]
                bounded = [(n, c) for d, n, c in scored
                           if d <= priority + spill_mi]
            got = (bounded[:max(1, spill_candidates)], priority)
            ranking_cache[cache_key] = got
        ranked, priority = got
        prepared.append((key, group, ranked, priority))
    # Far legs first, then nearby. Inside a tier, nearer demand
    # claims local capacity first: units sort by one-mile bands of
    # distance to their best crossing (detour for tier 3), and only
    # inside a band does the bigger unit go first. That keeps the
    # audit script's bigger-first reasoning where it's harmless,
    # while an equal-size unit 4 miles out can no longer beat one
    # 1.2 miles out just because its longitude sorted earlier.
    prepared.sort(key=lambda t: (
        0 if t[0][2] == 3 else 1, int(t[3] // 1.0), -len(t[1]),
        t[3], t[0]))
    for key, group, ranked, _priority in prepared:
        window, direction, tier = key[0], key[1], key[2]
        xy = group[0]["external_xy"]
        cap_key = pools[direction]["cap_key"]
        allocation = _allocate(
            [(node, cand[cap_key]) for node, cand in ranked],
            len(group), loads, window, direction, target_util)
        pos = 0
        for node, count, over in allocation:
            cand = candidates[node]
            for leg in group[pos:pos + count]:
                leg["gateway_node"] = node
                leg["assignment_dist_mi"] = dist_mi(
                    xy, (cand["lon"], cand["lat"]))
                leg["over_target"] = over
                leg["spilled"] = node != ranked[0][0]
            pos += count
        if pos != len(group):
            raise AssertionError("gateway allocation placed %d of %d "
                                 "legs in one unit" % (pos, len(group)))

    # --- pseudo zones ---
    tier1_zones = sorted({leg["external_zone"] for leg in legs
                          if leg["tier"] == 1})
    used_gateways = sorted({leg["gateway_node"] for leg in legs
                            if leg["tier"] in (2, 3)})
    floor = max([999] + [int(z) for z in existing_zone_ids]
                + list(centroids))
    start = pseudo_zone_start if pseudo_zone_start is not None \
        else floor + 1
    if start <= floor:
        raise ValueError(
            "pseudo zone start %d collides with an existing zone id "
            "(highest in use is %d); pick something above it"
            % (start, floor))
    pseudo_zones = {}
    zone_of_external = {}
    zone_of_gateway = {}
    next_id = start
    tier1_pts = defaultdict(list)
    for leg in legs:
        if leg["tier"] == 1:
            tier1_pts[leg["external_zone"]].append(leg["external_xy"])
    for zone in tier1_zones:
        pts = tier1_pts[zone]
        pseudo_zones[next_id] = {
            "pseudo_zone_id": next_id, "kind": "snapped_external",
            "external_zone": zone, "gateway_node": "",
            "cls": "", "name": "",
            "lon": sum(p[0] for p in pts) / len(pts),
            "lat": sum(p[1] for p in pts) / len(pts),
            "entry_cap": "", "exit_cap": ""}
        zone_of_external[zone] = next_id
        next_id += 1
    for node in used_gateways:
        cand = candidates[node]
        pseudo_zones[next_id] = {
            "pseudo_zone_id": next_id, "kind": "gateway",
            "external_zone": "", "gateway_node": node,
            "cls": cand["cls"], "name": cand["name"],
            "lon": cand["lon"], "lat": cand["lat"],
            "entry_cap": cand["entry_cap"], "exit_cap": cand["exit_cap"]}
        zone_of_gateway[node] = next_id
        next_id += 1
    for leg in legs:
        leg["pseudo_zone"] = (zone_of_external[leg["external_zone"]]
                              if leg["tier"] == 1
                              else zone_of_gateway[leg["gateway_node"]])

    # Representative node per snapped pseudo zone and direction: the
    # node most of its legs snapped to. The choice-set builder only
    # uses it as the distribution row's identity node and as the
    # fallback when no connector pair finds a path, so it wants a
    # real snapped node, not an invented centroid.
    representatives = {}
    snap_counts = defaultdict(Counter)
    for leg in legs:
        if leg["tier"] == 1:
            snap_counts[(leg["pseudo_zone"], leg["direction"])][
                leg["snapped_node"]] += 1
    for key, counter in snap_counts.items():
        representatives[key] = sorted(
            counter.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

    stats = _stats(legs, candidates, loads, target_util, snap_mi,
                   far_mi, spill_mi)
    stats["candidates"] = len(candidates)
    stats["candidate_stats"] = cand_stats
    stats["link_stats"] = link_stats
    stats["pseudo_zone_start"] = start
    stats["pseudo_zones"] = len(pseudo_zones)
    stats["snapped_zones"] = len(tier1_zones)
    stats["gateways_used"] = len(used_gateways)
    stats["config"] = {"snap_mi": snap_mi, "far_mi": far_mi,
                       "target_util": target_util,
                       "min_class": min_class,
                       "min_centroid_mi": min_centroid_mi,
                       "spill_mi": spill_mi,
                       "spill_detour_mi": spill_detour_mi,
                       "spill_candidates": spill_candidates}
    for line in stats_lines(stats):
        log(line)
    return {"legs": legs, "pseudo_zones": pseudo_zones,
            "candidates": candidates, "loads": dict(loads),
            "representatives": representatives, "stats": stats}


def _tier1_top(legs):
    """Busiest screened snap nodes, with external load against the
    node's total directional link capacity. Tier 1 has no cap by
    design, since the ends are real street locations, but Eli still
    needs to see whether gridlock just moved onto a local street."""
    counts = Counter()
    caps = {}
    for leg in legs:
        if leg["tier"] == 1:
            key = (leg["snapped_node"], leg["direction"])
            counts[key] += 1
            caps[key] = leg.get("snapped_cap", 0.0)
    rows = [{"node": n, "direction": d, "load": c,
             "capacity": caps[(n, d)],
             "utilization": c / caps[(n, d)] if caps[(n, d)] else 0.0}
            for (n, d), c in counts.items()]
    return sorted(rows, key=lambda r: -r["utilization"])[:10]


def _stats(legs, candidates, loads, target_util, snap_mi, far_mi,
           spill_mi=5.0):
    windows = sorted({leg["window"] for leg in legs})
    per_window = {}
    for window in windows:
        here = [leg for leg in legs if leg["window"] == window]
        tiers = Counter(leg["tier"] for leg in here)
        unplaced = sum(1 for leg in here
                       if leg["tier"] not in (1, 2, 3)
                       or (leg["tier"] in (2, 3)
                           and leg.get("gateway_node") is None)
                       or (leg["tier"] == 1
                           and leg.get("snapped_node") is None))
        if sum(tiers.values()) != len(here) or unplaced:
            raise AssertionError(
                "EI/IE conservation failed in %s: tiers %s sum to %d "
                "of %d external legs, %d unplaced"
                % (window, dict(tiers), sum(tiers.values()),
                   len(here), unplaced))
        beyond = [l for l in here if l["tier"] == 2
                  and l["assignment_dist_mi"]
                  > l["nearest_crossing_mi"] + spill_mi + 1e-6]
        if beyond:
            raise AssertionError(
                "%d tier-2 legs in %s spilled past the %.1f mi spill "
                "window; the bound isn't holding"
                % (len(beyond), window, spill_mi))
        snaps = sorted(leg["snap_dist_mi"] for leg in here
                       if leg["tier"] == 1)
        utils = []
        for (w, direction, node), load in loads.items():
            if w != window or not load:
                continue
            cap = candidates[node]["entry_cap" if direction == "EI"
                                   else "exit_cap"]
            utils.append({"node": node, "direction": direction,
                          "load": load, "capacity": cap,
                          "utilization": load / cap if cap else 0.0,
                          "cls": candidates[node]["cls"],
                          "name": candidates[node]["name"]})
        utils.sort(key=lambda r: -r["utilization"])
        per_window[window] = {
            "legs": len(here),
            "tiers": {t: tiers.get(t, 0) for t in (1, 2, 3)},
            "directions": {d: sum(1 for l in here
                                  if l["direction"] == d)
                           for d in ("EI", "IE")},
            "tier_directions": {
                (t, d): sum(1 for l in here if l["tier"] == t
                            and l["direction"] == d)
                for t in (1, 2, 3) for d in ("EI", "IE")},
            "unplaced": unplaced,
            "gateways_used": len({l["gateway_node"] for l in here
                                  if l["tier"] in (2, 3)}),
            "gateway_directions_used": len(utils),
            "max_utilization": utils[0]["utilization"] if utils else 0.0,
            "over_target": [u for u in utils
                            if u["utilization"] > target_util + 1e-9],
            "over_capacity": [u for u in utils
                              if u["utilization"] > 1.0 + 1e-9],
            "top_gateways": utils[:10],
            "snap_mi_summary": {
                "count": len(snaps),
                "mean": sum(snaps) / len(snaps) if snaps else 0.0,
                "median": snaps[len(snaps) // 2] if snaps else 0.0,
                "p95": snaps[min(len(snaps) - 1,
                                 int(0.95 * len(snaps)))] if snaps else 0.0,
                "max": snaps[-1] if snaps else 0.0},
            "assignment_dist_max_mi": max(
                [l["assignment_dist_mi"] for l in here
                 if l["tier"] in (2, 3)] or [0.0]),
            "tier2_assignment_dist_max_mi": max(
                [l["assignment_dist_mi"] for l in here
                 if l["tier"] == 2] or [0.0]),
            "legs_over_target": sum(1 for l in here
                                    if l.get("over_target")),
            "legs_spilled": sum(1 for l in here if l.get("spilled")),
            "snap_fell_through": sum(1 for l in here
                                     if l.get("snap_fell_through")),
            "tier2_max_beyond_nearest_mi": max(
                [l["assignment_dist_mi"] - l["nearest_crossing_mi"]
                 for l in here if l["tier"] == 2] or [0.0]),
            "tier1_top_nodes": _tier1_top(here),
            "median_fallback_legs": sum(
                1 for l in here
                if l.get("external_xy_source") == "zone_median"),
        }
    return {"per_window": per_window, "target_util": target_util,
            "snap_mi": snap_mi, "far_mi": far_mi}


def stats_lines(stats):
    """The gateway log block. Every cap and fallback prints, because
    an undisclosed default in this pipeline has already cost a
    calibration run."""
    cfg = stats["config"]
    lines = ["EI/IE gateways: snap <= %.2f mi, far > %.1f mi from any "
             "direction-capable crossing, target utilization %.0f%% "
             "of hourly link capacity (external demand alone, per "
             "window and direction), candidates %s or better, "
             "interior stubs %s"
             % (cfg["snap_mi"], cfg["far_mi"], 100 * cfg["target_util"],
                cfg["min_class"],
                "kept" if not cfg["min_centroid_mi"]
                else "filtered inside %.2f mi of a centroid"
                % cfg["min_centroid_mi"]),
             "EI/IE spilling is bounded: tier 2 may use at most %d "
             "crossings within %.1f mi beyond the nearest one's "
             "distance, tier 3 only highway crossings within %.1f mi "
             "of the best detour. Past that window utilization "
             "ceilings step up locally, so saturation can't hide as "
             "a long-distance spill."
             % (cfg["spill_candidates"], cfg["spill_mi"],
                cfg["spill_detour_mi"]),
             "EI/IE gateways: %d candidates, %d gateway nodes used, "
             "%d snapped external zones, %d pseudo zones from id %d "
             "(EE crossings untouched and not in this set unless the "
             "topology also finds them as stubs)"
             % (stats["candidates"], stats["gateways_used"],
                stats["snapped_zones"], stats["pseudo_zones"],
                stats["pseudo_zone_start"])]
    for window in sorted(stats["per_window"]):
        w = stats["per_window"][window]
        total = w["legs"] or 1
        lines.append(
            "EI/IE %s: %d external legs (EI %d, IE %d); tier 1 "
            "snapped %d (%.1f%%), tier 2 nearby gateway %d (%.1f%%), "
            "tier 3 far highway %d (%.1f%%); unplaced %d"
            % (window, w["legs"], w["directions"]["EI"],
               w["directions"]["IE"], w["tiers"][1],
               100.0 * w["tiers"][1] / total, w["tiers"][2],
               100.0 * w["tiers"][2] / total, w["tiers"][3],
               100.0 * w["tiers"][3] / total, w["unplaced"]))
        s = w["snap_mi_summary"]
        lines.append(
            "EI/IE %s: %d gateway nodes used (%d node-directions), "
            "max gateway utilization %.3f, %d node-directions over "
            "the %.0f%% target, %d over capacity; tier-1 snap "
            "distance mean %.3f mi, median %.3f, p95 %.3f, max %.3f; "
            "farthest tier-2 assignment %.1f mi, farthest gateway "
            "assignment %.1f mi; %d legs placed from a zone median "
            "because the leg had no external coordinates"
            % (window, w["gateways_used"],
               w["gateway_directions_used"], w["max_utilization"],
               len(w["over_target"]), 100 * stats["target_util"],
               len(w["over_capacity"]), s["mean"], s["median"],
               s["p95"], s["max"], w["tier2_assignment_dist_max_mi"],
               w["assignment_dist_max_mi"], w["median_fallback_legs"]))
        lines.append(
            "EI/IE %s spill accounting: %d legs spilled past their "
            "best crossing, %d legs placed over the target by "
            "stepped ceilings, tier-2 assignments at most %.2f mi "
            "beyond the nearest crossing (window %.1f mi, asserted); "
            "%d legs had only stub/disconnected nodes within snap "
            "range and fell through to tier 2"
            % (window, w["legs_spilled"], w["legs_over_target"],
               w["tier2_max_beyond_nearest_mi"], cfg["spill_mi"],
               w["snap_fell_through"]))
        if w["legs_over_target"]:
            lines.append(
                "EI/IE %s WARNING: %d legs overflowed their local "
                "crossings. They stayed local rather than spilling "
                "across the region, and the crossings below carry "
                "the utilization to prove it."
                % (window, w["legs_over_target"]))
        for u in w["tier1_top_nodes"][:5]:
            flag = (" WARNING tier-1 load alone exceeds the node's "
                    "directional capacity" if u["utilization"] > 1
                    else "")
            lines.append(
                "EI/IE %s tier-1 busiest street node: node %d %s load "
                "%d directional capacity %.0f external-only "
                "utilization %.3f%s"
                % (window, u["node"], u["direction"], u["load"],
                   u["capacity"], u["utilization"], flag))
        for u in w["over_target"]:
            lines.append(
                "EI/IE %s OVER TARGET: node %d %s %s load %d "
                "capacity %.0f utilization %.3f %s"
                % (window, u["node"], u["direction"], u["cls"],
                   u["load"], u["capacity"], u["utilization"],
                   u["name"][:40]))
        for u in w["top_gateways"][:5]:
            lines.append(
                "EI/IE %s busiest: node %d %s %s load %d capacity "
                "%.0f utilization %.3f %s"
                % (window, u["node"], u["direction"], u["cls"],
                   u["load"], u["capacity"], u["utilization"],
                   u["name"][:40]))
    return lines


def write_audit(result, audit_dir, demand_dir, lineterminator="\r\n"):
    """Write the gateway audit files and the pseudo-zone table.

    demand/ei_ie_pseudo_zones.csv is the contract with the rebuild
    coordinator, which appends those ids to the output
    input_zone.csv. The audit files carry every candidate (used or
    not), every gateway load, and tier counts per external zone.
    """
    os.makedirs(audit_dir, exist_ok=True)
    os.makedirs(demand_dir, exist_ok=True)
    written = {}

    def write(path, header, rows):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator=lineterminator)
            w.writerow(header)
            w.writerows(rows)
        return len(rows)

    pseudo = result["pseudo_zones"]
    written["pseudo_zones"] = write(
        os.path.join(demand_dir, "ei_ie_pseudo_zones.csv"),
        ["pseudo_zone_id", "kind", "external_zone", "gateway_node",
         "cls", "name", "lon", "lat", "entry_cap", "exit_cap"],
        [[r["pseudo_zone_id"], r["kind"], r["external_zone"],
          r["gateway_node"], r["cls"], r["name"], "%.7f" % r["lon"],
          "%.7f" % r["lat"], r["entry_cap"], r["exit_cap"]]
         for _id, r in sorted(pseudo.items())])

    zone_of_node = {r["gateway_node"]: zid for zid, r in pseudo.items()
                    if r["kind"] == "gateway"}
    written["candidates"] = write(
        os.path.join(audit_dir, "ei_ie_gateway_candidates.csv"),
        ["node", "pseudo_zone_id", "kind", "cls", "name", "lon", "lat",
         "entry_cap", "exit_cap", "lanes_out", "lanes_in",
         "dist_centroid_mi", "nearest_zone", "stub_links", "in_scc"],
        [[c["node"], zone_of_node.get(c["node"], ""), c["kind"],
          c["cls"], c["name"], "%.7f" % c["lon"], "%.7f" % c["lat"],
          c["entry_cap"], c["exit_cap"], c["lanes_out"], c["lanes_in"],
          round(c["dist_centroid_mi"], 3), c["nearest_zone"],
          c["stub_links"], int(c["in_scc"])]
         for _n, c in sorted(result["candidates"].items())])

    tiers_by_load = defaultdict(Counter)
    for leg in result["legs"]:
        if leg["tier"] in (2, 3):
            tiers_by_load[(leg["window"], leg["direction"],
                           leg["gateway_node"])][leg["tier"]] += 1
    load_rows = []
    for (window, direction, node), load in sorted(result["loads"].items()):
        if not load:
            continue
        cand = result["candidates"][node]
        cap = cand["entry_cap" if direction == "EI" else "exit_cap"]
        tiers = tiers_by_load[(window, direction, node)]
        load_rows.append([window, direction, node,
                          zone_of_node.get(node, ""), cand["cls"],
                          cand["name"], load, tiers.get(2, 0),
                          tiers.get(3, 0), cap,
                          round(load / cap, 4) if cap else ""])
    written["loads"] = write(
        os.path.join(audit_dir, "ei_ie_gateway_loads.csv"),
        ["window", "direction", "node", "pseudo_zone_id", "cls", "name",
         "load_legs", "tier2_legs", "tier3_legs", "capacity",
         "utilization"], load_rows)

    by_zone = defaultdict(Counter)
    for leg in result["legs"]:
        by_zone[(leg["external_zone"], leg["window"],
                 leg["direction"])][leg["tier"]] += 1
    written["zone_tiers"] = write(
        os.path.join(audit_dir, "ei_ie_external_zone_tiers.csv"),
        ["external_zone", "window", "direction", "legs", "tier1",
         "tier2", "tier3"],
        [[zone, window, direction, sum(c.values()), c.get(1, 0),
          c.get(2, 0), c.get(3, 0)]
         for (zone, window, direction), c in sorted(by_zone.items())])
    return written
