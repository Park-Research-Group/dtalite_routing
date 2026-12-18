"""Build Baltimore demand distributions from the raw UMD trip tables.

This is Builder 1 (demand creation) of the Baltimore demand rebuild. It
streams IntraflowTrips.csv, InflowTrips.csv and OutflowTrips.csv, keeps
mode=autoDriver legs (outbound departure_time plus the return leg at
departure_time_return with origin/destination reversed), and writes the
distribution files the wholerunner consumes, extended for EI/IE and
intrazonal demand. A coordinator script drives this module together
with the choice-set builder; everything here is importable, and the CLI
at the bottom is a thin wrapper around build_demand().

Classification (by trip-end zone, after the return-leg reversal):
  zones 1..405    internal, used directly
  zones 406..599  internal but dropped upstream; mapped to the nearest
                  of the 405 zone centroids by coordinates (one
                  assignment per zone, from the zone's median trip-end
                  coordinates)
  zones >= 600    external (609..1674 in the raw tables); each leg end
                  is placed from its own coordinates by
                  ei_ie_gateways.py in three tiers (Eli, 2026-12-17):
                  ends within snap range of a network node load at
                  real streets like internal distributed endpoints,
                  nearby ends use the full topology-derived boundary
                  crossing set with capacity-aware spilling, and far
                  ends enter or leave on highway crossings chosen by
                  how little the crossing pulls the trip off its line.
                  The old one-crossing-per-zone mapping onto the 15 EE
                  crossings gridlocked the full-demand calibration
                  and is gone. EE still uses those crossings, alone.
A leg is II, EI, IE or EE from its two ends. Windows are warmup
960-1019 and peak 1020-1079 (departure minute, inclusive bounds, the
same convention as count_peak_trips.py).

Coordinate systems differ: trip-end X/Y are a local meter grid, node
coords are lon/lat. An affine transform trip-XY -> lon/lat is fitted by
least squares from zones 1..405 (median trip-end coords per zone from a
first streaming pass vs the zone centroid lon/lat in input_node.csv),
with one outlier-trimming refit. Residuals go in the manifest and the
build fails if the RMS residual is implausibly large. No projection is
assumed.

Outputs:
  demand/internal_od_distribution.csv
      from_zone_id, to_zone_id, share -- peak II legs, intrazonal
      (from_zone == to_zone) rows INCLUDED. Existing contract columns.
  demand/warmup_od_distribution.csv
      Same columns, warmup II legs, intrazonal included.
  demand/ei_ie_od_distribution.csv
      from_zone_id, to_zone_id, from_node_id, to_node_id, direction,
      share -- peak EI/IE legs. The external end carries its own
      pseudo zone id (one per used gateway node, one per external
      zone with snapped tier-1 legs; see ei_ie_gateways.py) and the
      gateway node, or a representative snapped node for tier 1.
      The internal end is the mapped zone and its centroid node.
      Pseudo zones are what keep zone pairs from colliding: with
      100+ gateways borrowing ordinary zone ids, internal and EI/IE
      paths would union into shared choice-set entries and agents
      would draw each other's endpoints. The coordinator writes the
      pseudo ids into the output input_zone.csv, because the engine
      silently skips agents whose zone isn't defined there. EI/IE
      agents are GUIDED and counted with internal demand.
  demand/warmup_ei_ie_od_distribution.csv
      Same columns, warmup EI/IE legs (warmup preload traffic).
  demand/ee_od_distribution.csv
      from_zone_id, to_zone_id, from_node_id, to_node_id, share --
      carried over from build_od_distributions.py: uniform share over
      the directed crossing pairs. Pass --ee-directed when the pairs
      file is ee_od_pairs_directed.csv (already entry->exit directed,
      from find_ee_counterparts.py); without it the file is treated as
      the 79 undirected crossing-level pairs and both directions are
      emitted, as before. EE stays frozen background.
  demand/intrazonal_endpoint_pairs.csv
      window, zone_id, pair_id, from_lon, from_lat, to_lon, to_lat,
      zone_leg_count, sampled_pairs, represented_count,
      share_within_zone, share_overall -- sampled real trip-end
      coordinate pairs for intrazonal legs (reservoir sample, up to
      --intrazonal-sample pairs per zone and window). See the contract
      extension note below.
  demand/endpoint_samples.csv
      category, from_zone_id, to_zone_id, from_node_id, to_node_id,
      from_lon, from_lat, to_lon, to_lat, weight -- reservoir sample
      (up to --endpoint-sample per OD pair) of real trip-end coords
      for interzonal legs, so choice sets can load distributed
      endpoints instead of the single zone centroid. Categories:
      internal (peak II, mapped zones differ), warmup (warmup II),
      ei_ie / ei_ie_warmup (peak/warmup EI/IE, keyed by the
      distribution row's zones and node ids). Gateway rows carry
      coords only on the internal end, because the gateway node is
      the external end; tier-1 rows carry both ends' coords, since
      the external end is a real street location. Internal/warmup rows
      have blank node ids and both ends' coords. weight = pair leg
      count / samples emitted for the pair, so weights sum to the
      exact pair leg count; legs with missing coords are counted in
      the manifest but not sampled. Intrazonal (diagonal) legs stay
      in intrazonal_endpoint_pairs.csv.
  demand/internal_departure_profile.csv
  demand/warmup_departure_profile.csv
  demand/ei_ie_departure_profile.csv
  demand/warmup_ei_ie_departure_profile.csv
      minute, share over the full window (zero-share minutes kept).
  audit/demand_build_manifest.txt
      Counts at every filter stage, the Halbert reproduction gate,
      affine fit residuals, exact leg counts per category and window
      (the data-driven agent counts), share-sum checks.
  audit/zone_mapping_audit.csv
      One row per 406..599 zone and per external zone seen: leg-end
      counts, median lon/lat, assigned centroid zone for the
      dropped-internal zones. External rows no longer name a single
      crossing, because there isn't one any more.
  demand/ei_ie_pseudo_zones.csv
      The pseudo-zone table the coordinator appends to input_zone.csv.
  audit/ei_ie_gateway_candidates.csv, ei_ie_gateway_loads.csv,
  ei_ie_external_zone_tiers.csv
      Every candidate stub (used or not), every gateway load with
      its utilization, and tier counts per external zone.

Contract extension for Builder 2 / coordinator (minimal):
  1. Choice sets for EI/IE and for split intrazonal rows are keyed by
     the 4-tuple (from_zone_id, to_zone_id, from_node_id, to_node_id)
     taken from the distribution row; legacy II/warmup/EE rows keep
     the 2-tuple (from_zone_id, to_zone_id) key. Agent generation
     looks up the 4-tuple when a row carries both node ids in the
     EI/IE files, the 2-tuple otherwise (EE rows keep the legacy
     2-tuple union behaviour even though they carry node ids).
  2. Intrazonal: the aggregated (z, z, share) row stays in the
     internal/warmup distribution. To honour real trip ends, Builder 2
     snaps each intrazonal_endpoint_pairs row's from/to lon/lat to the
     nearest eligible network node (outgoing link for the origin end,
     incoming for the destination end), builds paths per snapped node
     pair, and the coordinator replaces the aggregated (z, z) row with
     one row per snapped pair --
     from_zone_id=z, to_zone_id=z, from_node_id, to_node_id,
     share = share_overall summed over sampled pairs snapping to that
     node pair -- in an extended internal distribution whose extra
     node columns the current reader ignores harmlessly. Until that
     split is wired up, a (z, z) choice-set entry unioning paths
     between the snapped endpoints also works with the unmodified
     runner; the endpoint-pair weights are then only approximate
     (uniform path choice), which is why the split is preferred.
  3. EI/IE agent group: guided, internal ID band (sequential after
     internal), counted in satisfaction; suggested runner flags
     --ei-ie-agents N (peak) with warmup EI/IE in the warmup band.
     Exact N values are the manifest leg counts.

Halbert gate: Intraflow outbound autoDriver legs with departure
1020-1079 and both zones in 1..405 must equal --halbert-gate
(default 276757) or the build fails before writing distributions.

Stdlib only. The trip tables are streamed twice (pass 1: zone
coordinate reservoirs + gate; pass 2: leg classification and counts);
nothing loads a whole table into memory.

Usage:
  python build_demand_distributions.py ^
      --trips-dir "D:\\Key Bridge Code\\Proposed system all" ^
      --nodes baltimore_base_input_files\\input_node.csv ^
      --crossings ee_crossings_entry_exit.csv ^
      --ee-pairs ee_od_pairs_directed.csv --ee-directed ^
      --out-root baltimore_files
"""

import argparse
import csv
import math
import os
import random
import statistics
import sys
import time
from collections import Counter, defaultdict

import ei_ie_gateways

TRIP_FILES = ("IntraflowTrips.csv", "InflowTrips.csv", "OutflowTrips.csv")
TRIP_COLUMNS = ("origin", "originX", "originY", "destination",
                "destinationX", "destinationY", "mode", "departure_time",
                "departure_time_return")
WARMUP = (960, 1019)
PEAK = (1020, 1079)
SHARE_TOL = 1e-9
NA_VALUES = ("", "na", "n/a", "nan", "none", "null")


def _clean(v):
    return (v or "").strip()


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _i(v):
    # Fast path for plain integer strings (the overwhelmingly common
    # zone-id shape). The magnitude guard keeps it identical to the
    # float route: int(float(s)) is exact only below 2**53, so larger
    # values fall through to the original code.
    try:
        n = int(v)
    except (TypeError, ValueError):
        pass
    else:
        if -9007199254740992 < n < 9007199254740992:
            return n
    x = _f(v)
    return None if x is None else int(x)


def _dist_km(lon1, lat1, lon2, lat2):
    """Equirectangular distance in km (fine at Baltimore scale)."""
    kx = 111.32 * math.cos(math.radians((lat1 + lat2) / 2.0))
    return math.hypot((lon1 - lon2) * kx, (lat1 - lat2) * 110.57)


# ----------------------------------------------------------------------
# Network-side inputs: zone centroids and EE crossings
# ----------------------------------------------------------------------

def read_centroids(node_path):
    """Read input_node.csv. Returns (centroids, node_xy, stats) where
    centroids is {zone_id: (node_id, lon, lat)} for zones 1..405 (the
    node rows carrying a zone_id; if a zone has several, coords are
    averaged and the smallest node id is kept as the centroid node),
    and node_xy is {node_id: (lon, lat)} for every node."""
    node_xy = {}
    zone_nodes = defaultdict(list)
    n_rows = 0
    with open(node_path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        lon_key = "lon" if "lon" in fields else "x_coord"
        lat_key = "lat" if "lat" in fields else "y_coord"
        for row in reader:
            n_rows += 1
            nid = _i(row.get("node_id"))
            lon = _f(row.get(lon_key))
            lat = _f(row.get(lat_key))
            if nid is None or lon is None or lat is None:
                continue
            node_xy[nid] = (lon, lat)
            zid = _i(row.get("zone_id"))
            if zid is not None and 1 <= zid <= 405:
                zone_nodes[zid].append((nid, lon, lat))
    centroids = {}
    multi = 0
    for zid, nodes in zone_nodes.items():
        if len(nodes) > 1:
            multi += 1
        lon = sum(n[1] for n in nodes) / len(nodes)
        lat = sum(n[2] for n in nodes) / len(nodes)
        centroids[zid] = (min(n[0] for n in nodes), lon, lat)
    stats = {"node_rows": n_rows, "nodes_with_coords": len(node_xy),
             "centroid_zones": len(centroids),
             "zones_with_multiple_centroid_nodes": multi}
    return centroids, node_xy, stats


def read_crossings(crossings_path, node_xy):
    """Read ee_crossings_entry_exit.csv (find_ee_counterparts.py output).
    Returns a list of dicts with crossing, zone, sector, entry_node,
    exit_node and the lon/lat of both nodes. Fails loudly if a crossing
    node has no coordinates in input_node.csv."""
    crossings = []
    with open(crossings_path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            cid = _clean(row.get("crossing"))
            zone = _i(row.get("zone"))
            entry = _i(row.get("entry_node"))
            exit_ = _i(row.get("exit_node"))
            if not cid or zone is None or entry is None or exit_ is None:
                raise ValueError("bad crossing row in %s: %r"
                                 % (crossings_path, row))
            for label, nid in (("entry", entry), ("exit", exit_)):
                if nid not in node_xy:
                    raise ValueError(
                        "crossing %s %s node %d not in input_node.csv"
                        % (cid, label, nid))
            crossings.append({
                "crossing": cid, "zone": zone,
                "sector": _clean(row.get("sector")),
                "entry_node": entry, "exit_node": exit_,
                "entry_xy": node_xy[entry], "exit_xy": node_xy[exit_],
            })
    if not crossings:
        raise ValueError("no crossings read from %s" % crossings_path)
    return crossings


def read_ee_pairs(pairs_path):
    """Read an EE pairs CSV. Accepts both the crossing-level columns
    (from_zone, to_zone, from_node, to_node) and the distribution-style
    columns (from_zone_id, ...). Returns [(from_zone, to_zone,
    from_node, to_node), ...] in file order."""
    pairs = []
    with open(pairs_path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            fz = _i(row.get("from_zone"))
            if fz is None:
                fz = _i(row.get("from_zone_id"))
            tz = _i(row.get("to_zone"))
            if tz is None:
                tz = _i(row.get("to_zone_id"))
            fn = _i(row.get("from_node"))
            if fn is None:
                fn = _i(row.get("from_node_id"))
            tn = _i(row.get("to_node"))
            if tn is None:
                tn = _i(row.get("to_node_id"))
            if None in (fz, tz, fn, tn):
                raise ValueError("bad EE pair row in %s: %r"
                                 % (pairs_path, row))
            pairs.append((fz, tz, fn, tn))
    if not pairs:
        raise ValueError("no EE pairs read from %s" % pairs_path)
    return pairs


# ----------------------------------------------------------------------
# Affine transform trip-XY -> lon/lat
# ----------------------------------------------------------------------

def _solve3(a, b):
    """Solve a 3x3 linear system by Gaussian elimination."""
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            raise ValueError("singular matrix in affine fit")
        m[col], m[piv] = m[piv], m[col]
        for r in range(3):
            if r != col:
                factor = m[r][col] / m[col][col]
                for c in range(col, 4):
                    m[r][c] -= factor * m[col][c]
    return [m[i][3] / m[i][i] for i in range(3)]


class Affine:
    """lon = a*X + b*Y + c ; lat = d*X + e*Y + f (X/Y in trip meters)."""

    def __init__(self, lon_coef, lat_coef):
        self.a, self.b, self.c = lon_coef
        self.d, self.e, self.f = lat_coef

    def apply(self, x, y):
        return (self.a * x + self.b * y + self.c,
                self.d * x + self.e * y + self.f)


def _fit_once(points):
    """Least-squares affine from [(x, y, lon, lat), ...]. Coordinates
    are centred/scaled before forming normal equations so the meter
    grid (X ~ 400k) does not wreck conditioning."""
    n = len(points)
    x0 = sum(p[0] for p in points) / n
    y0 = sum(p[1] for p in points) / n
    scale = 10000.0
    # Normal equations for [u, v, 1] with u=(x-x0)/scale, v=(y-y0)/scale.
    ata = [[0.0] * 3 for _ in range(3)]
    at_lon = [0.0] * 3
    at_lat = [0.0] * 3
    for x, y, lon, lat in points:
        basis = ((x - x0) / scale, (y - y0) / scale, 1.0)
        for i in range(3):
            for j in range(3):
                ata[i][j] += basis[i] * basis[j]
            at_lon[i] += basis[i] * lon
            at_lat[i] += basis[i] * lat
    pu = _solve3(ata, at_lon)
    pv = _solve3(ata, at_lat)
    # Back-substitute to raw X/Y coefficients.
    lon_coef = (pu[0] / scale, pu[1] / scale,
                pu[2] - pu[0] * x0 / scale - pu[1] * y0 / scale)
    lat_coef = (pv[0] / scale, pv[1] / scale,
                pv[2] - pv[0] * x0 / scale - pv[1] * y0 / scale)
    return Affine(lon_coef, lat_coef)


def fit_affine(zone_median_xy, centroids, max_rms_km=5.0):
    """Fit the affine from per-zone median trip-end coords (zones
    1..405) to centroid lon/lat. One trimming refit drops zones whose
    residual exceeds max(3*RMS, 1 km) -- median trip ends need not sit
    on the centroid, so km-scale residuals are expected; the gate is
    only against a broken transform (wrong units, swapped axes).
    Returns (affine, stats dict). Raises if RMS > max_rms_km."""
    points = []
    zones = []
    for zid in sorted(zone_median_xy):
        if zid in centroids and 1 <= zid <= 405:
            x, y = zone_median_xy[zid]
            _, lon, lat = centroids[zid]
            points.append((x, y, lon, lat))
            zones.append(zid)
    if len(points) < 10:
        raise ValueError("only %d zones with both median trip coords "
                         "and a centroid; cannot fit affine" % len(points))
    affine = _fit_once(points)
    residuals = []
    for (x, y, lon, lat) in points:
        plon, plat = affine.apply(x, y)
        residuals.append(_dist_km(plon, plat, lon, lat))
    rms = math.sqrt(sum(r * r for r in residuals) / len(residuals))
    # Trim gross outliers and refit once, if that leaves enough zones.
    cut = max(3.0 * rms, 1.0)
    kept = [(p, z) for p, z, r in zip(points, zones, residuals) if r <= cut]
    trimmed = [z for z, r in zip(zones, residuals) if r > cut]
    if trimmed and len(kept) >= 10:
        affine = _fit_once([p for p, _ in kept])
        points = [p for p, _ in kept]
        zones = [z for _, z in kept]
        residuals = []
        for (x, y, lon, lat) in points:
            plon, plat = affine.apply(x, y)
            residuals.append(_dist_km(plon, plat, lon, lat))
        rms = math.sqrt(sum(r * r for r in residuals) / len(residuals))
    else:
        trimmed = []
    ordered = sorted(residuals)
    stats = {
        "zones_used": len(points),
        "zones_trimmed": trimmed,
        "rms_km": rms,
        "median_km": statistics.median(residuals),
        "p95_km": ordered[min(len(ordered) - 1,
                               int(0.95 * len(ordered)))],
        "max_km": max(residuals),
        "lon_coef": (affine.a, affine.b, affine.c),
        "lat_coef": (affine.d, affine.e, affine.f),
    }
    if rms > max_rms_km:
        raise ValueError(
            "affine fit RMS residual %.3f km exceeds limit %.3f km; "
            "trip-end coords and node lon/lat do not line up -- check "
            "units/axes before trusting any coordinate mapping"
            % (rms, max_rms_km))
    return affine, stats


# ----------------------------------------------------------------------
# Trip-table streaming
# ----------------------------------------------------------------------

def _open_trip_table(path):
    """Open a trip CSV, validate the header, return (fh, reader, index)
    where index maps column name to position. csv.reader + indices is
    much faster than DictReader over 12.7M rows."""
    fh = open(path, newline="", encoding="utf-8-sig", errors="replace")
    reader = csv.reader(fh)
    try:
        header = next(reader)
    except StopIteration:
        fh.close()
        raise ValueError("empty trip table: %s" % path)
    index = {name.strip(): i for i, name in enumerate(header)}
    missing = [c for c in TRIP_COLUMNS if c not in index]
    if missing:
        fh.close()
        raise ValueError("%s is missing column(s) %s; header is %s"
                         % (path, missing, header))
    return fh, reader, index


def _window_of(dep):
    if dep is None:
        return None
    if PEAK[0] <= dep <= PEAK[1]:
        return "peak"
    if WARMUP[0] <= dep <= WARMUP[1]:
        return "warmup"
    return "outside"


_LEG_STAT_KEYS = {(leg, win): "%s_%s" % (leg, win)
                  for leg in ("outbound", "return")
                  for win in ("peak", "warmup", "outside")}


class Reservoir:
    """Deterministic reservoir sample (per-zone RNG seeded by zone)."""

    def __init__(self, cap, seed):
        self.cap = cap
        self.rng = random.Random(seed)
        self.items = []
        self.seen = 0

    def add(self, item):
        self.seen += 1
        if len(self.items) < self.cap:
            self.items.append(item)
        else:
            j = self.rng.randint(1, self.seen)
            if j <= self.cap:
                self.items[j - 1] = item


def pass1_collect(trips_dir, reservoir_cap=400):
    """First streaming pass over the three tables.

    Collects, for autoDriver outbound trip ends (all departure times,
    so zone medians are stable): a reservoir of (X, Y) per zone.
    Also counts rows/modes and the Halbert gate population.
    Returns (reservoirs, stats) with stats per file."""
    reservoirs = {}
    stats = {}
    for name in TRIP_FILES:
        path = os.path.join(trips_dir, name)
        if not os.path.isfile(path):
            raise FileNotFoundError("trip table not found: %s" % path)
        st = {"rows": 0, "auto_driver": 0, "other_mode": 0,
              "bad_zone_or_dep": 0, "halbert_gate": 0,
              "ends_bad_coords": 0}
        fh, reader, idx = _open_trip_table(path)
        i_oz, i_ox, i_oy = idx["origin"], idx["originX"], idx["originY"]
        i_dz = idx["destination"]
        i_dx, i_dy = idx["destinationX"], idx["destinationY"]
        i_mode, i_dep = idx["mode"], idx["departure_time"]
        with fh:
            for row in reader:
                st["rows"] += 1
                if row[i_mode] != "autoDriver" and \
                        _clean(row[i_mode]) != "autoDriver":
                    st["other_mode"] += 1
                    continue
                st["auto_driver"] += 1
                oz = _i(row[i_oz])
                dz = _i(row[i_dz])
                dep = _f(row[i_dep])
                if oz is None or dz is None or dep is None:
                    st["bad_zone_or_dep"] += 1
                    continue
                if (name == "IntraflowTrips.csv"
                        and PEAK[0] <= dep <= PEAK[1]
                        and 1 <= oz <= 405 and 1 <= dz <= 405):
                    st["halbert_gate"] += 1
                for zone, xs, ys in ((oz, row[i_ox], row[i_oy]),
                                     (dz, row[i_dx], row[i_dy])):
                    x = _f(xs)
                    y = _f(ys)
                    if x is None or y is None:
                        st["ends_bad_coords"] += 1
                        continue
                    res = reservoirs.get(zone)
                    if res is None:
                        res = Reservoir(reservoir_cap, 1000003 + zone)
                        reservoirs[zone] = res
                    res.add((x, y))
        stats[name] = st
    return reservoirs, stats


def zone_medians(reservoirs):
    """{zone: (median X, median Y)} from the reservoirs."""
    medians = {}
    for zone, res in reservoirs.items():
        if res.items:
            medians[zone] = (statistics.median(p[0] for p in res.items),
                             statistics.median(p[1] for p in res.items))
    return medians


def build_zone_assignments(medians, affine, centroids, crossings=None):
    """One centroid assignment per dropped-internal zone (406..599),
    and the median coordinates of every external zone (>= 600) seen
    in pass 1.

    External zones don't get an assignment here any more. Their legs
    are placed one leg at a time from real trip-end coordinates by
    ei_ie_gateways.py; the median survives only as the fallback for
    a leg whose own external coordinates are missing, and for the
    zone audit file. The crossings argument stays in the signature
    so older callers don't break, but nothing reads it: EE crossings
    are EE's business.
    """
    dropped = {}
    external = {}
    centroid_list = [(zid, node, lon, lat)
                     for zid, (node, lon, lat) in sorted(centroids.items())]
    for zone in sorted(medians):
        x, y = medians[zone]
        lon, lat = affine.apply(x, y)
        if 406 <= zone <= 599:
            best = min(centroid_list,
                       key=lambda c: _dist_km(lon, lat, c[2], c[3]))
            dropped[zone] = (best[0], best[1],
                             _dist_km(lon, lat, best[2], best[3]),
                             (lon, lat))
        elif zone >= 600:
            external[zone] = {"median_lonlat": (lon, lat)}
    return dropped, external


# ----------------------------------------------------------------------
# Pass 2: leg classification and counting
# ----------------------------------------------------------------------

_ENDPOINT_CATEGORY_CODES = {"internal": 1, "warmup": 2, "ei_ie": 3,
                            "ei_ie_warmup": 4}


def _endpoint_seed(key):
    """Deterministic per-pair reservoir seed (hash() is salted)."""
    seed = 900001 + _ENDPOINT_CATEGORY_CODES[key[0]]
    for value in key[1:]:
        seed = (seed * 1000003 + value) & 0xFFFFFFFFFFFFFFFF
    return seed


class DemandCounts:
    """All pass-2 counters. OD counters hold exact leg counts; shares
    are derived at write time."""

    def __init__(self, intrazonal_cap, endpoint_sample_cap=20):
        self.internal_peak = Counter()       # (oz, dz) mapped, II peak
        self.internal_warmup = Counter()     # (oz, dz) mapped, II warmup
        self.ei_ie_peak = Counter()          # (direction, fz, tz, fn, tn)
        self.ei_ie_warmup = Counter()
        # EI/IE legs wait here until pass 2 ends, because
        # capacity-aware gateway assignment has to see a whole
        # window's demand before it can spill anything. About 335k
        # legs at full demand, so holding them costs little.
        self.ei_ie_legs = []
        self.ei_ie_gateway_result = None
        self.dep_internal = Counter()        # minute -> legs
        self.dep_warmup = Counter()
        self.dep_ei_ie = Counter()
        self.dep_warmup_ei_ie = Counter()
        # classification matrix: (window, kind, leg_type) -> legs
        self.matrix = Counter()
        self.intrazonal_legs = Counter()     # (window, zone) -> legs
        self.intrazonal_bad_coords = 0
        self.intrazonal_reservoirs = {}      # (window, zone) -> Reservoir
        self.intrazonal_cap = intrazonal_cap
        self.endpoint_cap = endpoint_sample_cap
        # (category, from_zone, to_zone[, from_node, to_node]) ->
        # [sampleable legs seen, sampled coord tuples, prng state].
        # The state stays None until a pair exceeds the cap, so the
        # many small pairs carry no RNG state at all.
        self.endpoint_reservoirs = {}
        self.endpoint_missing_coords = Counter()  # category -> legs
        # audit leg-end counts per original zone needing mapping
        self.zone_ends = defaultdict(Counter)  # zone -> Counter(window)
        self.fallback_mappings = 0
        self.skipped_bad_zone = 0
        self.per_file = {}

    def add_intrazonal_pair(self, window, zone, pair):
        key = (window, zone)
        res = self.intrazonal_reservoirs.get(key)
        if res is None:
            seed = 700001 + zone + (0 if window == "peak" else 500000)
            res = Reservoir(self.intrazonal_cap, seed)
            self.intrazonal_reservoirs[key] = res
        res.add(pair)

    def add_endpoint_sample(self, key, item):
        entry = self.endpoint_reservoirs.get(key)
        if entry is None:
            entry = [0, [], None]
            self.endpoint_reservoirs[key] = entry
        entry[0] += 1
        items = entry[1]
        if len(items) < self.endpoint_cap:
            items.append(item)
            return
        if entry[2] is None:
            entry[2] = _endpoint_seed(key)
        # SplitMix64 step. A random.Random per pair would cost ~3 KB
        # of state each; one int is plenty for reservoir draws.
        entry[2] = (entry[2] + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = entry[2]
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        j = (z ^ (z >> 31)) % entry[0] + 1
        if j <= self.endpoint_cap:
            items[j - 1] = item


def _classify_leg(counts, window, leg_type, oz, dz, o_xy, d_xy,
                  centroids, dropped, external, affine, crossings):
    """Classify one leg and add it to the counters. o_xy/d_xy are raw
    trip-grid coords or None. Returns the kind (II/EI/IE/EE) or None
    if the leg was skipped for a bad zone."""
    def end_type(z):
        if 1 <= z <= 599:
            return "internal"
        if z >= 600:
            return "external"
        return None

    ot, dt = end_type(oz), end_type(dz)
    if ot is None or dt is None:
        counts.skipped_bad_zone += 1
        return None, False
    kind = {("internal", "internal"): "II",
            ("external", "internal"): "EI",
            ("internal", "external"): "IE",
            ("external", "external"): "EE"}[(ot, dt)]
    counts.matrix[(window, kind, leg_type)] += 1
    if window == "outside":
        return kind, False

    for zone in (oz, dz):
        if zone >= 406:
            counts.zone_ends[zone][window] += 1

    def mapped_internal(zone, xy):
        if 1 <= zone <= 405:
            return zone
        got = dropped.get(zone)
        if got is not None:
            return got[0]
        # Zone never seen with good coords in pass 1 (should not
        # happen for return legs, whose zones appear outbound too).
        # Fall back to this leg's own coordinates.
        counts.fallback_mappings += 1
        if xy is None:
            return None
        lon, lat = affine.apply(*xy)
        return min(centroids,
                   key=lambda z: _dist_km(lon, lat,
                                          centroids[z][1],
                                          centroids[z][2]))

    if kind == "II":
        moz = mapped_internal(oz, o_xy)
        mdz = mapped_internal(dz, d_xy)
        if moz is None or mdz is None:
            counts.skipped_bad_zone += 1
            return kind, False
        if window == "peak":
            counts.internal_peak[(moz, mdz)] += 1
        else:
            counts.internal_warmup[(moz, mdz)] += 1
        if moz == mdz:
            counts.intrazonal_legs[(window, moz)] += 1
            if o_xy is not None and d_xy is not None:
                counts.add_intrazonal_pair(
                    window, moz,
                    (affine.apply(*o_xy), affine.apply(*d_xy)))
            else:
                counts.intrazonal_bad_coords += 1
        else:
            category = "internal" if window == "peak" else "warmup"
            if o_xy is not None and d_xy is not None:
                flon, flat = affine.apply(*o_xy)
                tlon, tlat = affine.apply(*d_xy)
                counts.add_endpoint_sample(
                    (category, moz, mdz), (flon, flat, tlon, tlat))
            else:
                counts.endpoint_missing_coords[category] += 1
    elif kind in ("EI", "IE"):
        if kind == "EI":
            external_zone, ext_xy = oz, o_xy
            internal_zone = mapped_internal(dz, d_xy)
            internal_raw = d_xy
        else:
            external_zone, ext_xy = dz, d_xy
            internal_zone = mapped_internal(oz, o_xy)
            internal_raw = o_xy
        if internal_zone is None:
            counts.skipped_bad_zone += 1
            return kind, False
        if ext_xy is not None:
            external_xy = affine.apply(*ext_xy)
            source = "leg"
        elif external_zone in external:
            # The leg's own external coordinates are missing. The
            # zone median is a worse location, but it's a location,
            # and the gateway log counts every leg placed this way.
            external_xy = external[external_zone]["median_lonlat"]
            source = "zone_median"
            counts.fallback_mappings += 1
        else:
            external_xy = None
            source = "missing"
        counts.ei_ie_legs.append({
            "window": window, "direction": kind,
            "external_zone": external_zone,
            "internal_zone": internal_zone,
            "external_xy": external_xy,
            "external_xy_source": source,
            "internal_xy": (affine.apply(*internal_raw)
                            if internal_raw is not None else None),
        })
    # EE legs in the data are counted in the matrix/manifest only; the
    # EE distribution itself is the carried-over uniform crossing
    # construction (see module docstring).
    return kind, kind != "EE"


def pass2_count(trips_dir, centroids, dropped, external, affine,
                crossings, intrazonal_cap=100, endpoint_sample_cap=20):
    """Second streaming pass: emit outbound + return legs, classify,
    count. Departure profiles count the same legs as their OD
    distribution (minute = floor of departure)."""
    counts = DemandCounts(intrazonal_cap, endpoint_sample_cap)
    for name in TRIP_FILES:
        path = os.path.join(trips_dir, name)
        st = {"rows": 0, "auto_driver": 0, "outbound_peak": 0,
              "outbound_warmup": 0, "outbound_outside": 0,
              "return_present": 0, "return_na": 0, "return_peak": 0,
              "return_warmup": 0, "return_outside": 0,
              "bad_zone_or_dep": 0}
        fh, reader, idx = _open_trip_table(path)
        i_oz, i_ox, i_oy = idx["origin"], idx["originX"], idx["originY"]
        i_dz = idx["destination"]
        i_dx, i_dy = idx["destinationX"], idx["destinationY"]
        i_mode = idx["mode"]
        i_dep, i_ret = idx["departure_time"], idx["departure_time_return"]
        with fh:
            for row in reader:
                st["rows"] += 1
                if row[i_mode] != "autoDriver" and \
                        _clean(row[i_mode]) != "autoDriver":
                    continue
                st["auto_driver"] += 1
                oz = _i(row[i_oz])
                dz = _i(row[i_dz])
                dep = _f(row[i_dep])
                if oz is None or dz is None or dep is None:
                    st["bad_zone_or_dep"] += 1
                    continue
                # Coordinates are parsed lazily below, only when a
                # leg falls in-window: _classify_leg never reads them
                # for outside legs, and bad-coord counting happens
                # inside classification, so deferring the parse
                # changes no counter or sample.
                legs = [("outbound", dep, oz, dz)]
                ret_raw = _clean(row[i_ret]).lower()
                if ret_raw in NA_VALUES:
                    st["return_na"] += 1
                else:
                    ret = _f(ret_raw)
                    if ret is None:
                        st["return_na"] += 1
                    else:
                        st["return_present"] += 1
                        legs.append(("return", ret, dz, oz))
                o_xy = d_xy = None
                coords_parsed = False
                for leg_type, when, loz, ldz in legs:
                    window = _window_of(when)
                    st[_LEG_STAT_KEYS[(leg_type, window)]] += 1
                    if window != "outside" and not coords_parsed:
                        ox, oy = _f(row[i_ox]), _f(row[i_oy])
                        dx, dy = _f(row[i_dx]), _f(row[i_dy])
                        o_xy = (ox, oy) if None not in (ox, oy) else None
                        d_xy = (dx, dy) if None not in (dx, dy) else None
                        coords_parsed = True
                    if leg_type == "outbound":
                        lo_xy, ld_xy = o_xy, d_xy
                    else:
                        lo_xy, ld_xy = d_xy, o_xy
                    kind, counted = _classify_leg(
                        counts, window, leg_type, loz, ldz, lo_xy, ld_xy,
                        centroids, dropped, external, affine, crossings)
                    if window == "outside" or not counted:
                        continue
                    minute = int(when)
                    if kind == "II":
                        if window == "peak":
                            counts.dep_internal[minute] += 1
                        else:
                            counts.dep_warmup[minute] += 1
                    elif kind in ("EI", "IE"):
                        if window == "peak":
                            counts.dep_ei_ie[minute] += 1
                        else:
                            counts.dep_warmup_ei_ie[minute] += 1
        counts.per_file[name] = st
    return counts


def place_ei_ie_legs(counts, centroids, node_xy, link_path,
                     existing_zone_ids, gateway_options=None):
    """Run the three-tier gateway assignment over the collected
    EI/IE legs, then fill the distribution counters and endpoint
    samples from the placed legs.

    Distribution rows are (direction, from_zone, to_zone, from_node,
    to_node) as before, but the external zone is now a pseudo zone
    and the external node is the gateway node itself (tiers 2/3) or
    a representative snapped node (tier 1). Endpoint samples keep
    the existing reservoir and cap per zone pair. Gateway rows
    sample the internal end only; tier-1 rows sample both ends, so
    the choice-set builder can snap and cluster the external end
    exactly the way it handles an internal trip end.
    """
    options = dict(gateway_options or {})
    result = ei_ie_gateways.assign_external_legs(
        counts.ei_ie_legs, node_xy, centroids, link_path,
        existing_zone_ids=existing_zone_ids,
        log=lambda msg: print("[demand] %s" % msg, flush=True),
        **options)
    counts.ei_ie_gateway_result = result
    for leg in counts.ei_ie_legs:
        pseudo = leg["pseudo_zone"]
        internal = leg["internal_zone"]
        centroid_node = centroids[internal][0]
        if leg["tier"] == 1:
            external_node = result["representatives"][
                (pseudo, leg["direction"])]
        else:
            external_node = leg["gateway_node"]
        if leg["direction"] == "EI":
            row = ("EI", pseudo, internal, external_node, centroid_node)
        else:
            row = ("IE", internal, pseudo, centroid_node, external_node)
        counter = (counts.ei_ie_peak if leg["window"] == "peak"
                   else counts.ei_ie_warmup)
        counter[row] += 1
        category = ("ei_ie" if leg["window"] == "peak"
                    else "ei_ie_warmup")
        if leg["internal_xy"] is None:
            # In the distribution, not in the samples. The sample
            # weights for the zone pair still sum to its exact leg
            # count, which is how the writer has always handled
            # missing coordinates.
            counts.endpoint_missing_coords[category] += 1
            continue
        ilon, ilat = leg["internal_xy"]
        if leg["tier"] == 1:
            # The screened street node's coordinates, not the raw
            # trip end: the choice-set builder snaps independently,
            # and raw coordinates could let it rediscover the stub
            # or cul-de-sac the screening just rejected.
            elon, elat = leg["snapped_xy"]
            item = ((elon, elat, ilon, ilat)
                    if leg["direction"] == "EI"
                    else (ilon, ilat, elon, elat))
        else:
            item = ((None, None, ilon, ilat)
                    if leg["direction"] == "EI"
                    else (ilon, ilat, None, None))
        counts.add_endpoint_sample((category,) + row[1:], item)
    # The counters have to account for every collected leg. Shares
    # renormalize later only where they always have (zero-path zone
    # pairs at agent generation), never here.
    placed = (sum(counts.ei_ie_peak.values())
              + sum(counts.ei_ie_warmup.values()))
    if placed != len(counts.ei_ie_legs):
        raise AssertionError(
            "EI/IE distribution counters hold %d legs, but %d were "
            "collected" % (placed, len(counts.ei_ie_legs)))
    return result


def read_existing_zone_ids(zone_path):
    """Zone ids in one CSV's zone_id column, if the file is there."""
    if not zone_path or not os.path.isfile(zone_path):
        return []
    ids = []
    with open(zone_path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            zid = _i(row.get("zone_id"))
            if zid is not None:
                ids.append(zid)
    return ids


# ----------------------------------------------------------------------
# Writers (shares asserted to sum to 1)
# ----------------------------------------------------------------------

def _write_csv(path, header, rows, lineterminator="\r\n"):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator=lineterminator)
        w.writerow(header)
        w.writerows(rows)


def _check_shares(label, shares):
    total = sum(shares)
    if abs(total - 1.0) > SHARE_TOL:
        raise ValueError("%s shares sum to %.15g, not 1.0" % (label, total))
    return total


def write_od_distribution(counter, path, lineterminator="\r\n"):
    """from_zone_id, to_zone_id, share (intrazonal rows included)."""
    total = sum(counter.values())
    if total == 0:
        raise ValueError("no legs for %s; refusing to write an empty "
                         "distribution" % path)
    rows = []
    shares = []
    for (oz, dz) in sorted(counter):
        share = counter[(oz, dz)] / total
        shares.append(share)
        rows.append([oz, dz, repr(share)])
    _check_shares(path, shares)
    _write_csv(path, ["from_zone_id", "to_zone_id", "share"], rows,
               lineterminator)
    return {"legs": total, "rows": len(rows), "share_sum": sum(shares)}


def write_ei_ie_distribution(counter, path, lineterminator="\r\n",
                             allow_empty=False):
    """from_zone_id, to_zone_id, from_node_id, to_node_id, direction,
    share. Sorted by direction then zones/nodes."""
    total = sum(counter.values())
    if total == 0:
        if not allow_empty:
            raise ValueError("no EI/IE legs for %s" % path)
        _write_csv(path, ["from_zone_id", "to_zone_id", "from_node_id",
                          "to_node_id", "direction", "share"], [],
                   lineterminator)
        return {"legs": 0, "rows": 0, "share_sum": 0.0}
    rows = []
    shares = []
    for key in sorted(counter):
        direction, fz, tz, fn, tn = key
        share = counter[key] / total
        shares.append(share)
        rows.append([fz, tz, fn, tn, direction, repr(share)])
    _check_shares(path, shares)
    _write_csv(path, ["from_zone_id", "to_zone_id", "from_node_id",
                      "to_node_id", "direction", "share"], rows,
               lineterminator)
    return {"legs": total, "rows": len(rows), "share_sum": sum(shares)}


def write_ee_distribution(pairs, directed, path, lineterminator="\r\n"):
    """Carried-over EE construction: uniform share over directed
    crossing pairs. directed=True uses the pairs as given (already
    entry->exit); directed=False expands each undirected pair into
    both directions, as build_od_distributions.py does."""
    rows_pairs = list(pairs)
    if not directed:
        rows_pairs = []
        for (fz, tz, fn, tn) in pairs:
            rows_pairs.append((fz, tz, fn, tn))
            rows_pairs.append((tz, fz, tn, fn))
    share = 1.0 / len(rows_pairs)
    shares = [share] * len(rows_pairs)
    _check_shares(path, shares)
    rows = [[fz, tz, fn, tn, repr(share)]
            for (fz, tz, fn, tn) in sorted(rows_pairs)]
    _write_csv(path, ["from_zone_id", "to_zone_id", "from_node_id",
                      "to_node_id", "share"], rows, lineterminator)
    return {"pairs_in": len(pairs), "rows": len(rows),
            "share_each": share, "share_sum": sum(shares)}


def write_departure_profile(counter, window, path,
                            lineterminator="\r\n", allow_empty=False):
    """minute, share over the full window, zero-share minutes kept."""
    total = sum(counter.values())
    if total == 0 and not allow_empty:
        raise ValueError("no departures for %s" % path)
    rows = []
    shares = []
    for minute in range(window[0], window[1] + 1):
        share = counter.get(minute, 0) / total if total else 0.0
        shares.append(share)
        rows.append([minute, repr(share)])
    if total:
        _check_shares(path, shares)
    _write_csv(path, ["minute", "share"], rows, lineterminator)
    return {"legs": total, "rows": len(rows), "share_sum": sum(shares)}


def write_intrazonal_pairs(counts, path, lineterminator="\r\n"):
    """Sampled real trip-end pairs for intrazonal legs. share_overall
    is relative to the window's II distribution total, so the
    coordinator can split the aggregated (z, z) row by snapped node
    pair and the pieces sum back to the aggregated share (up to the
    bad-coords legs, which are counted in the manifest)."""
    totals = {"peak": sum(counts.internal_peak.values()),
              "warmup": sum(counts.internal_warmup.values())}
    rows = []
    for (window, zone) in sorted(counts.intrazonal_reservoirs):
        res = counts.intrazonal_reservoirs[(window, zone)]
        zone_legs = counts.intrazonal_legs[(window, zone)]
        sampled = len(res.items)
        if not sampled:
            continue
        represented = zone_legs / sampled
        pairs = sorted(res.items)
        for i, ((flon, flat), (tlon, tlat)) in enumerate(pairs, 1):
            rows.append([
                window, zone, "%d_%d" % (zone, i),
                "%.7f" % flon, "%.7f" % flat,
                "%.7f" % tlon, "%.7f" % tlat,
                zone_legs, sampled, repr(represented),
                repr(1.0 / sampled),
                repr(represented / totals[window]) if totals[window]
                else "0.0",
            ])
    _write_csv(path,
               ["window", "zone_id", "pair_id", "from_lon", "from_lat",
                "to_lon", "to_lat", "zone_leg_count", "sampled_pairs",
                "represented_count", "share_within_zone", "share_overall"],
               rows, lineterminator)
    return {"rows": len(rows)}


def write_endpoint_samples(counts, path, lineterminator="\r\n"):
    """Sampled real trip-end coords for interzonal II and EI/IE legs
    (see module docstring). Pair leg counts come from the distribution
    counters, so the weights of a pair sum to its exact leg count even
    when some of its legs had missing coords and could not be
    sampled. A pair whose legs all lack coords emits no rows."""
    ei_legs = {}
    for counter, category in ((counts.ei_ie_peak, "ei_ie"),
                              (counts.ei_ie_warmup, "ei_ie_warmup")):
        for (_direction, fz, tz, fn, tn), legs in counter.items():
            key = (category, fz, tz, fn, tn)
            ei_legs[key] = ei_legs.get(key, 0) + legs
    order = {"internal": 0, "warmup": 1, "ei_ie": 2, "ei_ie_warmup": 3}
    pairs = Counter()
    n_rows = 0
    # Streamed: on real data this file has over a million rows, and
    # building them as a list first would dwarf the reservoirs.
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator=lineterminator)
        w.writerow(["category", "from_zone_id", "to_zone_id",
                    "from_node_id", "to_node_id", "from_lon", "from_lat",
                    "to_lon", "to_lat", "weight"])
        for key in sorted(counts.endpoint_reservoirs,
                          key=lambda k: (order[k[0]], k[1:])):
            items = counts.endpoint_reservoirs[key][1]
            if not items:
                continue
            category = key[0]
            pairs[category] += 1
            if category == "internal":
                pair_legs = counts.internal_peak[key[1:]]
            elif category == "warmup":
                pair_legs = counts.internal_warmup[key[1:]]
            else:
                pair_legs = ei_legs[key]
            weight = repr(pair_legs / len(items))
            if len(key) == 3:
                fz, tz = key[1], key[2]
                fn = tn = ""
            else:
                fz, tz, fn, tn = key[1:]
            for flon, flat, tlon, tlat in items:
                w.writerow([
                    category, fz, tz, fn, tn,
                    "" if flon is None else "%.7f" % flon,
                    "" if flat is None else "%.7f" % flat,
                    "" if tlon is None else "%.7f" % tlon,
                    "" if tlat is None else "%.7f" % tlat,
                    weight,
                ])
                n_rows += 1
    missing = {category: counts.endpoint_missing_coords.get(category, 0)
               for category in order}
    return {"rows": n_rows, "cap": counts.endpoint_cap,
            "pairs": {category: pairs.get(category, 0)
                      for category in order},
            "missing_coords": missing,
            "missing_coords_total": sum(missing.values())}


def write_zone_audit(counts, dropped, external, path,
                     lineterminator="\r\n"):
    """One row per mapped zone: 406..599 -> centroid, >=600 listed
    with their medians (their legs go to many gateways now, so the
    old single-crossing columns stay blank). Leg-end counts are peak/warmup ends
    in classified legs; zones assigned in pass 1 but with no in-window
    ends still appear with zero counts."""
    rows = []
    for zone in sorted(dropped):
        assigned, node, dist, (lon, lat) = dropped[zone]
        ends = counts.zone_ends.get(zone, Counter())
        rows.append([zone, "dropped_internal", ends.get("peak", 0),
                     ends.get("warmup", 0), "%.7f" % lon, "%.7f" % lat,
                     assigned, node, "%.4f" % dist,
                     "", "", "", "", "", ""])
    for zone in sorted(external):
        # No single crossing to name any more. Tier counts and the
        # gateways this zone's legs actually used live in
        # ei_ie_external_zone_tiers.csv and ei_ie_gateway_loads.csv.
        lon, lat = external[zone]["median_lonlat"]
        ends = counts.zone_ends.get(zone, Counter())
        rows.append([zone, "external", ends.get("peak", 0),
                     ends.get("warmup", 0), "%.7f" % lon, "%.7f" % lat,
                     "", "", "", "", "", "", "", "", "", "", ""])
    # The two row shapes differ; pad dropped rows to the full width.
    width = 17
    rows = [r + [""] * (width - len(r)) for r in rows]
    _write_csv(path,
               ["zone_id", "kind", "leg_ends_peak", "leg_ends_warmup",
                "median_lon", "median_lat",
                "assigned_centroid_zone", "assigned_centroid_node",
                "centroid_dist_km",
                "entry_crossing", "entry_crossing_zone", "entry_node",
                "entry_dist_km",
                "exit_crossing", "exit_crossing_zone", "exit_node",
                "exit_dist_km"],
               rows, lineterminator)
    return {"rows": len(rows), "dropped_zones": len(dropped),
            "external_zones": len(external)}


# ----------------------------------------------------------------------
# Top level
# ----------------------------------------------------------------------

def build_demand(trips_dir, node_path, crossings_path, ee_pairs_path,
                 demand_dir, audit_dir, ee_directed=False,
                 halbert_gate=276757, max_affine_rms_km=5.0,
                 reservoir_cap=400, intrazonal_cap=100,
                 endpoint_sample_cap=20, lineterminator="\r\n",
                 link_path=None, zone_path=None, gateway_snap_mi=1.0,
                 gateway_far_mi=25.0, gateway_target_util=0.80,
                 gateway_min_class="tertiary",
                 gateway_min_centroid_mi=0.0, gateway_spill_mi=5.0,
                 gateway_spill_detour_mi=10.0,
                 gateway_spill_candidates=25):
    """Run the full demand build. Writes distributions to demand_dir
    and manifest/audit to audit_dir; returns a summary dict with the
    exact leg counts per category (for the coordinator's agent-count
    flags) and every check result. Raises on gate failure, a broken
    affine fit, missing inputs, or a share-sum failure; in those cases
    no distribution files are written (the manifest is also not
    written -- the exception message carries the numbers)."""
    t0 = time.time()
    if endpoint_sample_cap < 1:
        raise ValueError("endpoint_sample_cap must be at least 1")
    for label, path in (("nodes", node_path),
                        ("crossings", crossings_path),
                        ("ee-pairs", ee_pairs_path)):
        if not os.path.isfile(path):
            raise FileNotFoundError("%s file not found: %s" % (label, path))
    centroids, node_xy, node_stats = read_centroids(node_path)
    if len(centroids) < 10:
        raise ValueError("only %d zone centroids in %s (zone_id column "
                         "missing?)" % (len(centroids), node_path))
    crossings = read_crossings(crossings_path, node_xy)
    ee_pairs = read_ee_pairs(ee_pairs_path)
    # EI/IE gateways come from link topology, so the demand build
    # needs the link file now. It defaults to the one beside the
    # node file, which is where every layout so far has kept it.
    if link_path is None:
        link_path = os.path.join(os.path.dirname(os.path.abspath(node_path)),
                                 "input_link.csv")
    if not os.path.isfile(link_path):
        raise FileNotFoundError(
            "link file not found: %s (EI/IE gateway candidates come "
            "from link topology; pass link_path / --links)" % link_path)
    if zone_path is None:
        zone_path = os.path.join(os.path.dirname(os.path.abspath(node_path)),
                                 "input_zone.csv")

    reservoirs, pass1_stats = pass1_collect(trips_dir, reservoir_cap)
    gate = pass1_stats["IntraflowTrips.csv"]["halbert_gate"]
    if gate != halbert_gate:
        raise ValueError(
            "Halbert gate FAILED: Intraflow outbound autoDriver dep "
            "%d-%d both zones 1..405 = %d, expected %d. The trip "
            "tables or the filter do not match the verified "
            "provenance; not writing distributions."
            % (PEAK[0], PEAK[1], gate, halbert_gate))
    medians = zone_medians(reservoirs)
    affine, affine_stats = fit_affine(medians, centroids,
                                      max_affine_rms_km)
    dropped, external = build_zone_assignments(medians, affine,
                                               centroids, crossings)
    counts = pass2_count(trips_dir, centroids, dropped, external,
                         affine, crossings, intrazonal_cap,
                         endpoint_sample_cap)
    gateway_result = place_ei_ie_legs(
        counts, centroids, node_xy, link_path,
        # Pseudo zones clear every zone id anyone already uses:
        # input_zone, node zone ids (including any above 405),
        # activity locations, EE crossings, and EE pair zones.
        read_existing_zone_ids(zone_path)
        + read_existing_zone_ids(node_path)
        + read_existing_zone_ids(os.path.join(
            os.path.dirname(os.path.abspath(node_path)),
            "input_activity_location.csv"))
        + [c["zone"] for c in crossings]
        + [z for pair in ee_pairs for z in pair[:2]],
        {"snap_mi": gateway_snap_mi, "far_mi": gateway_far_mi,
         "target_util": gateway_target_util,
         "min_class": gateway_min_class,
         "min_centroid_mi": gateway_min_centroid_mi,
         "spill_mi": gateway_spill_mi,
         "spill_detour_mi": gateway_spill_detour_mi,
         "spill_candidates": gateway_spill_candidates})

    os.makedirs(demand_dir, exist_ok=True)
    os.makedirs(audit_dir, exist_ok=True)
    written = {}
    written["internal"] = write_od_distribution(
        counts.internal_peak,
        os.path.join(demand_dir, "internal_od_distribution.csv"),
        lineterminator)
    written["warmup"] = write_od_distribution(
        counts.internal_warmup,
        os.path.join(demand_dir, "warmup_od_distribution.csv"),
        lineterminator)
    written["ei_ie"] = write_ei_ie_distribution(
        counts.ei_ie_peak,
        os.path.join(demand_dir, "ei_ie_od_distribution.csv"),
        lineterminator)
    written["warmup_ei_ie"] = write_ei_ie_distribution(
        counts.ei_ie_warmup,
        os.path.join(demand_dir, "warmup_ei_ie_od_distribution.csv"),
        lineterminator, allow_empty=True)
    written["ee"] = write_ee_distribution(
        ee_pairs, ee_directed,
        os.path.join(demand_dir, "ee_od_distribution.csv"),
        lineterminator)
    written["dep_internal"] = write_departure_profile(
        counts.dep_internal, PEAK,
        os.path.join(demand_dir, "internal_departure_profile.csv"),
        lineterminator)
    written["dep_warmup"] = write_departure_profile(
        counts.dep_warmup, WARMUP,
        os.path.join(demand_dir, "warmup_departure_profile.csv"),
        lineterminator)
    written["dep_ei_ie"] = write_departure_profile(
        counts.dep_ei_ie, PEAK,
        os.path.join(demand_dir, "ei_ie_departure_profile.csv"),
        lineterminator)
    written["dep_warmup_ei_ie"] = write_departure_profile(
        counts.dep_warmup_ei_ie, WARMUP,
        os.path.join(demand_dir, "warmup_ei_ie_departure_profile.csv"),
        lineterminator, allow_empty=True)
    written["intrazonal_pairs"] = write_intrazonal_pairs(
        counts, os.path.join(demand_dir, "intrazonal_endpoint_pairs.csv"),
        lineterminator)
    written["endpoint_samples"] = write_endpoint_samples(
        counts, os.path.join(demand_dir, "endpoint_samples.csv"),
        lineterminator)
    written["zone_audit"] = write_zone_audit(
        counts, dropped, external,
        os.path.join(audit_dir, "zone_mapping_audit.csv"),
        lineterminator)
    written["ei_ie_gateways"] = ei_ie_gateways.write_audit(
        gateway_result, audit_dir, demand_dir, lineterminator)

    def legs(window, kind):
        return sum(v for (w, k, _), v in counts.matrix.items()
                   if w == window and k == kind)

    summary = {
        "halbert_gate": gate,
        "halbert_gate_expected": halbert_gate,
        "affine": affine_stats,
        "node_stats": node_stats,
        "crossings": len(crossings),
        "pass1": pass1_stats,
        "pass2_per_file": counts.per_file,
        "matrix": dict(counts.matrix),
        "legs": {
            "peak_II": legs("peak", "II"),
            "peak_EI": legs("peak", "EI"),
            "peak_IE": legs("peak", "IE"),
            "peak_EI_IE": legs("peak", "EI") + legs("peak", "IE"),
            "peak_EE_data": legs("peak", "EE"),
            "warmup_II": legs("warmup", "II"),
            "warmup_EI": legs("warmup", "EI"),
            "warmup_IE": legs("warmup", "IE"),
            "warmup_EI_IE": legs("warmup", "EI") + legs("warmup", "IE"),
            "warmup_EE_data": legs("warmup", "EE"),
            "peak_intrazonal": sum(
                v for (w, _), v in counts.intrazonal_legs.items()
                if w == "peak"),
            "warmup_intrazonal": sum(
                v for (w, _), v in counts.intrazonal_legs.items()
                if w == "warmup"),
        },
        "intrazonal_bad_coords": counts.intrazonal_bad_coords,
        "endpoint_missing_coords":
            written["endpoint_samples"]["missing_coords_total"],
        "fallback_mappings": counts.fallback_mappings,
        "skipped_bad_zone": counts.skipped_bad_zone,
        "written": written,
        "ei_ie_gateways": gateway_result["stats"],
        "elapsed_s": time.time() - t0,
    }
    # Cross-check: distribution totals must equal the matrix legs.
    for key, dist_key in (("peak_II", "internal"),
                          ("warmup_II", "warmup"),
                          ("peak_EI_IE", "ei_ie"),
                          ("warmup_EI_IE", "warmup_ei_ie")):
        if summary["legs"][key] != written[dist_key]["legs"]:
            raise ValueError("internal count mismatch: %s legs %d vs "
                             "%s distribution %d"
                             % (key, summary["legs"][key], dist_key,
                                written[dist_key]["legs"]))
    manifest_path = os.path.join(audit_dir, "demand_build_manifest.txt")
    with open(manifest_path, "w", newline="", encoding="utf-8") as fh:
        fh.write(_manifest_text(summary, trips_dir, node_path,
                                crossings_path, ee_pairs_path,
                                ee_directed).replace("\n", lineterminator))
    summary["manifest_path"] = manifest_path
    return summary


def _manifest_text(s, trips_dir, node_path, crossings_path, ee_pairs_path,
                   ee_directed):
    lines = []
    add = lines.append
    add("Baltimore demand build manifest")
    add("===============================")
    add("trips_dir: %s" % trips_dir)
    add("nodes: %s" % node_path)
    add("crossings: %s" % crossings_path)
    add("ee_pairs: %s (directed=%s)" % (ee_pairs_path, ee_directed))
    add("elapsed_s: %.1f" % s["elapsed_s"])
    add("")
    add("Halbert reproduction gate")
    add("-------------------------")
    add("Intraflow outbound autoDriver dep %d-%d both zones 1..405: %d "
        "(expected %d) PASS" % (PEAK[0], PEAK[1], s["halbert_gate"],
                                s["halbert_gate_expected"]))
    add("")
    a = s["affine"]
    add("Affine fit trip-XY -> lon/lat (zones 1..405 medians vs centroids)")
    add("------------------------------------------------------------------")
    add("lon = %.12g*X + %.12g*Y + %.12g" % a["lon_coef"])
    add("lat = %.12g*X + %.12g*Y + %.12g" % a["lat_coef"])
    add("zones used: %d, trimmed outliers: %s"
        % (a["zones_used"], a["zones_trimmed"] or "none"))
    add("residual km: RMS %.4f, median %.4f, p95 %.4f, max %.4f"
        % (a["rms_km"], a["median_km"], a["p95_km"], a["max_km"]))
    add("(km-scale residuals are expected: a zone's median trip end is "
        "not its centroid.)")
    add("")
    ns = s["node_stats"]
    add("Network inputs: %d node rows, %d with coords, %d centroid zones, "
        "%d zones with multiple centroid nodes, %d crossings"
        % (ns["node_rows"], ns["nodes_with_coords"], ns["centroid_zones"],
           ns["zones_with_multiple_centroid_nodes"], s["crossings"]))
    add("")
    add("Pass 1 (per file)")
    add("-----------------")
    for name in TRIP_FILES:
        st = s["pass1"][name]
        add("%s: rows %d, autoDriver %d, other mode %d, bad zone/dep %d, "
            "trip ends with bad coords %d"
            % (name, st["rows"], st["auto_driver"], st["other_mode"],
               st["bad_zone_or_dep"], st["ends_bad_coords"]))
    add("")
    add("Pass 2 legs (per file)")
    add("----------------------")
    for name in TRIP_FILES:
        st = s["pass2_per_file"][name]
        add("%s: rows %d, autoDriver %d, bad zone/dep %d" %
            (name, st["rows"], st["auto_driver"], st["bad_zone_or_dep"]))
        add("  outbound peak %d, warmup %d, outside %d" %
            (st["outbound_peak"], st["outbound_warmup"],
             st["outbound_outside"]))
        add("  return present %d, NA/blank %d; return peak %d, warmup %d, "
            "outside %d" % (st["return_present"], st["return_na"],
                            st["return_peak"], st["return_warmup"],
                            st["return_outside"]))
    add("")
    add("Classification matrix (legs; outbound + return)")
    add("-----------------------------------------------")
    for window in ("warmup", "peak", "outside"):
        for kind in ("II", "EI", "IE", "EE"):
            out = s["matrix"].get((window, kind, "outbound"), 0)
            ret = s["matrix"].get((window, kind, "return"), 0)
            add("  %-7s %-3s outbound %8d  return %8d  total %8d"
                % (window, kind, out, ret, out + ret))
    add("")
    add("Exact leg counts (data-driven agent counts)")
    add("-------------------------------------------")
    for key in ("peak_II", "peak_intrazonal", "peak_EI", "peak_IE",
                "peak_EI_IE", "peak_EE_data", "warmup_II",
                "warmup_intrazonal", "warmup_EI", "warmup_IE",
                "warmup_EI_IE", "warmup_EE_data"):
        add("  %s: %d" % (key, s["legs"][key]))
    add("  peak guided total (II + EI/IE): %d"
        % (s["legs"]["peak_II"] + s["legs"]["peak_EI_IE"]))
    add("  warmup total (II + EI/IE): %d"
        % (s["legs"]["warmup_II"] + s["legs"]["warmup_EI_IE"]))
    add("  (EE distribution is the uniform crossing construction; "
        "peak_EE_data is the EE leg count in the tables, for sizing "
        "--ee-agents if a data-driven EE count is wanted.)")
    add("")
    add("Distributions written (share sums asserted = 1)")
    add("-----------------------------------------------")
    for key in ("internal", "warmup", "ei_ie", "warmup_ei_ie"):
        w = s["written"][key]
        add("  %s: %d legs, %d rows, share sum %.15g"
            % (key, w["legs"], w["rows"], w["share_sum"]))
    w = s["written"]["ee"]
    add("  ee: %d pairs in, %d directed rows, share %.15g each, sum %.15g"
        % (w["pairs_in"], w["rows"], w["share_each"], w["share_sum"]))
    for key in ("dep_internal", "dep_warmup", "dep_ei_ie",
                "dep_warmup_ei_ie"):
        w = s["written"][key]
        add("  %s: %d legs, %d minute rows, share sum %.15g"
            % (key, w["legs"], w["rows"], w["share_sum"]))
    add("  intrazonal endpoint pairs sampled: %d rows"
        % s["written"]["intrazonal_pairs"]["rows"])
    es = s["written"]["endpoint_samples"]
    add("  endpoint samples (cap %d per zone pair): %d rows; pairs "
        "covered internal %d, warmup %d, ei_ie %d, ei_ie_warmup %d"
        % (es["cap"], es["rows"], es["pairs"]["internal"],
           es["pairs"]["warmup"], es["pairs"]["ei_ie"],
           es["pairs"]["ei_ie_warmup"]))
    za = s["written"]["zone_audit"]
    add("  zone mapping audit: %d rows (%d dropped-internal zones, "
        "%d external zones)"
        % (za["rows"], za["dropped_zones"], za["external_zones"]))
    add("")
    add("EI/IE gateways (three tiers; EE untouched)")
    add("------------------------------------------")
    for line in ei_ie_gateways.stats_lines(s["ei_ie_gateways"]):
        add("  " + line)
    gw = s["written"]["ei_ie_gateways"]
    add("  files: %d pseudo zones, %d candidates, %d gateway loads, "
        "%d external-zone tier rows"
        % (gw["pseudo_zones"], gw["candidates"], gw["loads"],
           gw["zone_tiers"]))
    add("  timing defaults, stated plainly: far legs inject at "
        "their gateway at the original departure minute, so the "
        "outside-network drive isn't shifted earlier; capacity caps "
        "hold in expectation over the hour, not minute by minute, "
        "and the departure profile can still bunch arrivals; agent "
        "sampling is multinomial, so realized gateway loads won't "
        "exactly equal the capped counts here.")
    add("")
    add("Warnings / skipped")
    add("------------------")
    add("  legs skipped for bad/unmappable zone: %d"
        % s["skipped_bad_zone"])
    add("  fallback per-leg coordinate mappings (zone unseen in pass 1): "
        "%d" % s["fallback_mappings"])
    add("  intrazonal legs with bad endpoint coords (in distribution, "
        "not in endpoint-pair sample): %d" % s["intrazonal_bad_coords"])
    mc = s["written"]["endpoint_samples"]["missing_coords"]
    add("  interzonal/EI-IE legs with missing endpoint coords (in "
        "distributions, not in endpoint samples): %d (internal %d, "
        "warmup %d, ei_ie %d, ei_ie_warmup %d)"
        % (s["endpoint_missing_coords"], mc["internal"], mc["warmup"],
           mc["ei_ie"], mc["ei_ie_warmup"]))
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Build Baltimore demand distributions from the raw "
                    "UMD trip tables (see module docstring).")
    ap.add_argument("--trips-dir", required=True,
                    help="folder with IntraflowTrips.csv etc.")
    ap.add_argument("--nodes", required=True,
                    help="input_node.csv (lon/lat + zone_id centroids)")
    ap.add_argument("--crossings", required=True,
                    help="ee_crossings_entry_exit.csv")
    ap.add_argument("--ee-pairs", required=True,
                    help="EE pairs CSV for the EE distribution")
    ap.add_argument("--ee-directed", action="store_true",
                    help="ee-pairs file is already directed entry->exit "
                         "(ee_od_pairs_directed.csv); default treats it "
                         "as undirected crossing-level pairs")
    ap.add_argument("--out-root", default="baltimore_files",
                    help="output root; demand/ and audit/ are created "
                         "under it (default baltimore_files)")
    ap.add_argument("--demand-dir", default=None,
                    help="override demand output folder")
    ap.add_argument("--audit-dir", default=None,
                    help="override audit output folder")
    ap.add_argument("--halbert-gate", type=int, default=276757,
                    help="expected Halbert gate count (default 276757)")
    ap.add_argument("--max-affine-rms-km", type=float, default=5.0,
                    help="fail if affine RMS residual exceeds this")
    ap.add_argument("--intrazonal-sample", type=int, default=100,
                    help="max sampled endpoint pairs per zone/window")
    ap.add_argument("--endpoint-sample", type=int, default=20,
                    help="max sampled endpoint pairs per interzonal "
                         "zone pair (default 20)")
    ap.add_argument("--links", default=None,
                    help="input_link.csv for EI/IE gateway topology "
                         "(default: beside --nodes)")
    ap.add_argument("--zones", default=None,
                    help="input_zone.csv, so pseudo zones clear every "
                         "defined id (default: beside --nodes)")
    ap.add_argument("--gateway-snap-mi", type=float, default=1.0,
                    help="tier 1: external ends this close to a "
                         "direction-usable node load at real streets "
                         "(default 1.0, matching internal snapping)")
    ap.add_argument("--gateway-far-mi", type=float, default=25.0,
                    help="tier 3: ends farther than this from every "
                         "direction-capable crossing use highway "
                         "crossings only (default 25)")
    ap.add_argument("--gateway-target-util", type=float, default=0.80,
                    help="capacity-aware spilling target, as a share "
                         "of hourly link capacity for external "
                         "demand alone (default 0.80)")
    ap.add_argument("--gateway-min-class", default="tertiary",
                    choices=ei_ie_gateways.CLASSES,
                    help="weakest road class that counts as a gateway")
    ap.add_argument("--gateway-spill-mi", type=float, default=5.0,
                    help="tier-2 spill window: crossings within this "
                         "many miles beyond the nearest one's distance "
                         "(default 5; past it, utilization ceilings "
                         "step up locally)")
    ap.add_argument("--gateway-spill-detour-mi", type=float, default=10.0,
                    help="tier-3 spill window in detour miles "
                         "(default 10)")
    ap.add_argument("--gateway-spill-candidates", type=int, default=25,
                    help="most crossings one unit may spill across "
                         "(default 25, the audit script's count)")
    ap.add_argument("--gateway-min-centroid-mi", type=float, default=0.0,
                    help="drop candidate stubs closer than this to a "
                         "zone centroid (default 0: keep the full "
                         "approved candidate set, interior stubs "
                         "included)")
    args = ap.parse_args(argv)
    demand_dir = args.demand_dir or os.path.join(args.out_root, "demand")
    audit_dir = args.audit_dir or os.path.join(args.out_root, "audit")
    try:
        summary = build_demand(
            args.trips_dir, args.nodes, args.crossings, args.ee_pairs,
            demand_dir, audit_dir, ee_directed=args.ee_directed,
            halbert_gate=args.halbert_gate,
            max_affine_rms_km=args.max_affine_rms_km,
            intrazonal_cap=args.intrazonal_sample,
            endpoint_sample_cap=args.endpoint_sample,
            link_path=args.links, zone_path=args.zones,
            gateway_snap_mi=args.gateway_snap_mi,
            gateway_far_mi=args.gateway_far_mi,
            gateway_target_util=args.gateway_target_util,
            gateway_min_class=args.gateway_min_class,
            gateway_min_centroid_mi=args.gateway_min_centroid_mi,
            gateway_spill_mi=args.gateway_spill_mi,
            gateway_spill_detour_mi=args.gateway_spill_detour_mi,
            gateway_spill_candidates=args.gateway_spill_candidates)
    except (FileNotFoundError, ValueError) as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 1
    legs = summary["legs"]
    print("demand build OK in %.1f s" % summary["elapsed_s"])
    print("  peak II %d (intrazonal %d), peak EI/IE %d, peak EE data %d"
          % (legs["peak_II"], legs["peak_intrazonal"], legs["peak_EI_IE"],
             legs["peak_EE_data"]))
    print("  warmup II %d, warmup EI/IE %d"
          % (legs["warmup_II"], legs["warmup_EI_IE"]))
    print("  affine RMS %.4f km over %d zones"
          % (summary["affine"]["rms_km"], summary["affine"]["zones_used"]))
    print("  endpoint samples: %d rows (%d legs missing coords)"
          % (summary["written"]["endpoint_samples"]["rows"],
             summary["endpoint_missing_coords"]))
    print("  manifest: %s" % summary["manifest_path"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
