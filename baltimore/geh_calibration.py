#!/usr/bin/env python3
"""geh_calibration.py -- GEH scoring for Baltimore DTALite calibration runs.

Two modes:

  GEH mode (default): joins MDOT SHA AADT count stations to simulated link
  volumes from a DTALite LinkMOE file and scores the fit with GEH.

    python geh_calibration.py --aadt aadt_baltimore_metro.csv ^
        --atr atr_2019_hourly_profiles.csv ^
        --links baltimore_base_input_files\\input_link.csv ^
        --nodes baltimore_base_input_files\\input_node.csv ^
        --linkmoe results_cal_250k\\predicted_LinkMOE.csv --out geh_test1

  Diff mode: differences two LinkMOE files link by link (Test 2 minus Test 1)
  to mark which links the EE agents affect.

    python geh_calibration.py --diff results_cal_250k\\predicted_LinkMOE.csv ^
        results_cal_250k_ee10k\\predicted_LinkMOE.csv --out ee_probe_diff

GEH mode, method
---------------
Observed hourly volume at a station = AADT Current x hourly share, where the
share comes from the 2019 ATR hourly profiles (atr_2019_hourly_profiles.csv).
The 9 ATR stations use their own observed share; every other station uses the
pooled mean share across the 9 ATRs (16:00 ~6.84%, 17:00 ~6.68% of the day).
The K-factor is reported for reference only: the ATR check showed K overstates
the observed peak share by 0.56-1.44 percentage points, so the ATR shares are
the validated source. AAWDT is not used: the ATR daily totals track AADT
Current within ~2%, so AADT Current is the matching daily basis.

Simulated volume comes from the LinkMOE file. DTALite writes one row per
directed link with total_link_volume (the sum of the vol_h1..vol_h24 hourly
columns, verified on Sioux Falls output) and hourly columns vol_hN. The
bins are labeled by the hour they END at (verified on the 400k Baltimore
runs, 2026-12-12, and on the full-demand warmup run, 2026-12-17):
17:00-18:00 peak travel lands in vol_h18, while vol_h17 is the
16:00-17:00 warmup hour when warmup agents are present. The headline GEH
therefore compares the observed clock hour (--hour, default 17) against
vol_h<hour+1>. It falls back to the dominant populated column only when
that hour-ending column carries no data, which can indicate
simulation-relative bins. The per-station CSV also carries the following-hour comparison
(18:00 tail under the hour-ending convention) and the total-volume
comparison.

With --ee-links (the link-deltas CSV from ee_link_diff.py) stations are
split into EE and non-EE by two-way EE vehicles on the snapped link
(--ee-threshold, default 25), and the headline GEH is reported for each
set separately: non-EE stations are the internal-demand fit set, EE
stations the EE fit set, per the triangular calibration design.

Station-to-link join: each station (lon/lat) is snapped to the nearest link
segment (straight line between its from/to node coordinates) within the
road class matching its route: interstate stations to motorway/trunk links,
US/MD stations to motorway/trunk/primary, local stations to non-highway
links, with fallback to any link when no class candidate is in range.
Unrestricted nearest-segment snapping failed on the first Baltimore run
(2026-12-12): in this dense network it lands highway stations on parallel
frontage/ramp/local links carrying ~0 simulated volume. Ramp (RP) stations
snap unrestricted and are excluded from the fit sets. A station is
matched to the link in BOTH directions and the two directed volumes are
summed, because AADT is a two-way count and matching a station to one
direction would need a direction rule the data does not support. Stations
whose nearest link is one-way only (ramps) are flagged one_way=1 and reported
separately: their simulated sum covers one direction while the observed count
is the ramp volume, so the comparison is weaker there.

No-bridge caveat: on a no-bridge run the I-95 / I-895 tunnel volumes will read
high versus AADT, because bridge traffic is forced onto the tunnels. That is a
network artefact, not a calibration error: do not "fix" the total car count
from the tunnel rows. The corridor table exists so this shows up in one place.

GEH = sqrt(2 * (M - C)^2 / (M + C)), M simulated, C observed (counted).
GEH < 5 is a good fit, 5-10 is borderline, > 10 is poor.

Stdlib only. Input files are read, never modified.
"""

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

MI_PER_DEG_LAT = 69.0


def parse_float(text, default=None):
    if text is None:
        return default
    text = str(text).strip().replace(",", "")
    if text == "" or text.lower() in ("na", "n/a", "none"):
        return default
    try:
        return float(text)
    except ValueError:
        return default


def parse_int(text, default=None):
    value = parse_float(text, None)
    if value is None:
        return default
    try:
        return int(value)
    except (ValueError, OverflowError):
        return default


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.reader(f)
        return [row for row in reader if row]


def corridor_label(prefix, number, road_name):
    """Bucket a station into a corridor for the breakdown table."""
    prefix = (prefix or "").strip().upper()
    number = (number or "").strip()
    road = (road_name or "").upper()
    if prefix == "IS" and number:
        return "I-" + number
    if prefix == "US" and number:
        return "US-" + number
    if prefix == "MD" and number:
        return "MD-" + number
    if prefix == "RP" and number:
        # RP rows are mostly ramps; the road name usually names the route,
        # e.g. "Ramp 8 Fr Is 95 Sb To Us 1 Al Sb" or "Ramp 6 Fr Md 295 Sb".
        for token in ("IS 695", "IS 95", "IS 83", "IS 70", "IS 195",
                      "IS 895", "IS 97", "MD 295", "MD 100", "MD 32"):
            if token in road:
                kind, num = token.split()
                return ("I-" if kind == "IS" else "MD-") + num
        # Interstate numbers keep their I- label even without a road hint.
        if number in ("70", "83", "95", "195", "695", "795", "895", "97"):
            return "I-" + number
        if number == "295":
            return "MD-295"
        return "RP-" + number
    if number:
        return prefix + "-" + number if prefix else number
    return "local"


def load_atr(path):
    """Return (per-station {location_id: {hour: share_pct}},
    pooled {hour: mean share_pct}). Shares are percent of the daily total.
    Columns are matched by header name, not position."""
    rows = read_rows(path)
    header = None
    per_station = defaultdict(dict)
    by_hour = defaultdict(list)
    for row in rows:
        if header is None:
            header = [c.strip() for c in row]
            continue
        if len(row) < len(header):
            row = row + [""] * (len(header) - len(row))
        rec = dict(zip(header, row))
        station = (rec.get("location_id") or "").strip()
        hour = parse_int(rec.get("hour"))
        share = parse_float(rec.get("share_of_daily_pct"))
        if station and hour is not None and share is not None:
            per_station[station][hour] = share
            by_hour[hour].append(share)
    pooled = {}
    for hour, values in by_hour.items():
        pooled[hour] = sum(values) / len(values)
    return per_station, pooled


def load_aadt(path):
    """Return a list of station dicts with coords, AADT, K-factor, corridor."""
    rows = read_rows(path)
    header = None
    stations = []
    skipped = {"no_coords": 0, "no_aadt": 0}
    for row in rows:
        if header is None:
            header = [c.strip() for c in row]
            continue
        if len(row) < len(header):
            row = row + [""] * (len(header) - len(row))
        rec = dict(zip(header, row))
        lon = parse_float(rec.get("lon"))
        lat = parse_float(rec.get("lat"))
        if lon is None or lat is None:
            skipped["no_coords"] += 1
            continue
        aadt = parse_float(rec.get("AADT Current"))
        if aadt is None or aadt <= 0:
            skipped["no_aadt"] += 1
            continue
        stations.append({
            "location_id": (rec.get("Location ID") or "").strip(),
            "road_name": (rec.get("Road Name") or "").strip(),
            "station_desc": (rec.get("Station Description") or "").strip(),
            "corridor": corridor_label(rec.get("Route Prefix"),
                                       rec.get("Route Number"),
                                       rec.get("Road Name")),
            "prefix": (rec.get("Route Prefix") or "").strip().upper(),
            "ramp": 1 if (rec.get("Route Prefix") or "").strip().upper()
                    == "RP" else 0,
            "lon": lon,
            "lat": lat,
            "aadt": aadt,
            "k_factor": parse_float(rec.get("K-Factor")),
        })
    return stations, skipped


def load_nodes(path):
    """Return {node_id: (lon, lat)}. Prefers lat/lon columns, falls back to
    x_coord/y_coord when they hold lon/lat values."""
    rows = read_rows(path)
    header = None
    nodes = {}
    for row in rows:
        if header is None:
            header = [c.strip() for c in row]
            continue
        if len(row) < len(header):
            row = row + [""] * (len(header) - len(row))
        rec = dict(zip(header, row))
        nid = parse_int(rec.get("node_id"))
        if nid is None:
            continue
        lon = parse_float(rec.get("lon"))
        lat = parse_float(rec.get("lat"))
        if lon is None or lat is None:
            lon = parse_float(rec.get("x_coord"))
            lat = parse_float(rec.get("y_coord"))
        if lon is None or lat is None:
            continue
        nodes[nid] = (lon, lat)
    return nodes


def load_links(path, nodes):
    """Return a list of segments: (u, v, name, link_type, x1, y1, x2, y2)
    in lon/lat. Links whose endpoints have no coordinates are skipped
    and counted."""
    rows = read_rows(path)
    header = None
    segments = []
    skipped = 0
    for row in rows:
        if header is None:
            header = [c.strip() for c in row]
            continue
        if len(row) < len(header):
            row = row + [""] * (len(header) - len(row))
        rec = dict(zip(header, row))
        u = parse_int(rec.get("from_node_id"))
        v = parse_int(rec.get("to_node_id"))
        if u is None or v is None:
            skipped += 1
            continue
        a = nodes.get(u)
        b = nodes.get(v)
        if a is None or b is None:
            skipped += 1
            continue
        segments.append((u, v, (rec.get("name") or "").strip(),
                         (rec.get("link_type_name") or "").strip().lower(),
                         a[0], a[1], b[0], b[1]))
    return segments, skipped


class SegmentIndex:
    """Grid-bucketed nearest-segment search. Cell size in degrees.

    Segments are stored once in projected miles (equirectangular around a
    fixed reference latitude, 39.3 deg for Baltimore) so the per-candidate
    distance math is just arithmetic, not trig.
    """

    def __init__(self, segments, cell_deg=0.02, ref_lat=39.3):
        self.segments = segments
        self.cell = cell_deg
        self.kx = math.cos(math.radians(ref_lat)) * MI_PER_DEG_LAT
        self.ky = MI_PER_DEG_LAT
        # Projected endpoints per segment, in miles.
        self.proj = []
        for seg in segments:
            _, _, _, _, x1, y1, x2, y2 = seg
            self.proj.append((x1 * self.kx, y1 * self.ky,
                              x2 * self.kx, y2 * self.ky))
        self.grid = defaultdict(list)
        for i, seg in enumerate(segments):
            _, _, _, _, x1, y1, x2, y2 = seg
            cx0 = int(math.floor(min(x1, x2) / cell_deg))
            cx1 = int(math.floor(max(x1, x2) / cell_deg))
            cy0 = int(math.floor(min(y1, y2) / cell_deg))
            cy1 = int(math.floor(max(y1, y2) / cell_deg))
            for cx in range(cx0, cx1 + 1):
                for cy in range(cy0, cy1 + 1):
                    self.grid[(cx, cy)].append(i)

    def _seg_dist_mi(self, px, py, i):
        ax, ay, bx, by = self.proj[i]
        dx = bx - ax
        dy = by - ay
        length2 = dx * dx + dy * dy
        if length2 == 0:
            t = 0.0
        else:
            t = ((px - ax) * dx + (py - ay) * dy) / length2
            t = max(0.0, min(1.0, t))
        cx = ax + t * dx
        cy = ay + t * dy
        return math.hypot(px - cx, py - cy)

    def nearest(self, lon, lat, max_mi):
        """Return (segment_index, distance_mi) or (None, None)."""
        cell = self.cell
        cx = int(math.floor(lon / cell))
        cy = int(math.floor(lat / cell))
        px = lon * self.kx
        py = lat * self.ky
        best_i = None
        best_d = None
        seen = set()
        ring = 0
        # Expand rings until the next ring cannot beat the best distance.
        # Ring r covers cells at Chebyshev distance r; the closest point in
        # ring r + 1 is at least r cells away, and a cell is at least
        # cell * cos(lat) * 69 miles wide in the longitude direction. Once
        # that distance exceeds the best found (or max_mi when nothing is
        # found yet), no further ring can improve the answer.
        ring_edge_mi = cell * math.cos(math.radians(lat)) * MI_PER_DEG_LAT
        while True:
            for gx in range(cx - ring, cx + ring + 1):
                for gy in range(cy - ring, cy + ring + 1):
                    if ring > 0 and max(abs(gx - cx), abs(gy - cy)) != ring:
                        continue
                    for i in self.grid.get((gx, gy), ()):
                        if i in seen:
                            continue
                        seen.add(i)
                        d = self._seg_dist_mi(px, py, i)
                        if best_d is None or d < best_d:
                            best_d = d
                            best_i = i
            limit = max_mi if best_d is None else min(best_d, max_mi)
            if ring * ring_edge_mi > limit:
                break
            ring += 1
            if ring > 200:
                break
        if best_d is None or best_d > max_mi:
            return None, None
        return best_i, best_d






def load_linkmoe(path, extra_col=None):
    """Return ({(u, v): {'total': float, 'hours': {h: float},
    'extra': float or None}},
    {hour: network total across links}, n_rows, has_hourly_columns).
    Handles DTALite's repeated header row and ragged rows; the first
    occurrence of each column name wins.

    Fails loudly (ValueError) when the file carries no volume data at
    all -- no total_link_volume column and no vol_h column with a
    value, or no data rows. A TDMOE file copied as predicted_LinkMOE.csv
    has from_node_id/to_node_id but no volume columns; without this
    check every link got total = 0.0 and the GEH was computed against
    0 simulated volume with no error (a silently wrong "terrible
    fit")."""
    rows = read_rows(path)
    header = None
    col = {}
    volumes = {}
    hour_totals = defaultdict(float)
    n_rows = 0
    n_vol = 0
    for row in rows:
        if header is None:
            if row and row[0].strip() == "from_node_id":
                header = [c.strip() for c in row]
                for name in ("from_node_id", "to_node_id",
                             "total_link_volume"):
                    if name in header:
                        col[name] = header.index(name)
                for h in range(1, 25):
                    name = "vol_h%d" % h
                    if name in header:
                        col[name] = header.index(name)
                if extra_col and extra_col in header:
                    col[extra_col] = header.index(extra_col)
            continue
        if not row or row[0].strip() == "from_node_id":
            continue  # repeated header row mid-file
        if "from_node_id" not in col or "to_node_id" not in col:
            continue
        if len(row) <= max(col["from_node_id"], col["to_node_id"]):
            continue
        u = parse_int(row[col["from_node_id"]])
        v = parse_int(row[col["to_node_id"]])
        if u is None or v is None:
            continue
        total = None
        if "total_link_volume" in col and len(row) > col["total_link_volume"]:
            # No default: an empty/unparseable cell must stay None so
            # the hourly-sum fallback below can trigger. (The old
            # 0.0 default meant the fallback never fired and total
            # was reported as 0 instead of the hourly sum.)
            total = parse_float(row[col["total_link_volume"]])
        hours = {}
        for h in range(1, 25):
            name = "vol_h%d" % h
            if name in col and len(row) > col[name]:
                val = parse_float(row[col[name]])
                if val is not None:
                    hours[h] = val
                    hour_totals[h] += val
        extra = None
        if extra_col and extra_col in col and len(row) > col[extra_col]:
            extra = parse_float(row[col[extra_col]])
        if total is None:
            total = sum(hours.values())
        if total is not None and (total != 0.0 or hours):
            n_vol += 1
        volumes[(u, v)] = {"total": total, "hours": hours, "extra": extra}
        n_rows += 1
    has_hourly = any("vol_h%d" % h in col for h in range(1, 25))
    if n_rows == 0 or n_vol == 0:
        raise ValueError(
            "no volume data in %s: %d data row(s), %d with a volume "
            "value. Expected a LinkMOE file with total_link_volume or "
            "vol_h columns -- if this is a TDMOE file (timestamp / "
            "travel_time columns), it was copied under the wrong name; "
            "do not score it as a LinkMOE." % (path, n_rows, n_vol))
    return volumes, dict(hour_totals), n_rows, has_hourly


def geh(sim, obs):
    if sim is None or obs is None or obs <= 0:
        return None
    denom = sim + obs
    if denom <= 0:
        return None
    return math.sqrt(2.0 * (sim - obs) ** 2 / denom)


def summarize(values):
    """values: list of GEH floats (None filtered by caller)."""
    if not values:
        return {"n": 0, "pct_lt5": None, "pct_lt10": None,
                "mean": None, "median": None}
    ordered = sorted(values)
    n = len(ordered)
    return {
        "n": n,
        "pct_lt5": 100.0 * sum(1 for x in ordered if x < 5) / n,
        "pct_lt10": 100.0 * sum(1 for x in ordered if x < 10) / n,
        "mean": sum(ordered) / n,
        "median": ordered[n // 2] if n % 2 == 1 else
                  (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0,
    }


def fmt(value, decimals=2):
    if value is None:
        return "-"
    return "%.*f" % (decimals, value)


def load_ee_links(path):
    """Return {(u, v): EE vehicles} from an ee_link_diff.py link-deltas
    CSV (needs from_node_id, to_node_id, ee_vehicles columns)."""
    counts = {}
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        fields = [c.strip() for c in (reader.fieldnames or [])]
        for name in ("from_node_id", "to_node_id", "ee_vehicles"):
            if name not in fields:
                raise ValueError("%s has no %s column; expected the "
                                 "link-deltas CSV from ee_link_diff.py"
                                 % (path, name))
        for rec in reader:
            u = parse_int(rec.get("from_node_id"))
            v = parse_int(rec.get("to_node_id"))
            ee = parse_float(rec.get("ee_vehicles"))
            if u is not None and v is not None and ee:
                counts[(u, v)] = ee
    if not counts:
        raise ValueError("no EE links read from %s" % path)
    return counts


def run_geh(args):
    per_station_shares, pooled_shares = load_atr(args.atr)
    stations, skipped = load_aadt(args.aadt)
    nodes = load_nodes(args.nodes)
    segments, links_skipped = load_links(args.links, nodes)
    # Road-class-restricted snap indexes. Nearest-segment snapping in
    # this dense network lands highway stations on parallel frontage /
    # ramp / local links carrying ~0 simulated volume (first GEH run,
    # 2026-12-12: 699 of 1,843 two-way stations sim = 0, interstate
    # median sim/obs 0.015 with p90 1.41). Restrict candidates by the
    # station's route class; fall back to all links when no candidate
    # is within range.
    def class_index(types, exclude=False):
        if exclude:
            subset = [s for s in segments if s[3] not in types]
        else:
            subset = [s for s in segments if s[3] in types]
        return SegmentIndex(subset), subset
    index_all = (SegmentIndex(segments), segments)
    index_highway = class_index(("motorway", "trunk"))
    index_arterial = class_index(("motorway", "trunk", "primary"))
    index_local = class_index(("motorway", "trunk"), exclude=True)
    print("Snap candidate links: all %d, highway %d, arterial %d, "
          "local %d" % (len(segments), len(index_highway[1]),
                        len(index_arterial[1]), len(index_local[1])))
    volumes, hour_totals, n_linkmoe, has_hourly = load_linkmoe(
        args.linkmoe, extra_col=args.sim_col)
    ee_counts = load_ee_links(args.ee_links) if args.ee_links else {}
    if ee_counts:
        print("EE links loaded: %d (station is EE if two-way EE "
              "vehicles > %g)" % (len(ee_counts), args.ee_threshold))

    print("AADT stations: %d (skipped: %s)" % (len(stations), skipped))
    print("ATR stations with own profile: %d; pooled shares: %s"
          % (len(per_station_shares),
             {h: round(s, 2) for h, s in sorted(pooled_shares.items())
              if h in (16, 17)}))
    print("Nodes: %d; link segments indexed: %d (skipped %d)"
          % (len(nodes), len(segments), links_skipped))
    print("LinkMOE rows: %d; network hourly totals: %s"
          % (n_linkmoe,
             {h: int(round(t)) for h, t in sorted(hour_totals.items())
              if t > 0}))
    # DTALite labels hourly bins by the hour they END at. Clock hour
    # 17 (17:00-18:00) is therefore vol_h18, even when vol_h17 is
    # populated by 16:00-17:00 warmup travel. The previous logic only
    # shifted when vol_h17 was empty, so the first warmup run silently
    # scored warmup-hour volume against observed 17:00 (2026-12-17).
    # Use the hour-ending column whenever it carries data. Fall back
    # to the dominant populated column only when it does not, which
    # covers simulation-relative bins (e.g. only vol_h1 populated),
    # or to total_link_volume when there is no hourly data at all.
    hour = args.hour
    eff_hour = hour + 1
    fallback_used = ''
    if args.sim_col:
        print("Simulated volume column override: %s" % args.sim_col)
        # A vol_hN override still gets a following-hour comparison
        # from vol_h(N+1); other columns have no known next hour.
        if args.sim_col.startswith("vol_h"):
            try:
                eff_hour = int(args.sim_col[5:])
            except ValueError:
                pass
    elif hour_totals:
        peak_h = max(hour_totals, key=lambda h: hour_totals[h])
        print("Dominant simulated hour column: vol_h%d (%s vehicles)"
              % (peak_h, format(int(round(hour_totals[peak_h])), ",")))
        if hour_totals.get(eff_hour, 0.0) > 0.0:
            print("Hour-ending bins: observed %d:00 compares against "
                  "vol_h%d." % (hour, eff_hour))
        else:
            # Fail closed (fixB certain): scoring the dominant column
            # against the observed hour is how warmup volume got
            # scored as peak volume. Only an explicit opt-in (or an
            # explicit --sim-col) may do that.
            if not getattr(args, "allow_hour_fallback", False):
                raise ValueError(
                    "vol_h%d (hour-ending bin for observed %d:00) is "
                    "empty in %s; refusing to fall back to the dominant "
                    "column vol_h%d. Pass --sim-col vol_h%d if the bins "
                    "really are simulation-relative, or "
                    "--allow-hour-fallback to accept the dominant-column "
                    "comparison knowingly."
                    % (eff_hour, hour, args.linkmoe, peak_h, peak_h))
            print("NOTE: vol_h%d is empty, so the headline GEH uses "
                  "vol_h%d (the dominant populated column) instead; "
                  "the hourly bins may be simulation-relative rather "
                  "than clock hours. Use --sim-col to override."
                  % (eff_hour, peak_h))
            eff_hour = peak_h
            fallback_used = "dominant_hour"
        has_hourly = hour_totals.get(eff_hour, 0.0) > 0.0
    else:
        if not getattr(args, "allow_total_fallback", False):
            raise ValueError(
                "no vol_h hourly columns with data in %s; refusing to "
                "score total_link_volume against the observed %d:00 "
                "hour. Pass --allow-total-fallback to accept the "
                "whole-window total comparison knowingly, or "
                "--sim-col to name the simulated column."
                % (args.linkmoe, hour))
        has_hourly = False
        fallback_used = "total_volume"
    # The secondary comparison is the following clock hour. Under
    # hour-ending bins that is one vol_h column past the headline;
    # in the dominant-column fallback it is likewise the next column,
    # scored against the next observed hour.
    other_obs_hour = hour + 1
    sim_other_col = eff_hour + 1
    out_rows = []
    unmatched = []
    for st in stations:
        shares = per_station_shares.get(st["location_id"])
        is_atr = shares is not None
        if shares is None:
            shares = pooled_shares
        obs_h = st["aadt"] * shares.get(hour, 0.0) / 100.0
        obs_o = st["aadt"] * shares.get(other_obs_hour, 0.0) / 100.0
        if st["ramp"]:
            snap_index, snap_segments = index_all
        elif st["corridor"].startswith("I-"):
            snap_index, snap_segments = index_highway
        elif st["corridor"].startswith(("US-", "MD-")):
            snap_index, snap_segments = index_arterial
        else:
            snap_index, snap_segments = index_local
        seg_i, dist = snap_index.nearest(st["lon"], st["lat"],
                                         args.max_snap_mi)
        snap_fallback = 0
        if seg_i is None and snap_segments is not segments:
            seg_i, dist = index_all[0].nearest(st["lon"], st["lat"],
                                               args.max_snap_mi)
            snap_segments = segments
            snap_fallback = 1
        if seg_i is None:
            unmatched.append(st["location_id"])
            continue
        u, v, _name, snap_type, _x1, _y1, _x2, _y2 = snap_segments[seg_i]
        fwd = volumes.get((u, v))
        rev = volumes.get((v, u))
        n_dirs = (1 if fwd else 0) + (1 if rev else 0)
        if n_dirs == 0:
            unmatched.append(st["location_id"])
            continue

        def two_way(key):
            total = 0.0
            if fwd is not None:
                total += fwd[key] if key == "total" else fwd["hours"].get(key, 0.0)
            if rev is not None:
                total += rev[key] if key == "total" else rev["hours"].get(key, 0.0)
            return total

        def two_way_extra():
            total = 0.0
            if fwd is not None and fwd.get("extra") is not None:
                total += fwd["extra"]
            if rev is not None and rev.get("extra") is not None:
                total += rev["extra"]
            return total

        sim_h = two_way(eff_hour)
        sim_o = two_way(sim_other_col)
        sim_t = two_way("total")
        if args.sim_col:
            sim_h = two_way_extra()
            # sim_o already reads vol_h(eff_hour+1) for a vol_hN
            # override; do not duplicate the headline column here.
            has_hourly = True
        geh_h = geh(sim_h if has_hourly else sim_t, obs_h)
        geh_o = geh(sim_o if has_hourly else sim_t, obs_o)
        geh_t = geh(sim_t, obs_h)
        ee_veh = (ee_counts.get((u, v), 0.0)
                  + ee_counts.get((v, u), 0.0)) if ee_counts else None
        out_rows.append({
            "location_id": st["location_id"],
            "corridor": st["corridor"],
            "road_name": st["road_name"],
            "station_desc": st["station_desc"],
            "aadt": st["aadt"],
            "k_factor": st["k_factor"],
            "obs_k": (st["aadt"] * st["k_factor"] / 100.0
                      if st["k_factor"] else None),
            "obs_other": obs_o,
            "obs17": obs_h,
            "sim_other": sim_o,
            "sim_h17": sim_h,
            "sim_total": sim_t,
            "geh17": geh_h,
            "geh17_total": geh_t,
            "geh_other": geh_o,
            "snap_mi": dist,
            "link_from": u,
            "link_to": v,
            "n_dirs": n_dirs,
            "one_way": 1 if n_dirs == 1 else 0,
            "atr": 1 if is_atr else 0,
            "ramp": st["ramp"],
            "snap_link_type": snap_type,
            "snap_fallback": snap_fallback,
            "sim_column": (args.sim_col if args.sim_col
                           else "vol_h%d" % eff_hour if has_hourly
                           else "total_link_volume"),
            "sim_hour": eff_hour if has_hourly else "",
            "obs_hour": hour,
            "fallback_used": fallback_used,
            "ee_vehicles": ee_veh,
            "ee_station": (1 if ee_veh is not None
                           and ee_veh > args.ee_threshold else 0),
        })

    stations_path = args.out + "_stations.csv"
    fields = ["location_id", "corridor", "road_name", "station_desc",
              "aadt", "k_factor", "obs_k", "obs_other", "obs17",
              "sim_other", "sim_h17", "sim_total",
              "geh17", "geh17_total", "geh_other",
              "snap_mi", "link_from", "link_to", "n_dirs", "one_way", "atr",
              "ramp", "snap_link_type", "snap_fallback",
              "sim_column", "sim_hour", "obs_hour", "fallback_used",
              "ee_vehicles", "ee_station"]
    with open(stations_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in out_rows:
            writer.writerow({k: ("" if row[k] is None else row[k])
                             for k in fields})

    two_way_rows = [r for r in out_rows
                    if r["n_dirs"] == 2 and not r["ramp"]]
    one_way_rows = [r for r in out_rows
                    if r["n_dirs"] == 1 and not r["ramp"]]
    ramp_rows = [r for r in out_rows if r["ramp"]]
    lines = []
    lines.append("GEH calibration: %s" % os.path.basename(args.linkmoe))
    if args.sim_col:
        sim_desc = args.sim_col
    elif has_hourly:
        sim_desc = "vol_h%d" % eff_hour
    else:
        sim_desc = "total_link_volume (no vol_h columns in file)"
    lines.append("Observed hour: %d:00 (AADT x ATR share); simulated: %s"
                 % (hour, sim_desc))
    lines.append("Metadata: linkmoe=%s obs_hour=%d sim_column=%s "
                 "fallback_used=%s snap_fallback_stations=%d"
                 % (args.linkmoe, hour, sim_desc,
                    fallback_used or "none",
                    sum(1 for r in out_rows if r["snap_fallback"])))
    lines.append("Stations matched: %d of %d (unmatched/snap > %.2f mi: %d)"
                 % (len(out_rows), len(stations), args.max_snap_mi,
                    len(unmatched)))
    lines.append("")
    for label, rows in (("Two-way stations (headline)", two_way_rows),
                        ("One-way / ramp stations (weaker match)",
                         one_way_rows),
                        ("Ramp (RP) stations (excluded from fit sets)",
                         ramp_rows)):
        for col, title in (("geh17", "GEH vs %d:00, hourly sim" % hour),
                           ("geh17_total",
                            "GEH vs %d:00, total sim" % hour),
                           ("geh_other",
                            "GEH vs %d:00, hourly sim" % other_obs_hour)):
            s = summarize([r[col] for r in rows if r[col] is not None])
            lines.append("%s -- %s: n=%d, %%<5=%s, %%<10=%s, mean=%s, "
                         "median=%s"
                         % (label, title, s["n"], fmt(s["pct_lt5"], 1),
                            fmt(s["pct_lt10"], 1), fmt(s["mean"]),
                            fmt(s["median"])))
    if ee_counts:
        lines.append("")
        lines.append("EE split (headline GEH, two-way stations; EE "
                     "station = two-way EE vehicles > %g):"
                     % args.ee_threshold)
        for label, rows in (
                ("Non-EE stations (internal-demand fit set)",
                 [r for r in two_way_rows if not r["ee_station"]]),
                ("EE stations (EE fit set)",
                 [r for r in two_way_rows if r["ee_station"]])):
            s = summarize([r["geh17"] for r in rows
                           if r["geh17"] is not None])
            ratios = [r["sim_h17"] / r["obs17"] for r in rows
                      if r["obs17"] > 0]
            med_ratio = (sorted(ratios)[len(ratios) // 2]
                         if ratios else None)
            lines.append("%s: n=%d, %%<5=%s, %%<10=%s, mean=%s, "
                         "median=%s, median sim/obs=%s"
                         % (label, s["n"], fmt(s["pct_lt5"], 1),
                            fmt(s["pct_lt10"], 1), fmt(s["mean"]),
                            fmt(s["median"]), fmt(med_ratio, 3)))
    lines.append("")
    lines.append("By corridor (headline GEH, two-way stations):")
    by_corridor = defaultdict(list)
    for r in two_way_rows:
        if r["geh17"] is not None:
            by_corridor[r["corridor"]].append(r["geh17"])
    for corridor in sorted(by_corridor, key=lambda c: -len(by_corridor[c])):
        s = summarize(by_corridor[corridor])
        lines.append("  %-10s n=%-4d %%<5=%-6s %%<10=%-6s mean=%s"
                     % (corridor, s["n"], fmt(s["pct_lt5"], 1),
                        fmt(s["pct_lt10"], 1), fmt(s["mean"])))
    lines.append("")
    worst = sorted((r for r in two_way_rows if r["geh17"] is not None),
                   key=lambda r: -r["geh17"])[:10]
    lines.append("Worst 10 stations (headline GEH):")
    for r in worst:
        lines.append("  %-8s %-10s obs=%-7.0f sim=%-7.0f GEH=%.1f snap=%.2f mi"
                     % (r["location_id"], r["corridor"], r["obs17"],
                        r["sim_h17"], r["geh17"], r["snap_mi"]))
    if unmatched:
        lines.append("")
        lines.append("Unmatched station IDs (%d): %s"
                     % (len(unmatched), ", ".join(unmatched[:20])))
    summary = "\n".join(lines) + "\n"
    with open(args.out + "_summary.txt", "w", encoding="utf-8") as f:
        f.write(summary)
    metadata = {
        "linkmoe": args.linkmoe, "obs_hour": hour,
        "sim_column": sim_desc, "eff_hour": eff_hour,
        "has_hourly": bool(has_hourly),
        "fallback_used": fallback_used or None,
        "allow_hour_fallback": bool(getattr(args, "allow_hour_fallback", False)),
        "allow_total_fallback": bool(getattr(args, "allow_total_fallback", False)),
        "sim_col_override": args.sim_col,
        "stations_matched": len(out_rows),
        "stations_total": len(stations),
        "snap_fallback_stations": sum(
            1 for r in out_rows if r["snap_fallback"]),
        "hour_totals": {str(h): t for h, t in sorted(hour_totals.items())},
    }
    with open(args.out + "_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)
        f.write("\n")
    print("")
    print(summary)
    print("Wrote %s (%d stations), %s and %s"
          % (stations_path, len(out_rows), args.out + "_summary.txt",
             args.out + "_metadata.json"))


def run_diff(args):
    vol_a, _ha, na, _hha = load_linkmoe(args.diff[0])
    vol_b, _hb, nb, _hhb = load_linkmoe(args.diff[1])
    names = {}
    if args.links and os.path.exists(args.links):
        rows = read_rows(args.links)
        header = None
        for row in rows:
            if header is None:
                header = [c.strip() for c in row]
                continue
            if len(row) < len(header):
                row = row + [""] * (len(header) - len(row))
            rec = dict(zip(header, row))
            u = parse_int(rec.get("from_node_id"))
            v = parse_int(rec.get("to_node_id"))
            if u is not None and v is not None:
                names[(u, v)] = (rec.get("name") or "").strip()
    keys = sorted(set(vol_a) | set(vol_b))
    out_rows = []
    for key in keys:
        va = vol_a.get(key, {}).get("total", 0.0)
        vb = vol_b.get(key, {}).get("total", 0.0)
        delta = vb - va
        if delta == 0:
            continue
        out_rows.append({
            "from_node_id": key[0],
            "to_node_id": key[1],
            "vol_a": va,
            "vol_b": vb,
            "delta": delta,
            "pct_change": (100.0 * delta / va) if va else None,
            "link_name": names.get(key, ""),
        })
    out_rows.sort(key=lambda r: -abs(r["delta"]))
    diff_path = args.out + "_diff.csv"
    fields = ["from_node_id", "to_node_id", "vol_a", "vol_b", "delta",
              "pct_change", "link_name"]
    with open(diff_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in out_rows:
            writer.writerow({k: ("" if row[k] is None else row[k])
                             for k in fields})
    total_a = sum(v["total"] for v in vol_a.values())
    total_b = sum(v["total"] for v in vol_b.values())
    print("LinkMOE A (%s): %d links, network total %s"
          % (os.path.basename(args.diff[0]), na, format(total_a, ",.0f")))
    print("LinkMOE B (%s): %d links, network total %s"
          % (os.path.basename(args.diff[1]), nb, format(total_b, ",.0f")))
    print("Links with nonzero change: %d (of %d)" % (len(out_rows), len(keys)))
    for threshold in (100, 50, 10):
        n = sum(1 for r in out_rows if abs(r["delta"]) >= threshold)
        print("  |delta| >= %d: %d links" % (threshold, n))
    print("Top 20 changed links:")
    for r in out_rows[:20]:
        print("  %d->%d  %s -> %s  (%s)  %s"
              % (r["from_node_id"], r["to_node_id"],
                 format(r["vol_a"], ",.0f"), format(r["vol_b"], ",.0f"),
                 format(r["delta"], "+,.0f"), r["link_name"]))
    print("Wrote %s (%d links)" % (diff_path, len(out_rows)))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="GEH scoring for Baltimore DTALite calibration runs, "
                    "and LinkMOE differencing for the EE probe.")
    parser.add_argument("--aadt", default="aadt_baltimore_metro.csv",
                        help="MDOT SHA AADT metro CSV (default: %(default)s)")
    parser.add_argument("--atr", default="atr_2019_hourly_profiles.csv",
                        help="ATR 2019 hourly profiles CSV")
    parser.add_argument("--links", default="input_link.csv",
                        help="DTALite input_link.csv for the join")
    parser.add_argument("--nodes", default="input_node.csv",
                        help="DTALite input_node.csv for the join")
    parser.add_argument("--linkmoe", default="predicted_LinkMOE.csv",
                        help="DTALite LinkMOE output for the run")
    parser.add_argument("--hour", type=int, default=17, choices=[16, 17],
                        help="observed clock hour to compare (default 17); "
                             "the per-station CSV always carries both the "
                             "16:00 and 17:00 comparisons")
    parser.add_argument("--max-snap-mi", type=float, default=0.5,
                        help="max station-to-link snap distance in miles")
    parser.add_argument("--sim-col", default=None,
                        help="LinkMOE column for simulated volume "
                             "(default: vol_h<hour+1>, because DTALite "
                             "bins are hour-ending)")
    parser.add_argument("--diff", nargs=2, metavar=("LINKMOE_A", "LINKMOE_B"),
                        help="diff mode: compare two LinkMOE files (B - A)")
    parser.add_argument("--ee-links", default=None,
                        help="link-deltas CSV from ee_link_diff.py; splits "
                             "stations into EE / non-EE for the "
                             "triangular calibration fit")
    parser.add_argument("--ee-threshold", type=float, default=25,
                        help="two-way EE vehicles above which a station "
                             "counts as an EE station (default 25)")
    parser.add_argument("--allow-hour-fallback", action="store_true",
                        help="allow scoring the dominant vol_h column "
                             "when the hour-ending column is empty "
                             "(default: fail closed)")
    parser.add_argument("--allow-total-fallback", action="store_true",
                        help="allow scoring total_link_volume when no "
                             "hourly columns carry data (default: "
                             "fail closed)")
    parser.add_argument("--out", default="geh",
                        help="output filename prefix")
    args = parser.parse_args(argv)
    if args.diff:
        run_diff(args)
    else:
        run_geh(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
