#!/usr/bin/env python3
"""Synthetic tests for the three-tier EI/IE gateway rebuild.

The network is small enough to reason about by hand: a 12-zone grid,
a divided motorway to the south and another to the north (separate
entry and exit nodes, the way real carriageways work), two-way
primary stubs to the west, a tertiary stub to the east, a
residential cul-de-sac that must not become a gateway, and a
disconnected tertiary pair that must not either. Demand covers a
snapped tier-1 zone, a western zone big enough to fill its nearest
crossing and spill, and a far zone 90 miles south, which also
exercises the spatial grid's brute-force fallback.

Two layers get tested. The gateway module runs directly, where the
loads are easy to check exactly. Then the whole coordinator runs
end to end on synthetic trip tables, because the interesting
failures in this pipeline have always lived at the seams: pseudo
zones reaching input_zone.csv, tier-1 coordinates surviving into
endpoint samples, zone pairs not colliding, and EE coming out the
same as it would have without EI/IE in the build at all.

Run it with:  python -m pytest test_ei_ie_gateways.py -q
or plain:     python test_ei_ie_gateways.py
"""

import csv
import os
import pickle
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ei_ie_gateways

LON0, LAT0 = -76.6, 39.3


def xy(x_mi, y_mi):
    return (LON0 + x_mi / 53.0, LAT0 + y_mi / 69.0)


ZONES = {z: (2 * ((z - 1) % 4), 2 * ((z - 1) // 4)) for z in range(1, 13)}
NODES = {100 + z: (pos, z) for z, pos in ZONES.items()}
NODES.update({
    201: ((3.0, -6.0), 0), 202: ((3.0, -2.0), 0),      # south mwy in
    211: ((3.2, -6.0), 0), 212: ((3.2, -2.0), 0),      # south mwy out
    221: ((3.0, 10.0), 0), 222: ((3.0, 6.0), 0),       # north mwy in
    231: ((3.2, 10.0), 0), 232: ((3.2, 6.0), 0),       # north mwy out
    241: ((-4.0, 2.0), 0), 242: ((-1.5, 2.0), 0),      # west primary
    251: ((-4.0, 5.0), 0), 252: ((-1.5, 5.0), 0),      # west primary 2
    261: ((10.0, 2.0), 0), 262: ((8.0, 2.0), 0),       # east tertiary
    271: ((-4.0, 0.5), 0), 272: ((-1.5, 0.5), 0),      # cul-de-sac
    281: ((-10.0, -10.0), 0), 282: ((-8.0, -10.0), 0),  # disconnected
    300: ((-0.5, 1.0), 0),                              # local street
    290: ((12.0, 6.0), 0), 292: ((9.0, 5.0), 0),       # mwy in, tert out
})

LINKS = []  # (u, v, class, name, lanes, lane_cap)


def _both(u, v, cls="primary", name="", lanes=2, cap=1000):
    LINKS.append((u, v, cls, name, lanes, cap))
    LINKS.append((v, u, cls, name, lanes, cap))


for z, (x, y) in ZONES.items():
    if x < 6:
        _both(100 + z, 101 + z)
    if y < 4:
        _both(100 + z, 104 + z)
_both(300, 101, "residential", lanes=1, cap=800)
_both(300, 105, "residential", lanes=1, cap=800)
LINKS += [
    (201, 202, "motorway", "South Freeway", 3, 1800),
    (202, 102, "motorway", "South Freeway", 3, 1800),
    (102, 212, "motorway", "South Freeway", 3, 1800),
    (212, 211, "motorway", "South Freeway", 3, 1800),
    (221, 222, "motorway", "North Freeway", 3, 1800),
    (222, 110, "motorway", "North Freeway", 3, 1800),
    (110, 232, "motorway", "North Freeway", 3, 1800),
    (232, 231, "motorway", "North Freeway", 3, 1800),
]
_both(241, 242, "primary", "West Road", lanes=1, cap=1000)
_both(242, 105, "primary", "West Road")
_both(251, 252, "primary", "Northwest Road", lanes=2, cap=1000)
_both(252, 109, "primary", "Northwest Road")
_both(261, 262, "tertiary", "East Road", lanes=1, cap=1000)
_both(262, 108, "tertiary", "East Road")
_both(271, 272, "residential", "Quiet Court", lanes=1, cap=800)
_both(272, 101, "residential", "Quiet Court", lanes=1, cap=800)
_both(281, 282, "tertiary", "Nowhere Road", lanes=1, cap=1000)
LINKS += [(290, 292, "motorway", "Mixed Road", 2, 1800),
          (292, 290, "tertiary", "Mixed Road", 1, 1000)]
_both(292, 108, "primary", "Mixed Road")


def write_network(folder):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "input_node.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["node_id", "lon", "lat", "zone_id"])
        for nid, ((x, y), zone) in sorted(NODES.items()):
            lon, lat = xy(x, y)
            w.writerow([nid, "%.7f" % lon, "%.7f" % lat, zone or ""])
    with open(os.path.join(folder, "input_link.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["link_id", "from_node_id", "to_node_id", "length",
                    "free_speed", "speed_limit", "link_type",
                    "link_type_name", "name", "number_of_lanes",
                    "lane_capacity_in_vhc_per_hour", "direction"])
        for i, (u, v, cls, name, lanes, cap) in enumerate(LINKS, 1):
            length = max(ei_ie_gateways.dist_mi(xy(*NODES[u][0]),
                                                xy(*NODES[v][0])), 0.1)
            w.writerow([i, u, v, "%.3f" % length, 40, 40, 1, cls, name,
                        lanes, cap, 1])
    with open(os.path.join(folder, "input_zone.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["zone_id"])
        for z in ZONES:
            w.writerow([z])
    return folder


def leg(window, direction, external_zone, ext_mi, internal=6, n=1):
    return [{"window": window, "direction": direction,
             "external_zone": external_zone, "internal_zone": internal,
             "external_xy": xy(*ext_mi), "external_xy_source": "leg",
             "internal_xy": xy(*ZONES[internal])} for _ in range(n)]


def demand_legs():
    legs = []
    # Tier 1: on the local street west of zone 1.
    legs += leg("peak", "EI", 700, (-0.4, 1.1), n=50)
    legs += leg("peak", "IE", 700, (-0.4, 1.1), n=40)
    # Tier 2 west: 1,000 EI legs whose nearest crossing (241) holds
    # 800 at the 80% target, so 200 have to spill to 251.
    legs += leg("peak", "EI", 710, (-6.0, 2.0), n=1000)
    legs += leg("peak", "IE", 710, (-6.0, 2.0), n=100)
    legs += leg("peak", "EI", 720, (13.0, 2.0), internal=7, n=80)
    # Tier 3: 90 miles south. The grid's ring search gives up long
    # before this, which is the point.
    legs += leg("peak", "EI", 900, (3.0, -90.0), n=60)
    legs += leg("peak", "IE", 900, (3.0, -90.0), n=55)
    legs += leg("warmup", "EI", 700, (-0.4, 1.1), n=20)
    legs += leg("warmup", "EI", 710, (-6.0, 2.0), n=300)
    legs += leg("warmup", "IE", 900, (3.0, -90.0), n=30)
    return legs


def test_grid_far_fallback():
    grid = ei_ie_gateways.Grid({1: xy(0, 0), 2: xy(10, 0)})
    found = grid.nearest(xy(3, -90), k=2)
    assert [pid for _d, pid in found] == [1, 2]
    assert found[0][0] > 80


def test_gateway_assignment():
    tmp = tempfile.mkdtemp()
    try:
        write_network(tmp)
        node_xy = {n: xy(*pos) for n, (pos, _z) in NODES.items()}
        centroids = {z: (100 + z,) + xy(*pos) for z, pos in ZONES.items()}
        legs = demand_legs()
        result = ei_ie_gateways.assign_external_legs(
            legs, node_xy, centroids, os.path.join(tmp, "input_link.csv"),
            existing_zone_ids=list(ZONES) + [2, 10])
        cands = result["candidates"]
        # Topology: divided motorway gives separate entry/exit nodes,
        # two-way stubs serve both, cul-de-sac and disconnected
        # stubs aren't gateways.
        assert cands[201]["entry_cap"] == 5400 and not cands[201]["exit_cap"]
        assert cands[211]["exit_cap"] == 5400 and not cands[211]["entry_cap"]
        assert cands[241]["kind"] == "both"
        assert cands[241]["entry_cap"] == cands[241]["exit_cap"] == 1000
        assert 271 not in cands and 281 not in cands and 282 not in cands
        assert 300 not in cands

        stats = result["stats"]
        peak, warm = stats["per_window"]["peak"], stats["per_window"]["warmup"]
        assert peak["legs"] == 1385 and peak["unplaced"] == 0
        assert peak["tiers"] == {1: 90, 2: 1180, 3: 115}
        assert sum(peak["tiers"].values()) == peak["legs"]
        assert warm["tiers"] == {1: 20, 2: 300, 3: 30}
        assert warm["unplaced"] == 0

        loads = result["loads"]
        # Spilling: the nearest west crossing stops at exactly the
        # 80% target and the rest goes to the next primary stub.
        assert loads[("peak", "EI", 241)] == 800
        assert loads[("peak", "EI", 251)] == 200
        assert loads[("peak", "IE", 241)] == 100
        assert loads[("peak", "EI", 261)] == 80
        # Far legs take the south freeway in the right direction,
        # never a local stub and never the north freeway.
        assert loads[("peak", "EI", 201)] == 60
        assert loads[("peak", "IE", 211)] == 55
        assert ("peak", "EI", 221) not in loads
        assert peak["max_utilization"] <= 0.80 + 1e-9
        assert not peak["over_target"]

        tier1 = [l for l in legs if l["tier"] == 1]
        assert all(l["snapped_node"] == 300 for l in tier1)
        assert all(l["snap_dist_mi"] <= 1.0 for l in tier1)
        # Pseudo zones clear everything that already existed, and
        # each gateway node gets exactly one.
        pseudo = result["pseudo_zones"]
        assert min(pseudo) >= 1000
        gateway_nodes = [r["gateway_node"] for r in pseudo.values()
                         if r["kind"] == "gateway"]
        assert len(gateway_nodes) == len(set(gateway_nodes))
        assert set(gateway_nodes) == {201, 211, 241, 251, 261}
        snapped = [r for r in pseudo.values()
                   if r["kind"] == "snapped_external"]
        assert len(snapped) == 1 and snapped[0]["external_zone"] == 700
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_overflow_still_places_every_leg():
    """A saturated crossing set raises utilization, not a body count."""
    tmp = tempfile.mkdtemp()
    try:
        write_network(tmp)
        node_xy = {n: xy(*pos) for n, (pos, _z) in NODES.items()}
        centroids = {z: (100 + z,) + xy(*pos) for z, pos in ZONES.items()}
        legs = leg("peak", "EI", 710, (-6.0, 2.0), n=20000)
        result = ei_ie_gateways.assign_external_legs(
            legs, node_xy, centroids, os.path.join(tmp, "input_link.csv"),
            existing_zone_ids=list(ZONES))
        peak = result["stats"]["per_window"]["peak"]
        assert peak["unplaced"] == 0 and peak["legs"] == 20000
        assert peak["over_target"], "saturation must be reported"
        assert sum(v for (w, d, _n), v in result["loads"].items()
                   if w == "peak") == 20000
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _write_trips(folder):
    os.makedirs(folder, exist_ok=True)
    cols = ["origin", "originX", "originY", "destination",
            "destinationX", "destinationY", "mode", "departure_time",
            "departure_time_return"]
    files = {name: [] for name in ("IntraflowTrips.csv",
                                   "InflowTrips.csv",
                                   "OutflowTrips.csv")}

    def row(oz, o_mi, dz, d_mi, dep):
        return [oz, o_mi[0] * 1000, o_mi[1] * 1000, dz,
                d_mi[0] * 1000, d_mi[1] * 1000, "autoDriver", dep, "NA"]

    gate = 0
    for dep in (1030, 980):  # peak, warmup
        for oz in ZONES:
            for dz in ZONES:
                if oz == dz:
                    continue
                for _ in range(5):
                    files["IntraflowTrips.csv"].append(
                        row(oz, ZONES[oz], dz, ZONES[dz], dep))
                    gate += 1 if dep == 1030 else 0
    for l in demand_legs():
        dep = 1030 if l["window"] == "peak" else 980
        ext = ((l["external_xy"][0] - LON0) * 53.0,
               (l["external_xy"][1] - LAT0) * 69.0)
        internal = ZONES[l["internal_zone"]]
        if l["direction"] == "EI":
            files["InflowTrips.csv"].append(
                row(l["external_zone"], ext, l["internal_zone"],
                    internal, dep))
        else:
            files["OutflowTrips.csv"].append(
                row(l["internal_zone"], internal, l["external_zone"],
                    ext, dep))
    for name, rows in files.items():
        with open(os.path.join(folder, name), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            w.writerows(rows)
    return gate


def test_end_to_end_rebuild():
    import build_choice_sets
    import rebuild_baltimore_demand_v2 as rebuild

    tmp = tempfile.mkdtemp()
    try:
        network = write_network(os.path.join(tmp, "network"))
        gate = _write_trips(os.path.join(tmp, "trips"))
        ee_pairs = os.path.join(network, "ee_od_pairs_crossing_level.csv")
        with open(ee_pairs, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["from_crossing", "from_zone", "from_node",
                        "from_sector", "to_crossing", "to_zone",
                        "to_node", "to_sector", "straight_line_mi"])
            w.writerow(["S1", 2, 201, "S", "N1", 10, 221, "N", 16])
        out = os.path.join(tmp, "baltimore_files")
        rc = rebuild.main([
            "--trips-dir", os.path.join(tmp, "trips"),
            "--network-dir", network, "--ee-pairs", ee_pairs,
            "--out", out, "--workers", "1", "--halbert-gate", str(gate),
            "--allow-zero-pairs", "--allow-missing-engine-inputs",
            "--endpoint-sample-cap", "100"])
        assert rc == 0

        def rows(*parts):
            with open(os.path.join(out, *parts), newline="") as fh:
                return list(csv.DictReader(fh))

        pseudo = rows("demand", "ei_ie_pseudo_zones.csv")
        pseudo_ids = {int(r["pseudo_zone_id"]) for r in pseudo}
        defined = {int(r["zone_id"])
                   for r in rows("network", "input_zone.csv")}
        assert pseudo_ids <= defined
        assert set(ZONES) <= defined
        assert min(pseudo_ids) >= 1000

        # Tier-1 samples keep both ends; gateway samples fix the
        # gateway node and distribute only the internal end. The
        # 800-leg west zone pair respects the cap of 100 samples,
        # with weights that still sum to the exact leg count.
        samples = rows("demand", "endpoint_samples.csv")
        ei = [r for r in samples if r["category"].startswith("ei_ie")]
        both = [r for r in ei if r["from_lon"] and r["to_lon"]]
        gateway = [r for r in ei if not (r["from_lon"] and r["to_lon"])]
        assert both and gateway
        west = [r for r in ei if r["from_node_id"] == "241"
                and r["category"] == "ei_ie"]
        assert len(west) == 100
        assert abs(sum(float(r["weight"]) for r in west) - 800) < 1e-6

        with open(os.path.join(out, "choice_sets", "choice_sets.pkl"),
                  "rb") as fh:
            choice = pickle.load(fh)
        with open(os.path.join(out, "choice_sets", "ee_choice_sets.pkl"),
                  "rb") as fh:
            ee_choice = pickle.load(fh)
        ei_keys = {k for k in choice if k[0] in pseudo_ids
                   or k[1] in pseudo_ids}
        assert ei_keys
        # No EI/IE zone pair collides with an internal or EE one.
        assert not (ei_keys & set(ee_choice))
        assert all((k[0] in pseudo_ids) != (k[1] in pseudo_ids)
                   for k in ei_keys)
        # Every path under a gateway key starts or ends at that
        # gateway, which is what preserves the capacity-aware loads
        # through agent generation.
        zone_node = {int(r["pseudo_zone_id"]): int(r["gateway_node"])
                     for r in pseudo if r["kind"] == "gateway"}
        for (oz, dz), paths in choice.items():
            if oz in zone_node:
                assert all(p[0] == zone_node[oz] for p in paths)
            if dz in zone_node:
                assert all(p[-1] == zone_node[dz] for p in paths)

        # No EE paths under internal keys. The old union put
        # highway-stub paths under ordinary zone pairs, and guided
        # agents drew them.
        for (oz, dz), paths in choice.items():
            if oz in ZONES and dz in ZONES:
                assert not any(p[0] in (201, 221) or p[-1] in (211, 231)
                               for p in paths), (oz, dz)
        # EE untouched: building the same EE pairs with no EI/IE (or
        # any other demand) in the folder gives the identical EE
        # choice set, and the EE distribution is still the uniform
        # directed construction.
        ee_only_demand = os.path.join(tmp, "ee_only_demand")
        os.makedirs(ee_only_demand)
        result = build_choice_sets.build_all(
            os.path.join(out, "network"), ee_only_demand,
            os.path.join(tmp, "ee_only_choice"),
            os.path.join(tmp, "ee_only_audit"), workers=1,
            ee_pairs_path=os.path.join(out, "audit",
                                       "ee_od_pairs_directed.csv"),
            progress=False)
        assert result["ee_choice"] == ee_choice
        ee_dist = rows("demand", "ee_od_distribution.csv")
        assert len(ee_dist) == 2
        assert all(abs(float(r["share"]) - 0.5) < 1e-12
                   for r in ee_dist)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _assign(legs):
    tmp = tempfile.mkdtemp()
    try:
        write_network(tmp)
        node_xy = {n: xy(*pos) for n, (pos, _z) in NODES.items()}
        centroids = {z: (100 + z,) + xy(*pos) for z, pos in ZONES.items()}
        return ei_ie_gateways.assign_external_legs(
            legs, node_xy, centroids,
            os.path.join(tmp, "input_link.csv"),
            existing_zone_ids=list(ZONES))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_spilling_overflows_locally():
    """The reviewer's shape: 3,000 west legs. The old code sent 600
    to a south freeway 12 miles away at a tidy 80% everywhere."""
    legs = leg("peak", "EI", 710, (-6.0, 2.0), n=3000)
    result = _assign(legs)
    loads = result["loads"]
    assert loads[("peak", "EI", 241)] == 1000   # stepped to 100%
    assert loads[("peak", "EI", 251)] == 2000
    assert ("peak", "EI", 201) not in loads     # no 12-mile spill
    peak = result["stats"]["per_window"]["peak"]
    assert peak["legs_over_target"] == 600
    assert peak["over_target"] and peak["unplaced"] == 0
    assert peak["tier2_max_beyond_nearest_mi"] <= 5.0


def test_nearer_demand_claims_local_capacity():
    """Equal units, one 1.2 mi out and one 4 mi out. Longitude
    order used to hand the crossing to the far group."""
    legs = (leg("peak", "EI", 710, (-8.0, 2.0), n=800)
            + leg("peak", "EI", 711, (-5.2, 2.0), n=800))
    _assign(legs)
    near = [l for l in legs if l["external_zone"] == 711]
    far = [l for l in legs if l["external_zone"] == 710]
    assert all(l["gateway_node"] == 241 for l in near)
    assert all(l["gateway_node"] == 251 for l in far)


def test_tier1_screening_falls_through():
    """Cul-de-sac and disconnected nodes can't take tier-1 legs."""
    legs = (leg("peak", "EI", 730, (-4.1, 0.5), n=50)      # cul-de-sac
            + leg("peak", "EI", 740, (-10.1, -10.0), n=50)  # disconnected
            + leg("peak", "EI", 750, (3.0, -5.8), n=50)     # freeway stub
            + leg("peak", "EI", 700, (-0.4, 1.1), n=50))    # real street
    result = _assign(legs)
    by_zone = {z: [l for l in legs if l["external_zone"] == z]
               for z in (700, 730, 740, 750)}
    assert all(l["tier"] == 1 and l["snapped_node"] == 300
               for l in by_zone[700])
    for z in (730, 740, 750):
        assert all(l["tier"] == 2 and l["snap_fell_through"]
                   for l in by_zone[z]), z
    # The freeway-stub legs use that stub as a capped gateway.
    assert all(l["gateway_node"] == 201 for l in by_zone[750])
    peak = result["stats"]["per_window"]["peak"]
    assert peak["snap_fell_through"] == 150 and peak["unplaced"] == 0
    assert peak["tier1_top_nodes"][0]["node"] == 300
    # Direction-blind class check, while we're here.
    mixed = result["candidates"][290]
    assert mixed["entry_cls"] == "motorway"
    assert mixed["exit_cls"] == "tertiary"


def test_link_reader_matches_engine():
    tmp = tempfile.mkdtemp()
    try:
        path = os.path.join(tmp, "input_link.csv")
        with open(os.path.join(tmp, "input_link_type.csv"), "w",
                  newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["link_type", "type_code",
                        "capacity_adjustment_factor"])
            w.writerow([1, "a", 0.5])
            w.writerow([2, "n", 1])
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["from_node_id", "to_node_id", "length",
                        "number_of_lanes",
                        "lane_capacity_in_vhc_per_hour", "speed_limit",
                        "link_type", "link_type_name", "mode_code",
                        "direction"])
            w.writerow([1, 2, 1, 2, 1000, 40, 1, "primary", "", 1])
            w.writerow([1, 2, 1, 9, 1000, 40, 1, "primary", "", 1])  # dup
            w.writerow([2, 3, 1, 0, 1000, 40, 1, "primary", "", 1])  # lanes
            w.writerow([3, 4, 1, 1, 0, 40, 1, "primary", "", 1])     # cap
            w.writerow([4, 5, 1, 1, 1000, 0, 1, "primary", "", 1])   # speed
            w.writerow([5, 6, 1, 1, 1000, 40, 1, "primary", "w", 1])
            w.writerow([6, 7, 1, 1, 1000, 40, 2, "primary", "", 1])
        out, _ins, stats = ei_ie_gateways.read_links(path)
        assert stats["usable"] == 1 and stats["duplicates"] == 1
        assert stats["engine_skipped"] == 5
        assert out[1][0]["cap"] == 1000  # 2 x 1000 x 0.5 adjustment
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_engine_accepts_defined_pseudo_zones():
    """The load-bearing check for the keying decision.

    PySim's agent reader mirrors DTALite's Agent.cpp, including the
    silent skip for a zone that input_zone.csv doesn't define. This
    loads (it doesn't simulate) one agent under a defined pseudo
    zone and one under an undefined zone, and checks that exactly
    the defined one survives. Skipped when the runner isn't beside
    this folder.
    """
    runner = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "wholerunner_baltimore")
    if not os.path.isdir(os.path.join(runner, "pysim")):
        print("skip: wholerunner_baltimore/pysim not found")
        return
    sys.path.insert(0, runner)
    from pysim.network import World

    tmp = tempfile.mkdtemp()
    try:
        write_network(tmp)
        with open(os.path.join(tmp, "input_zone.csv"), "a",
                  newline="") as fh:
            csv.writer(fh).writerow([1000])
        files = {
            "input_link_type.csv": [["link_type", "link_type_name",
                                     "type_code"],
                                    [1, "road", "a"]],
            "input_demand_type.csv": [["demand_type", "avg_VOT"],
                                      [1, 10]],
            "input_activity_location.csv": (
                [["zone_id", "node_id", "external_OD_flag"]]
                + [[z, 100 + z, 0] for z in ZONES]),
            "input_demand_file_list.csv": [
                ["file_sequence_no", "file_name", "format_type",
                 "start_time_in_min", "end_time_in_min"],
                [1, "input_agent.csv", "agent_csv", 960, 1200]],
            "input_agent.csv": [
                ["agent_id", "tour_id", "from_zone_id", "to_zone_id",
                 "from_origin_node_id", "to_destination_node_id",
                 "departure_time_in_min", "demand_type", "PCE",
                 "information_type", "vehicle_age",
                 "path_node_sequence", "vehicle_type",
                 "pricing_type", "value_of_time"],
                [1, 1, 1000, 6, 201, 106, 1030, 1, 1, 1, 0,
                 "201;202;102;106;", 1, 0, 10],
                [2, 2, 1001, 6, 201, 106, 1030, 1, 1, 1, 0,
                 "201;202;102;106;", 1, 0, 10],
                [3, 3, 6, 1000, 106, 211, 1030, 1, 1, 1, 0,
                 "106;102;212;211;", 1, 0, 10]],
        }
        for name, rows in files.items():
            with open(os.path.join(tmp, name), "w", newline="") as fh:
                csv.writer(fh).writerows(rows)
        world = World(tmp)
        world.read_inputs()
        assert sorted(world.vehicles) == [1, 3], sorted(world.vehicles)
        assert world.vehicles[1].origin_zone == 1000
        assert world.vehicles[3].dest_zone == 1000
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_grid_far_fallback()
    print("grid fallback ok")
    test_gateway_assignment()
    print("gateway assignment ok")
    test_overflow_still_places_every_leg()
    print("overflow ok")
    test_spilling_overflows_locally()
    test_nearer_demand_claims_local_capacity()
    test_tier1_screening_falls_through()
    test_link_reader_matches_engine()
    print("reviewer-shape tests ok")
    test_end_to_end_rebuild()
    print("end-to-end rebuild ok")
    test_engine_accepts_defined_pseudo_zones()
    print("engine zone test ok")
