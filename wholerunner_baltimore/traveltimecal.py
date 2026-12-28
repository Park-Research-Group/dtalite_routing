import bisect

import numpy as np
import os
_VERBOSE = os.environ.get('DTALITE_VERBOSE') == '1'
def _vprint(*a, **k):
    if _VERBOSE:
        print(*a, **k)

# TD lookup counters (fixB certain): exact-timestamp hits, free-flow
# fallbacks, non-finite TD values rejected, duplicate rows dropped
# (first row wins, matching the link_lookup convention elsewhere).
TD_STATS = {"hits": 0, "bin_hits": 0, "misses": 0,
            "nonfinite": 0, "duplicate_rows": 0}

def td_hit_stats():
    """Copy of the TD lookup counters, with the hit rate."""
    out = dict(TD_STATS)
    total = out["hits"] + out.get("bin_hits", 0) + out["misses"]
    out["hit_rate"] = ((out["hits"] + out.get("bin_hits", 0)) / total
                       if total else None)
    return out

def _first_wins_map(rows, key_fn, val_fn):
    out = {}
    for row in rows:
        if not np.all(np.isfinite(np.asarray(row[:4], dtype=float))):
            TD_STATS["nonfinite"] += 1
            continue
        key = key_fn(row)
        if key in out:
            TD_STATS["duplicate_rows"] += 1
            continue
        out[key] = val_fn(row)
    return out

def build_td_bin_index(tdlink_map):
    """Bin-aware index over a {(ts, from, to): tt} TD map.

    LinkTDMOE timestamps are bin starts (aggregation 1/10/300 min).
    Exact-minute lookup misses every minute inside a coarse bin and
    silently falls back to free-flow; the containing bin is the
    observed value for that minute. Returns
    ({(from, to): (starts, values)}, width) where width is the
    smallest positive gap between distinct bin starts in the map
    (None when there is a single bin start, whose bin is taken to
    contain every t >= start). A t before the first bin start, or at
    or after start+width of the last bin, has no containing bin.
    """
    per_link = {}
    starts_all = set()
    for (ts, a, b), val in tdlink_map.items():
        if val is None or not np.isfinite(val):
            continue
        per_link.setdefault((a, b), []).append((int(ts), float(val)))
        starts_all.add(int(ts))
    index = {}
    for link, rows in per_link.items():
        rows.sort()
        index[link] = ([r[0] for r in rows], [r[1] for r in rows])
    ordered = sorted(starts_all)
    gaps = [y - x for x, y in zip(ordered[:-1], ordered[1:]) if y > x]
    width = min(gaps) if gaps else None
    return index, width


def td_bin_lookup(bin_index, t, a, b):
    """Containing-bin travel time for link (a, b) at minute t, or None."""
    if bin_index is None:
        return None
    index, width = bin_index
    entry = index.get((a, b))
    if entry is None:
        return None
    starts, values = entry
    i = bisect.bisect_right(starts, int(np.floor(t))) - 1
    if i < 0:
        return None
    if width is not None and t >= starts[i] + width:
        return None
    return values[i]


def traveltimecal(timestamp, TDlink, path, length_data, gas, itr, empty):

    if not hasattr(traveltimecal, 'tdlink_map'):
        traveltimecal.tdlink_map = {}

    sque = path.split(';')
    index = [int(x) for x in sque if x.strip() != '']

    total_time = 0
    fuelcost = 0

    if empty == 1:
        for i in range(len(index) - 1):
            from_node = index[i]
            to_node = index[i + 1]

            po = np.where(
                (length_data[:, 0] == from_node) &
                (length_data[:, 1] == to_node)
            )[0]

            if len(po) > 0:
                row = po[0]
                total_time += (
                    length_data[row, 2] /
                    length_data[row, 3] * 60
                )
                fuelcost += (
                    length_data[row, 2] / 32 * gas
                )
    else:
        if len(traveltimecal.tdlink_map) == 0 or itr == 1:
            _vprint("  Building TDLink hash map...")

            traveltimecal.tdlink_map = {}

            for r in range(TDlink.shape[0]):
                if not np.all(np.isfinite(TDlink[r, :4])):
                    TD_STATS["nonfinite"] += 1
                    continue
                key = (
                    f"{int(TDlink[r, 2])}_"
                    f"{int(TDlink[r, 0])}_"
                    f"{int(TDlink[r, 1])}"
                )
                if key in traveltimecal.tdlink_map:
                    TD_STATS["duplicate_rows"] += 1
                    continue
                traveltimecal.tdlink_map[key] = TDlink[r, 3]

            _vprint(
                f"  Hash Map created with "
                f"{len(traveltimecal.tdlink_map)} entries"
            )

        m = 0
        tt = []
        fcost = []

        for i in range(len(index) - 1):
            from_node = index[i]

            to_node = index[i + 1]

            key = f"{int(np.floor(timestamp + m))}_{from_node}_{to_node}"

            if key in traveltimecal.tdlink_map:
                TD_STATS["hits"] += 1
                travel_time = traveltimecal.tdlink_map[key]
            else:
                TD_STATS["misses"] += 1

                po = np.where(
                    (length_data[:, 0] == from_node) & 
                    (length_data[:, 1] == to_node)
                )[0]

                if len(po) > 0:
                    row = po[0]
                    travel_time = (
                        length_data[row, 2] / 
                        length_data[row, 3] * 60
                    )

                else:
                    travel_time = 1

            tt.append(travel_time)
            m += travel_time

            po = np.where(
                (length_data[:, 0] == from_node) &
                (length_data[:, 1] == to_node)
            )[0]

            if len(po) > 0:
                row = int(po[0])

                length_val = float(length_data[row, 2])
                speed = length_val / travel_time * 60

                if speed > 40:
                    fe = 32
                elif speed < 25:
                    fe = 22
                else:
                    fe = 27

                fcost.append(length_val / fe * gas)

            else:
                fcost.append(0)

        total_time = sum(tt)
        fuelcost = sum(fcost)

    return total_time, fuelcost


def traveltimecal_fast(timestamp, TDlink, path, length_data, gas, itr, empty):
    """
    Optimized travel time and fuel cost calculation.

    Parameters
    ----------
    timestamp : float
        Departure time.

    TDlink : ndarray
        Columns:
        [from_node, to_node, time_period, travel_time]

    path : str
        Example: "1;2;3;4"

    length_data : ndarray
        Columns:
        [from_node, to_node, length, freeflow_speed]

    gas : float
        Fuel price.

    itr : int
        Iteration number.

    empty : int
        1 = Free-flow conditions
        0 = Time-dependent conditions

    Returns
    -------
    total_time : float
        Total travel time (minutes)

    fuelcost : float
        Total fuel cost
    """

    # --------------------------------------------------
    # Persistent lookup tables
    # --------------------------------------------------
    if not hasattr(traveltimecal_fast, "tdlink_map"):
        traveltimecal_fast.tdlink_map = {}

    if not hasattr(traveltimecal_fast, "length_map"):
        traveltimecal_fast.length_map = {}

    # --------------------------------------------------
    # Build lookup tables on first iteration
    # --------------------------------------------------
    if itr == 1 or len(traveltimecal_fast.tdlink_map) == 0:

        _vprint("Building TDlink lookup table...")

        traveltimecal_fast.tdlink_map = {}

        traveltimecal_fast.tdlink_map = _first_wins_map(
            TDlink,
            lambda row: (int(row[2]), int(row[0]), int(row[1])),
            lambda row: float(row[3]))

        traveltimecal_fast.td_bin_index = build_td_bin_index(
            traveltimecal_fast.tdlink_map)
        _vprint(
            f"✓ TDlink lookup table created with "
            f"{len(traveltimecal_fast.tdlink_map):,} entries"
        )

        _vprint("Building length lookup table...")

        traveltimecal_fast.length_map = {}

        traveltimecal_fast.length_map = _first_wins_map(
            length_data,
            lambda row: (int(row[0]), int(row[1])),
            lambda row: (float(row[2]), float(row[3])))

        _vprint(
            f"✓ Length lookup table created with "
            f"{len(traveltimecal_fast.length_map):,} entries"
        )

    # --------------------------------------------------
    # Parse path
    # --------------------------------------------------
    nodes = [
        int(x)
        for x in path.split(";")
        if x.strip() != ""
    ]

    total_time = 0.0
    fuelcost = 0.0

    # ==================================================
    # Free-flow calculation
    # ==================================================
    if empty == 1:

        for i in range(len(nodes) - 1):

            from_node = nodes[i]
            to_node = nodes[i + 1]

            link_info = traveltimecal_fast.length_map.get(
                (from_node, to_node)
            )

            if link_info is None:
                continue

            link_length, freeflow_speed = link_info

            travel_time = (
                link_length /
                freeflow_speed *
                60
            )

            total_time += travel_time

            fuelcost += (
                link_length / 32.0 * gas
            )

        return total_time, fuelcost

    # ==================================================
    # Time-dependent calculation
    # ==================================================
    elapsed_time = 0.0

    for i in range(len(nodes) - 1):

        from_node = nodes[i]
        to_node = nodes[i + 1]

        link_key = (from_node, to_node)

        link_info = traveltimecal_fast.length_map.get(link_key)

        # ------------------------------------------
        # Get travel time
        # ------------------------------------------
        td_key = (
            int(np.floor(timestamp + elapsed_time)),
            from_node,
            to_node
        )

        if td_key in traveltimecal_fast.tdlink_map:
            TD_STATS["hits"] += 1
            travel_time = traveltimecal_fast.tdlink_map[td_key]
        elif td_bin_lookup(getattr(traveltimecal_fast, "td_bin_index", None),
                           td_key[0], from_node, to_node) is not None:
            TD_STATS["bin_hits"] += 1
            travel_time = td_bin_lookup(
                traveltimecal_fast.td_bin_index, td_key[0],
                from_node, to_node)
        else:
            TD_STATS["misses"] += 1

            # Fallback to free-flow time
            if link_info is not None:

                link_length, freeflow_speed = link_info

                travel_time = (
                    link_length /
                    freeflow_speed *
                    60
                )

            else:

                # Same as MATLAB fallback
                travel_time = 1.0

        total_time += travel_time
        elapsed_time += travel_time

        # ------------------------------------------
        # Fuel cost
        # ------------------------------------------
        if link_info is not None:

            link_length, _ = link_info

            actual_speed = (
                link_length /
                travel_time *
                60
            )

            if actual_speed > 40:
                fuel_efficiency = 32

            elif actual_speed < 25:
                fuel_efficiency = 22

            else:
                fuel_efficiency = 27

            fuelcost += (
                link_length /
                fuel_efficiency *
                gas
            )

    return total_time, fuelcost

def traveltimecal_fastv2(timestamp, TDlink, path, length_data, gas, itr, empty):

    # The TD-link table is re-read after every DTALite run, so the lookup
    # caches must be rebuilt whenever a different table object is passed
    # in. Object identity keeps repeated calls with the same table fast
    # while preventing stale travel times from leaking across iterations.
    if (
        getattr(traveltimecal_fastv2, '_tdlink_ref', None) is not TDlink
        or getattr(traveltimecal_fastv2, '_length_ref', None) is not length_data
    ):
        traveltimecal_fastv2._tdlink_ref = TDlink
        traveltimecal_fastv2._length_ref = length_data

        _vprint('Building TDLink cache...')

        traveltimecal_fastv2.tdlink_map = _first_wins_map(
            TDlink,
            lambda row: (int(row[2]), int(row[0]), int(row[1])),
            lambda row: float(row[3]))

        traveltimecal_fastv2.td_bin_index = build_td_bin_index(
            traveltimecal_fastv2.tdlink_map)
        _vprint(f"TDLink entries = ")
        _vprint(f"{len(traveltimecal_fastv2.tdlink_map):,}")

        _vprint('Building length cache ...')

        traveltimecal_fastv2.length_map = _first_wins_map(
            length_data,
            lambda row: (int(row[0]), int(row[1])),
            lambda row: (float(row[2]), float(row[3])))

        _vprint('Length entries = ')
        _vprint(f"{len(traveltimecal_fastv2.length_map):,}")

        traveltimecal_fastv2.path_result_cache = {}

    if not hasattr(traveltimecal_fastv2, 'path_cache'):
        traveltimecal_fastv2.path_cache = {}

    if path not in traveltimecal_fastv2.path_cache:

        nodes = tuple(
            int(x)
            for x in path.split(';')
            if x.strip()
        )

        links = list(
            zip(nodes[:-1], nodes[1:])
        )

        traveltimecal_fastv2.path_cache[path] = (nodes, links)

    nodes, links = (
        traveltimecal_fastv2.path_cache[path]
    )

    cache_key = (float(timestamp), path, empty)

    if cache_key in traveltimecal_fastv2.path_result_cache:
        return traveltimecal_fastv2.path_result_cache[cache_key]

    total_time = 0.0
    fuelcost = 0.0

    if empty == 1:
        for from_node, to_node in links:

            link_info = (
                traveltimecal_fastv2.length_map.get((from_node, to_node))
            )

            if link_info is None:
                continue

            length, speed = link_info

            travel_time = (length / speed * 60)

            total_time += travel_time

            fuelcost += (
                length / 32 * gas
            )

        result = (
            total_time, fuelcost
        )

        traveltimecal_fastv2.path_result_cache[cache_key] = result

        return result

    elapsed_time = 0.0

    for from_node, to_node in links:
        link_info = (
            traveltimecal_fastv2.length_map.get((from_node, to_node))
        )

        td_key = (
            int(np.floor(timestamp + elapsed_time)),
            from_node,
            to_node
        )

        travel_time = (
            traveltimecal_fastv2.tdlink_map.get(td_key)
        )
        if travel_time is not None and np.isfinite(travel_time):
            TD_STATS["hits"] += 1
        else:
            if travel_time is not None:
                TD_STATS["nonfinite"] += 1
            travel_time = td_bin_lookup(
                getattr(traveltimecal_fastv2, "td_bin_index", None),
                td_key[0], from_node, to_node)
            if travel_time is not None:
                TD_STATS["bin_hits"] += 1
            else:
                TD_STATS["misses"] += 1

        if travel_time is None:
            if link_info is not None:
                length, speed = link_info

                travel_time = (
                    length / speed * 60
                )

            else:

                travel_time = 1

        total_time += travel_time
        elapsed_time += travel_time

        if link_info is not None:
            link_length = link_info[0]

            actual_speed = (
                link_length / travel_time * 60
            )

            if actual_speed > 40:
                mpg = 32
            elif actual_speed < 25:
                mpg = 22
            else:
                mpg = 27

            fuelcost += (
                link_length / mpg * gas
            )

    result = (total_time, fuelcost)

    traveltimecal_fastv2.path_result_cache[cache_key] = result

    return result


def calculate_path_result_guarded(path_nodes, departure_time, length_map,
                                  tdlink_map, gas=3.0, path_result_cache=None,
                                  td_bin_index=None):
    """
    Time-dependent path travel time and fuel cost, guarded against bad
    TD-link entries.

    Shared by ``realtimeassignment.comrealtimeassignment`` and
    ``realtimeassignment.realtimeassignment_fast`` so both evaluate a
    path at a departure time the same way.

    Walks the path link by link, looking each link up at
    ``floor(departure_time + elapsed)`` in the TD-link table. A missing
    or non-finite TD-link entry -- or a zero/negative one -- falls back
    to the free-flow time (``length / speed_limit * 60``), or 1.0 minute
    when the link has no usable static data. The guards keep a literal
    0.0 TD entry from raising ``ZeroDivisionError`` in the fuel-cost
    calculation and stop NaNs from propagating into route attributes.

    Parameters
    ----------
    path_nodes : tuple of int
        Node sequence of the path, e.g. ``(1, 2, 3)``.

    departure_time : float
        Path departure time in minutes.

    length_map : dict
        ``(from_node, to_node) -> (link_length, speed_limit)``.

    tdlink_map : dict
        ``(time_minute, from_node, to_node) -> travel_time``.

    gas : float
        Fuel price.

    path_result_cache : dict or None
        Optional per-table result cache, keyed by
        ``(floor(departure_time), path_nodes)``. The caller owns it and
        must drop it when the TD-link table changes.

    Returns
    -------
    (total_time, fuel_cost) : tuple of float
    """
    if path_result_cache is None:
        path_result_cache = {}
    if td_bin_index is None:
        # Callers with a big table should build once via
        # build_td_bin_index and pass it; building here is correct
        # but O(table) per call.
        td_bin_index = build_td_bin_index(tdlink_map)

    cache_key = (int(np.floor(departure_time)), path_nodes)

    cached_result = path_result_cache.get(cache_key)
    if cached_result is not None:
        return cached_result

    total_time = 0.0
    fuel_cost = 0.0

    for from_node, to_node in zip(path_nodes[:-1], path_nodes[1:]):
        link_info = length_map.get((from_node, to_node))

        current_time = int(
            np.floor(float(departure_time) + total_time)
        )

        travel_time = tdlink_map.get(
            (current_time, from_node, to_node)
        )
        if travel_time is not None and np.isfinite(travel_time):
            TD_STATS["hits"] += 1
        else:
            if travel_time is not None:
                TD_STATS["nonfinite"] += 1
            travel_time = td_bin_lookup(td_bin_index, current_time,
                                        from_node, to_node)
            if travel_time is not None:
                TD_STATS["bin_hits"] += 1
            else:
                TD_STATS["misses"] += 1

        if travel_time is None or not np.isfinite(travel_time):
            if link_info is None:
                travel_time = 1.0
            else:
                link_length, speed_limit = link_info

                if speed_limit > 0:
                    travel_time = (
                        link_length / speed_limit * 60.0
                    )
                else:
                    travel_time = 1.0

        travel_time = float(travel_time)

        # Protect the speed and fuel calculations from zero or
        # negative TD-link travel times.
        if travel_time <= 0:
            if link_info is not None and link_info[1] > 0:
                travel_time = (
                    link_info[0] / link_info[1] * 60.0
                )
            else:
                travel_time = 1.0

        total_time += travel_time

        if link_info is not None:
            link_length = link_info[0]
            actual_speed = link_length / travel_time * 60.0

            if actual_speed > 40.0:
                mpg = 32.0
            elif actual_speed < 25.0:
                mpg = 22.0
            else:
                mpg = 27.0

            fuel_cost += link_length / mpg * gas

    result = (total_time, fuel_cost)
    path_result_cache[cache_key] = result
    return result
