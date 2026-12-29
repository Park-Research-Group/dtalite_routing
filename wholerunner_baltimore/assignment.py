import numpy as np
import warnings
import weakref

import netconfig

import engine as _engine_mod
# Suppress the divide-by-zero RuntimeWarning in the member utility tournament
# (assignment.py bscale computation). meanstd2's std row has a zero at index 3;
# MATLAB does the same division silently and gets Inf too -- behavior matches.
warnings.filterwarnings("ignore", category=RuntimeWarning,
                         message="divide by zero*")
try:
    from progress import dtalite_kwargs as _dtalite_kw, kill_dtalite_leftovers, dtalite_timeout as _dtalite_timeout, check_dtalite_outputs, clear_stale_outputs
except ImportError:
    def _dtalite_kw():
        return {}
    def _dtalite_timeout():
        # progress.py is staged into every sandbox, so this is a
        # last resort; keep its budgets anyway rather than capping a
        # Baltimore call at the Sioux Falls number.
        _raw = os.environ.get("DTALITE_CALL_TIMEOUT_S")
        if _raw:
            try:
                if float(_raw) > 0:
                    return float(_raw)
            except ValueError:
                pass
        try:
            return 7200 if netconfig.is_baltimore() else 900
        except Exception:
            return 900
    def check_dtalite_outputs(label, log_path, since=None):
            """Fail loud when DTALite exits 0 but leaves empty outputs.
            DTALite's g_ProgramStop() exits 0 mid-assignment, so a zero exit
            code does NOT mean the run completed: the step-0 truncation leaves
            0-byte outputs and only the MOE writers (which never ran) would
            have filled them. Catch that here, at the call site, instead of
            letting a later pandas read die with a context-free EmptyDataError.
            """
            for _name in ("output_agent.csv", "output_LinkTDMOE.csv"):
                _path = os.path.join("DTALite_Files", _name)
                _has_row = False
                if os.path.exists(_path) and os.path.getsize(_path) > 0:
                    with open(_path, "rb") as _fh:
                        if _fh.readline().strip():
                            for _line in _fh:
                                if _line.strip().strip(b","):
                                    _has_row = True
                                    break
                if not _has_row:
                    raise RuntimeError(
                        "DTALite wrote an empty/header-only %s after %s. The "
                        "exe exits 0 even when it stops mid-assignment, so "
                        "this means the run stopped early -- see %s for the "
                        "exe's own stop message."
                        % (_name, label, log_path)
                    )
                if since is not None and \
                        os.path.getmtime(_path) < since - 2:
                    raise RuntimeError(
                        "DTALite left a stale %s after %s (mtime predates "
                        "the call) -- see %s." % (_name, label, log_path))
    def clear_stale_outputs(data_dir="DTALite_Files"):
        import glob as _glob
        for _p in _glob.glob(os.path.join(data_dir, "output_*.csv")):
            try:
                os.remove(_p)
            except FileNotFoundError:
                continue
            except OSError as _exc:
                raise OSError(
                    "could not delete stale DTALite output %s: %s; "
                    "refusing to run" % (_p, _exc))

import pandas as pd

from scipy.io import loadmat, savemat

from scipy.sparse import csr_matrix

from pathlib import Path

import subprocess

import pickle

import csv

import os

from traveltimecal import traveltimecal, traveltimecal_fast, traveltimecal_fastv2, td_hit_stats

from realtimeassignment import comrealtimeassignment, realtimeassignment_fast

import time

import resource_profiler



def sanitize_dtalite_csv(path):

    """

    DTALite.exe appends a stray trailing comma to the data rows of the CSVs

    it writes, producing ragged files (e.g. a 24-column header with 25-column

    rows) that pandas' strict ``usecols`` parsing rejects with

    ``ValueError: zip() argument 2 is shorter than argument 1``.



    Drop trailing empty fields beyond the header width so the file parses

    cleanly.  Quoting-aware (uses the csv module); only removes *empty*

    trailing fields, so legitimate data is never touched.  No-op when the

    file is already well-formed.

    """

    # Streamed, because output_agent.csv reached 2.6 GB at Baltimore
    # scale and list(csv.reader(f)) held every row of it as Python
    # strings, several times the file size, right after a DTALite call
    # had already pushed the box toward swap.  The rows go to a
    # temporary file in the same directory and only replace the
    # original when something actually changed, so a well-formed file
    # keeps its exact bytes and timestamp, and a failure halfway
    # through can't leave a truncated output behind.  The row
    # transformation and the csv.writer settings are the old ones, so a
    # changed file comes out byte for byte as it did before.
    import tempfile
    folder = os.path.dirname(os.path.abspath(path))
    tmp_path = None
    try:
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                return
            ncols = len(header)
            changed = False
            with tempfile.NamedTemporaryFile(
                    "w", newline="", encoding="utf-8", dir=folder,
                    prefix=".sanitize-", suffix=".csv",
                    delete=False) as out:
                tmp_path = out.name
                writer = csv.writer(out)
                for row in _chain_first(header, reader):
                    while len(row) > ncols and row[-1] == "":
                        row = row[:-1]
                        changed = True
                    writer.writerow(row)
        if changed:
            os.replace(tmp_path, path)
            tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _chain_first(first, rest):
    yield first
    yield from rest




def sanitize_dtalite_outputs():

    """

    Normalize every ``DTALite_Files/output_*.csv`` after a DTALite.exe run

    (see ``sanitize_dtalite_csv``).  Call this after each

    ``subprocess.run(... DTALite.exe ...)`` so downstream ``pd.read_csv``

    calls see well-formed files -- in serial runs and in parallel sandboxes

    alike (paths are cwd-relative, so they resolve inside ``RunX/`` there).

    """

    d = "DTALite_Files"

    for name in sorted(os.listdir(d)):

        if name.startswith("output_") and name.endswith(".csv"):

            sanitize_dtalite_csv(os.path.join(d, name))





#Need input_agent.csv, output_agent.csv

#Need Each iteration.csv, iteration_LinkTDMOE.csv



# Module-level cache for static route arrays (v27).
# route_length, nc, and link_lookup depend only on the choice set and
# network (not on iteration). Computing them takes ~13 min for Baltimore
# (115k path string parses). Cache across assignment() calls.
_static_route_cache = None
_static_route_cache_key = None
_static_route_variants = {}
_static_route_choiceset = None   # weakref to the cached choice set

# Frozen background traffic (v1.2). Halbert's MATLAB convention
# (msa_baseline_v3_noKB.m): agent-ID bands classify background traffic.
# Internal agents have ID < 60,000,000; EE (external/external
# through-trip) agents are 60,000,000-69,999,999; warmup agents are
# >= 70,000,000. Background agents stay on their given paths (frozen),
# are never re-routed or tournamented, and are excluded from internal
# stats (satisfaction, vehicle-hours) while still contributing to link
# volumes/congestion via DTALite. Sioux Falls agent IDs are all
# < 60,000,000, so these guards are no-ops there.
BACKGROUND_ID_MIN = 60000000
WARMUP_ID_MIN = 70000000


def is_background_agent(agent_id):
    """True for EE and warmup (background) agents, by ID band."""
    try:
        return int(float(agent_id)) >= BACKGROUND_ID_MIN
    except (TypeError, ValueError):
        return False


def agent_band(agent_id):
    """'internal', 'ee', or 'warmup', by Halbert's ID bands."""
    try:
        aid = int(float(agent_id))
    except (TypeError, ValueError):
        return "internal"
    if aid >= WARMUP_ID_MIN:
        return "warmup"
    if aid >= BACKGROUND_ID_MIN:
        return "ee"
    return "internal"


def count_agent_bands(agent_ids):
    """(n_int, n_ee, n_wu) counts by ID band (Halbert: n_int_c / n_ee_c / n_wu_c)."""
    n_int = n_ee = n_wu = 0
    for aid in agent_ids:
        band = agent_band(aid)
        if band == "warmup":
            n_wu += 1
        elif band == "ee":
            n_ee += 1
        else:
            n_int += 1
    return n_int, n_ee, n_wu


# Pricing/tournament counters (fixB certain): non-finite observed
# travel times filtered out of route pricing, non-finite prices,
# agents with no available route, non-finite tournament values.
# Counting and filtering poisoned values only; finite inputs price
# and tournament exactly as before.
PRICING_COUNTERS = {"nonfinite_observed": 0, "nonfinite_price": 0,
                    "available_zero": 0, "nonfinite_ojvalue": 0}


def _finite_observed(values):
    """Observed travel times with NaN/inf removed (counted)."""
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    PRICING_COUNTERS["nonfinite_observed"] += int(arr.size - finite.size)
    return finite


def _check_price(tt_val, fc_val, where):
    if not (np.isfinite(tt_val) and np.isfinite(fc_val)):
        PRICING_COUNTERS["nonfinite_price"] += 1
        raise RuntimeError(
            "non-finite route price at %s: tt=%r fuel=%r; refusing to "
            "tournament on poisoned attributes" % (where, tt_val, fc_val))
    return tt_val, fc_val


def _pref_uid(user, i, weights):
    """0-based weights row for agent row i, bounds-checked.

    pref is 1-based; pref=0 used to wrap to the last weights row and
    pref>len(weights) raised a bare IndexError mid-tournament."""
    pref = int(user[i, 1])
    if pref < 1 or pref > len(weights):
        raise ValueError(
            "preference id %d for agent row %d outside 1..%d "
            "(weights rows)" % (pref, i, len(weights)))
    return pref - 1


def _assert_id_alignment(ids, inputagent, label):
    """Agent IDs in a DTALite output must align with the input rows.

    Pricing joins output rows to input rows by position (agentOD and
    user are row-indexed), so a reordered/short output silently prices
    one agent with another's observations. Fail instead."""
    expected = [int(float(r[0])) for r in inputagent]
    got = [int(float(v)) for v in ids]
    if got != expected:
        n_common = min(len(got), len(expected))
        first = next((k for k in range(n_common)
                      if got[k] != expected[k]), n_common)
        raise RuntimeError(
            "%s agent IDs do not align with inputagent: %d output "
            "rows vs %d input rows, first mismatch at row %d "
            "(output %s vs input %s)"
            % (label, len(got), len(expected), first,
               got[first] if first < len(got) else None,
               expected[first] if first < len(expected) else None))


def _log_pricing_counters(where):
    print("  [pricing] %s counters=%s td=%s"
          % (where, dict(PRICING_COUNTERS), td_hit_stats()), flush=True)


def _ojvalue_dataset2(diff, wrow, meanstd2, intercept=0.0):
    """Dataset-2 standardized tournament value (fixB comprehensive).

    meanstd2's std row has a zero at index 3 (fuel cost): the old
    (diff-mean)/0 produced inf (or NaN for 0/0), so the fuel term --
    with a nonzero mean -- decided or poisoned every dataset-2
    comparison regardless of the other attributes. A zero-std
    attribute carries no standardization scale, so its term is
    dropped (contributes 0) instead of dividing by zero."""
    diff = np.asarray(diff, dtype=float)
    means = np.asarray(meanstd2[0, :], dtype=float)
    stds = np.asarray(meanstd2[1, :], dtype=float)
    bscale = np.zeros_like(diff)
    nz = stds != 0
    bscale[nz] = (diff[nz] - means[nz]) / stds[nz]
    return float(np.sum(bscale * np.asarray(wrow, dtype=float)) + intercept)


def _choice_from_ojvalue(ojvalue):
    """Tournament choice by sign: 0 (challenger) iff ojvalue < 0.

    For finite ojvalue this is exactly abs(oj-1) > abs(oj+1). The
    sign form also decides +-inf correctly; NaN (poisoned attributes
    upstream) keeps the champion (choice 1) instead of the old
    abs() comparison's accidental outcome."""
    return 0 if ojvalue < 0 else 1


def _route_values(path, link_lookup, link_lengths, max_node):
    """Route length and link count for one path, in each caller's flavour.

    Returns (length, nc, com_nc, fixed_length).  The three assignment
    functions grew slightly different copies of this computation, and
    the differences are worth keeping exactly rather than smoothing
    over:

    - _assignment_impl and fixedcomassignment leave nc at 0 for a path
      with fewer than two nodes.  comassignment sets nc = len(nodes) - 1
      unconditionally, so a path holding no nodes at all (";" or spaces)
      gets -1 there.
    - fixedcomassignment only counts a link when both endpoints sit in
      1..max_node, a leftover from csr_matrix indexing.  Every real node
      id does, but a link table holding a 0 or negative id would price
      differently without the guard.

    Duplicate directed links keep the first row in every flavour,
    because link_lookup is built that way and all three now share it.
    comassignment used to take idx[0] of a mask over the whole link
    table, which is the same first row, just found by scanning 297,732
    links for every link of every route.
    """
    nodes = [int(x) for x in str(path).split(';') if x.strip()]
    if len(nodes) < 2:
        return 0.0, 0, len(nodes) - 1, 0.0
    total = 0.0
    fixed_total = 0.0
    for n1, n2 in zip(nodes[:-1], nodes[1:]):
        idx = link_lookup.get((n1, n2), 0)
        if idx:
            length = link_lengths[idx - 1, 2]
            total += length
            if 0 < n1 <= max_node and 0 < n2 <= max_node:
                fixed_total += length
    return total, len(nodes) - 1, len(nodes) - 1, fixed_total


def _get_static_route_arrays(choiceset, row_idx, col_idx, link_lengths):
    """Compute (link_lookup, route_length, nc) once, cache by choice set.

    The comassignment and fixedcomassignment variants come out of the
    same pass and live in _static_route_variants, so neither function
    re-parses the choice set when it runs at the end of a bigloop.
    Identical path strings are parsed once: slot multiplicity means a
    Baltimore choice set holds far fewer distinct paths than slots, and
    the strings are shared objects besides.
    """
    global _static_route_cache, _static_route_cache_key
    global _static_route_variants, _static_route_choiceset
    # Identity decides the hit, because shape alone can't tell two
    # different choice sets apart and comassignment now trusts this
    # cache too.  The reference is a weak one.  A strong reference kept
    # the previous bigloop's choice set -- the largest object in the
    # process -- alive while the next bigloop loaded its own, so a
    # serial sweep peaked at two choice sets, which is exactly the
    # memory this package is trying to give back.  A weakref still
    # can't be fooled by a recycled id the way a bare id() key can:
    # once the old array is gone the reference reads None, and None
    # isn't the array in hand, so the cache misses instead of serving
    # the old network's lengths for a new array that happens to land
    # at the same address.
    key = (choiceset.shape, len(row_idx))
    if (_static_route_cache is not None and _static_route_cache_key == key
            and _static_route_choiceset is not None
            and _static_route_choiceset() is choiceset):
        return _static_route_cache
    # Drop the old entry before building the new one, so the two sets
    # of arrays aren't alive together either.
    _static_route_cache = None
    _static_route_cache_key = None
    _static_route_variants = {}
    _static_route_choiceset = None
    link_lookup = {}
    for _i, (_u, _v) in enumerate(zip(row_idx, col_idx)):
        _key = (int(_u), int(_v))
        if _key not in link_lookup:
            link_lookup[_key] = _i + 1
    max_node = int(np.max(link_lengths[:, 0:2])) if len(link_lengths) else 0
    nrows, ncols = choiceset.shape
    route_length = np.zeros((nrows, ncols))
    nc = np.zeros((nrows, ncols))
    com_nc = np.zeros((nrows, ncols))
    fixed_length = np.zeros((nrows, ncols))
    by_path = {}
    for col in range(ncols):
        for i in range(nrows):
            path = choiceset[i, col]
            if path is None or (isinstance(path, np.ndarray) and path.size == 0) or path == "" or str(path).strip() == "[]":
                continue
            values = by_path.get(path) if isinstance(path, str) else None
            if values is None:
                values = _route_values(path, link_lookup, link_lengths,
                                       max_node)
                if isinstance(path, str):
                    by_path[path] = values
            route_length[i, col], nc[i, col] = values[0], values[1]
            com_nc[i, col], fixed_length[i, col] = values[2], values[3]
    _static_route_cache = (link_lookup, route_length, nc)
    _static_route_variants = {"com": (route_length, com_nc),
                              "fixed": (fixed_length, nc)}
    try:
        _static_route_choiceset = weakref.ref(choiceset)
    except TypeError:
        # NumPy arrays support weak references, so production always
        # takes the branch above.  Anything that doesn't simply doesn't
        # get cached across calls, which costs time and not correctness.
        _static_route_choiceset = lambda: None
    _static_route_cache_key = key
    return _static_route_cache


def _static_arrays_for(variant, choiceset, link_lengths):
    """(route_length, nc) for "com" or "fixed", from the shared cache."""
    _get_static_route_arrays(choiceset, link_lengths[:, 0].astype(int),
                             link_lengths[:, 1].astype(int), link_lengths)
    return _static_route_variants[variant]


def _od_to_route_rows(routelocation):
    """{(origin, destination): [routelocation row, ...]}, rows ascending.

    This is what np.where((routelocation[:, 0] == o) & ...) returned,
    built once instead of scanning the whole table for every agent.
    The table holds a row per route slot, so at Baltimore scale that
    scan ran to hundreds of thousands of rows times a million agents.
    Keys stay in the table's own dtype, so a lookup matches exactly the
    agents the mask matched, NaN zone ids included (they match nothing
    either way).
    """
    rows = {}
    for r in range(routelocation.shape[0]):
        rows.setdefault((routelocation[r, 0], routelocation[r, 1]),
                        []).append(r)
    return rows


def _needed_route_minutes(agent, agentOD, routelocation, od_to_rows, dsize,
                          key_rows, priced_rows, clamp_hi=60):
    """{(route_row, route_col): {minute, ...}} for the routes agents use.

    The pricing loops used to walk every slot of the choice set at all
    60 departure minutes, then throw nearly all of it away: the agent
    loop that follows only ever reads the routes belonging to an agent's
    own zone pair, at that agent's own departure minute.  This walks the
    same agent table the agent loop is about to consume and records
    exactly those combinations.

    Two sets of agents matter, and they aren't the same set.  key_rows
    are the agents whose route list gets built from the priced table's
    keys, so every route of theirs needs a key even when nobody reads a
    price for it (a real-time agent takes the first available route
    without comparing prices, and comassignment gives every agent that
    first route before the tournament).  priced_rows are the agents
    whose tournament actually reads prices, so their minutes are the
    ones worth computing.

    The minute comes from the same expression the agent loops use,
    clamp included, which is the part that has to be right at the
    edges: a departure before the peak hour reads minute 0 and one at
    or after 1080 reads minute 59 under the 60 clamp, while the
    comassignment loops clamp at 300 and can ask for a minute past the
    end of the 60-long arrays.  Those minutes aren't priced here, just
    as they weren't before, so the agent loop raises the same
    IndexError on the same agent instead of quietly getting a price.
    """
    needed = {}
    for i in range(dsize):
        if key_rows is not None and i not in key_rows:
            continue
        matches = od_to_rows.get((agentOD[i, 0], agentOD[i, 1]), [])
        if not matches:
            continue
        minutes = None
        if i in priced_rows:
            po = int(np.floor(agent[i, 1]) - netconfig.PERIOD_BASE)
            po = max(1, min(po, clamp_hi)) - 1
            if 0 <= po < 60:
                minutes = po
        for idx in matches:
            slot = (int(routelocation[idx, 4]), int(routelocation[idx, 3]))
            entry = needed.setdefault(slot, set())
            if minutes is not None:
                entry.add(minutes)
    return needed


def _slots_in_old_order(needed):
    """Needed slots in the old loops' traversal order, column then row.

    Nothing downstream depends on the order, since each slot's prices
    come from its own path and the link tables, but keeping it makes the
    priced dictionaries line up entry for entry with a run of the old
    code when somebody diffs them.
    """
    return sorted(needed, key=lambda slot: (slot[1], slot[0]))


def _canon_path_key(path):
    """Canonical path key: "1;2;3;" for any spelling of the same nodes.

    Trailing/extra semicolons, spaces and float spellings ("1.0;2.0")
    used to make observed-path grouping miss routes that differ only
    in formatting (fixB comprehensive). Unparseable paths keep their
    raw string as the key, so they still group with themselves."""
    try:
        nodes = [int(float(x)) for x in str(path).split(";") if x.strip()]
    except (TypeError, ValueError):
        return path
    if len(nodes) < 2:
        return path
    return ";".join(str(n) for n in nodes) + ";"


def _group_agent_paths(agentpath):
    """Group agent row indices by canonical path: {path: [idx, ...]}."""
    grouped = {}
    for idx, p in enumerate(agentpath):
        grouped.setdefault(_canon_path_key(p), []).append(idx)
    return grouped


def assignment(*args, **kwargs):
    """Timing wrapper around _assignment_impl (v35 instrumentation).

    Prints each call's duration so the DTALite-vs-Python split per
    MSA iteration is visible in the run log. No logic change.
    """
    import time as _time
    _t0 = _time.time()
    _out = _assignment_impl(*args, **kwargs)
    print(f"  [timing] assignment() took {_time.time() - _t0:.1f}s", flush=True)
    resource_profiler.snapshot(
        "assignment", iteration=(args[0] if args else kwargs.get("itr")),
        duration_s=_time.time() - _t0)
    return _out


def _assignment_impl(itr, choiceset, user, routelocation, weights, meanstd28, meanstd2, member, fix_user, realtime_user, a0, inputagent, bigloop, dsize, num_tdlink_rows):



    onlylike0 = []

    onlylike1 = []



    ttt = 0


    # Set copies for the per-agent membership tests in the route-choice
    # loop below; `i in <ndarray>` scans the whole array for every agent.
    # Container values are integral agent indices, so int() preserves
    # the == membership outcomes.
    member_set = set(int(x) for x in member)

    fix_user_set = set(int(x) for x in fix_user)

    realtime_user_set = set(int(x) for x in realtime_user)



    if itr == 1:

        S = pd.read_csv('DTALite_Files/input_agent.csv')



        agent = np.column_stack([

            S.iloc[:, 0],

            S.iloc[:, 6]

        ])



        if netconfig.is_baltimore():
            # Zone-based OD matching (mirrors the MATLAB od_path_map).
            _oc = netconfig.OD_COLS
            agentOD = np.column_stack([S.iloc[:, _oc[0]], S.iloc[:, _oc[1]]])
        else:
            agentOD = np.column_stack([

                S.iloc[:, 4],

                S.iloc[:,5]

            ])



        agentpath = None



        if netconfig.is_baltimore():
            # Free-flow seed: traveltimecal falls back to length/speed
            # for any (timestamp, from, to) missing from the map, so an
            # empty table is exactly the free-flow seed.
            TDlink = np.empty((0, 4))
            TDlink_table = None
        else:
            TDlink_table = pd.read_csv('DTALite_Files/Each iteration.csv', usecols=[0, 1, 4, 5])



    else:

        T = pd.read_csv('DTALite_Files/output_agent.csv', usecols=[0, 7, 8, 9, 12, 29])
        # usecols gives 6 columns at positions 0-5 (orig cols
        # 0,7,8,9,12,29): agent_id, from/to node, departure time,
        # travel time, path. Cols 7/8 must be loaded -- the Sioux
        # Falls branch below reads the OD from them; the old
        # 4-column read left T without cols 7/8 and crashed every
        # Sioux Falls iteration >= 2.
        agent = np.column_stack([
            T.iloc[:,0],
            T.iloc[:,3],
            T.iloc[:,4]

        ])



        agentpath = T.iloc[:,5].astype(str).tolist()

        # Path -> agent indices, grouped once; the route loop below
        # looks paths up here instead of rescanning agentpath.
        _agentpath_index = _group_agent_paths(agentpath)



        ttt = np.sum(agent[:,2])



        if netconfig.is_baltimore():
            # output_agent.csv zone columns are DTALite-version-specific;
            # the OD is iteration-invariant, so take it from the input.
            _oc = netconfig.OD_COLS
            agentOD = np.array([[_r[_oc[0]], _r[_oc[1]]] for _r in inputagent], dtype=float)
        else:
            agentOD = np.column_stack([

                T.iloc[:,1],

                T.iloc[:,2]

            ])



        TDlink_table = pd.read_csv('DTALite_Files/iteration_LinkTDMOE.csv', usecols=[0, 1, 4, 5])



    if netconfig.is_baltimore():
        # v33 diagnostic guard (no logic change): DTALite 2017 silently
        # drops unroutable agents, so for itr > 1 `agent` (built from
        # output_agent.csv) can have fewer rows than dsize (built from
        # the input). Indexing it with range(dsize) then crashes with an
        # opaque IndexError ("index N is out of bounds"). Name the cause.
        _n_agent_rows = int(agent.shape[0])
        if _n_agent_rows != dsize:
            raise RuntimeError(
                "[baltimore] DTALite output has %d agents but input had "
                "%d; %d agents were dropped (likely intrazonal or "
                "unroutable paths). Converter should have excluded them; "
                "re-run build_baltimore_inputs.py with v33 and retry."
                % (_n_agent_rows, dsize, dsize - _n_agent_rows))

    if TDlink_table is not None:
        TDlink = TDlink_table.to_numpy()



    if netconfig.is_baltimore():
        _ldf = pd.read_csv('DTALite_Files/input_link.csv',
                         usecols=['from_node_id', 'to_node_id', 'length', 'free_speed'])
        link_lengths = _ldf.to_numpy()
    else:
        link_lengths = pd.read_excel('DTALite_Files/SiouxFalls_net.xlsx', sheet_name = 0, usecols = 'B:E', skiprows = 89, nrows = 76, header = None).to_numpy()



    max_node = int(np.max(link_lengths[:,0:2]))



    row_idx = link_lengths[:,0].astype(int)

    col_idx = link_lengths[:,1].astype(int)



    # Dict: (from_node, to_node) -> 1-based row index into link_lengths.
    # O(1) per lookup vs csr_matrix scalar indexing overhead.
    # Keeps first occurrence for duplicate (from,to) pairs (Baltimore
    # parallel links); 0/missing = no link.
    # v27: use cached static route arrays (computed once, not per iteration)
    link_lookup, route_length, nc = _get_static_route_arrays(choiceset, row_idx, col_idx, link_lengths)



    gas = 3



    tt = {}

    pltt = {}

    fuelcost = {}



    # Price only what the agent loop below can read.  This used to walk
    # every slot of the choice set at all 60 minutes -- used_od_pairs was
    # computed just above and then ignored -- even though an agent only
    # ever looks at its own zone pair's routes at its own minute.  Fixed
    # agents skip the priced table entirely (they take the shortest route
    # by length and continue), real-time agents need the keys but read no
    # prices, and members need both.  Background agents are in no group,
    # so their zone pairs drop out unless a guided agent shares one.
    _od_to_rows = _od_to_route_rows(routelocation)
    _needed = _needed_route_minutes(
        agent, agentOD, routelocation, _od_to_rows, dsize,
        (member_set | realtime_user_set) - fix_user_set,
        member_set - fix_user_set)
    for i, col in _slots_in_old_order(_needed):



        path = choiceset[i, col]



        if isinstance(path, np.ndarray):

            if path.size == 0:

                continue

            path = path.item()



        if path is None or path == "":

            continue



        # Observed travel-time branch (MATLAB assignment.m lines 117-170).

        # For itr > 1, use the observed mean/max travel times from the

        # previous DTALite run (output_agent.csv) for agents that used

        # this route at this departure minute; otherwise compute from

        # the link tables. (Mirrors fixedcomassignment()/comassignment().)

        m = 1

        agentn = []



        if itr == 1:

            m = 2

        else:

            findagent = _agentpath_index.get(_canon_path_key(path), [])



            for idx in findagent:

                agentn.append([

                    agent[idx, 0],

                    agent[idx, 1],

                    agent[idx, 2]

                ])



                m += 1



            agentn = np.array(agentn)



        tt[(i, col)] = np.zeros(60)

        pltt[(i, col)] = np.zeros(60)

        fuelcost[(i, col)] = np.zeros(60)



        for k in sorted(_needed[(i, col)]):

            dep_time = k + netconfig.TIME_START  # MATLAB: (k+359) with k = 1..60



            if m == 1:

                # No agent used this route: compute from link tables.

                tt_val, fc_val = traveltimecal_fastv2(

                    dep_time,

                    TDlink,

                    path,

                    link_lengths,

                    gas,

                    itr,

                    0

                )



                tt[(i, col)][k] = tt_val

                pltt[(i, col)][k] = tt_val

                fuelcost[(i, col)][k] = fc_val

            else:

                if itr == 1:

                    ttloc = []

                else:

                    ttloc = np.where(

                        np.floor(agentn[:, 1]) == dep_time

                    )[0]



                if len(ttloc) == 0:

                    # No agent on this route at this minute: compute.

                    tt_val, fc_val = traveltimecal_fastv2(

                        dep_time,

                        TDlink,

                        path,

                        link_lengths,

                        gas,

                        itr,

                        0

                    )



                    tt[(i, col)][k] = tt_val

                    pltt[(i, col)][k] = tt_val

                    fuelcost[(i, col)][k] = fc_val

                else:

                    # Observed times: mean -> tt, max -> pltt.
                    # Non-finite observations are filtered (counted);
                    # if none survive, price from the link tables.
                    a = _finite_observed(agentn[ttloc, 2])

                    if a.size:
                        tt[(i, col)][k] = np.mean(a)
                        pltt[(i, col)][k] = np.max(a)
                    else:
                        _ttv, _fcv = traveltimecal_fastv2(
                            dep_time, TDlink, path, link_lengths, gas,
                            itr, 0)
                        _check_price(_ttv, _fcv, (i, col, k))
                        tt[(i, col)][k] = _ttv
                        pltt[(i, col)][k] = _ttv



                    _, fc_val = traveltimecal_fastv2(

                        dep_time,

                        TDlink,

                        path,

                        link_lengths,

                        gas,

                        itr,

                        0

                    )



                    fuelcost[(i, col)][k] = fc_val



    rposition = np.zeros(dsize, dtype = int)

    nchoice = np.zeros(dsize, dtype = int)

    # _od_to_rows was built above, before pricing.

    for i in range(dsize):

        matches = _od_to_rows.get((agentOD[i,0], agentOD[i,1]), [])



        if len(matches) == 0:

            continue



        f = int(routelocation[matches[0], 3])



        po = int(np.floor(agent[i, 1]) - netconfig.PERIOD_BASE)



        po = max(1, min(po, 60))

        po -= 1





        if i in fix_user_set:



            valid_routes = []



            for idx in matches:



                route_row = int(routelocation[idx, 4])

                route_col = int(routelocation[idx, 3])



                path = choiceset[route_row, route_col]



                if not isinstance(path, str):

                    continue



                valid_routes.append((route_row, route_col))



            if len(valid_routes) == 0:

                continue



            best_row, best_col = min(valid_routes, key = lambda rc: route_length[rc[0], rc[1]])



            nchoice[i] = best_row

            rposition[i] = best_col



            continue



        if i in member_set:



            available = []



            for idx in matches:

                route_row = int(routelocation[idx, 4])

                route_col = int(routelocation[idx, 3])



                if (route_row, route_col) in tt:

                    available.append(

                        (route_row, route_col)

                    )



            if len(available) == 0:
                PRICING_COUNTERS["available_zero"] += 1
                continue



            best_row, best_col = available[0]



            current = np.array([

                route_length[best_row, best_col],

                tt[(best_row, best_col)][po],

                pltt[(best_row, best_col)][po],

                fuelcost[(best_row, best_col)][po],

                nc[best_row, best_col]

            ])



            for route_row, route_col in available[1:]:



                if choiceset[route_row, route_col] is None:

                    continue



                candidate = np.array([

                    route_length[route_row, route_col],

                    tt[(route_row, route_col)][po],

                    pltt[(route_row, route_col)][po],

                    fuelcost[(route_row, route_col)][po],

                    nc[route_row, route_col]

                ])



                diff = current - candidate



                # MATLAB weights() is 1-based; user preference IDs are 1-based

                uid = _pref_uid(user, i, weights)



                if int(user[i,1]) < 16650:
                    # Dataset28 distribution: no standardization
                    utility = float(np.dot(diff, weights[uid, :5])
                                    + weights[uid, 5])
                else:
                    # Dataset 2: standardize with meanstd2, zero-std
                    # (fuel) term dropped instead of inf/NaN.
                    utility = _ojvalue_dataset2(
                        diff, weights[uid, :5], meanstd2,
                        intercept=weights[uid, 5])



                if not np.isfinite(utility):
                    PRICING_COUNTERS["nonfinite_ojvalue"] += 1
                choice = _choice_from_ojvalue(utility)



                if choice == 0:

                    current = candidate

                    best_row = route_row

                    best_col = route_col



            nchoice[i] = best_row

            rposition[i] = best_col



        if i in realtime_user_set:



            available = []



            for idx in matches:

                route_row = int(routelocation[idx, 4])

                route_col = int(routelocation[idx, 3])



                if (route_row, route_col) in tt:

                    available.append(

                        (route_row, route_col)

                    )



            if len(available) == 0:
                PRICING_COUNTERS["available_zero"] += 1
                continue



            best_row, best_col = available[0]



            nchoice[i] = best_row

            rposition[i] = best_col





    phase = 6

    phlength = 60 / phase



    final_choice = []

    final_rposition = []

    _phase_aids = []  # agent IDs in phase-concatenation order




    for subitr in range(1, phase + 1):



        (

            ite_choice,

            updaterposition,

            tt,

            inform,

            check

        ) = realtimeassignment_fast(

            subitr,

            itr,

            choiceset,

            routelocation,

            phlength,

            realtime_user,

            nchoice,

            rposition,

            bigloop,

            dsize,

            num_tdlink_rows

        )



        final_choice.extend(ite_choice)

        final_rposition.extend(updaterposition)

        # check is p_agent with agent IDs in column 0
        _phase_aids.extend(int(v) for v in np.asarray(check)[:, 0])




    # Reorder phase-concatenated results to file-row order.
    # _phase_aids holds agent IDs, NOT row positions: with sampled
    # demand the IDs are sparse (e.g. 26701 in a 200-agent file), so
    # indexing the row-length _rc/_rr by agent ID writes one agent's
    # choice into another agent's row (and silently drops IDs >=
    # dsize). Map each agent ID to its file row first, exactly as
    # comassignment does below. Init from nchoice/rposition so any
    # agent missing from phases keeps its value.
    _rc = [int(v) for v in np.asarray(nchoice).reshape(-1)]
    _rr = [int(v) for v in np.asarray(rposition).reshape(-1)]
    _aid_to_row = {float(_r[0]): _i for _i, _r in enumerate(inputagent)}
    for _k in range(len(final_choice)):
        _row = _aid_to_row.get(float(_phase_aids[_k]))
        if _row is None:
            continue
        _rc[_row] = int(final_choice[_k])
        _rr[_row] = int(final_rposition[_k])
    final_choice = _rc
    final_rposition = _rr





    return (

        np.asarray(final_choice, dtype=int).reshape(-1),

        np.asarray(final_rposition, dtype=int).reshape(-1),

        nchoice,

        rposition,

        ttt

        )





def fixedcomassignment(

    itr,

    choiceset,

    routelocation,

    nchoice,

    rposition,

    weights,

    meanstd28,

    meanstd2,

    user,

    fix_user,

    dsize,

    num_tdlink_rows

):



    onlylike0 = []

    onlylike1 = []



    ttt = 0



    # ============================================================

    # Read agent data

    # ============================================================



    if itr == 1:

        S = pd.read_csv("DTALite_Files/input_agent_initial.csv")



        agent = np.zeros((len(S), 2))

        agent[:, 0] = S.iloc[:, 0]      # agent id

        agent[:, 1] = S.iloc[:, 6]      # departure time



        if netconfig.is_baltimore():
            # Zone-keyed choice sets: match on zone IDs, not nodes.
            _oc = netconfig.OD_COLS
            agentOD = np.column_stack([

                S.iloc[:, _oc[0]],

                S.iloc[:, _oc[1]]

            ])
        else:
            agentOD = np.column_stack([

                S.iloc[:, 4],

                S.iloc[:, 5]

            ])



        agentpath = []



    else:

        T = pd.read_csv("DTALite_Files/UOinfor_agent.csv"
                        if itr == 100 else
                        "DTALite_Files/output_agent.csv")



        agent = np.zeros((len(T), 3))

        agent[:, 0] = T.iloc[:, 0]      # agent id

        agent[:, 1] = T.iloc[:, 9]      # departure time

        agent[:, 2] = T.iloc[:, 12]     # travel time



        agentpath = T.iloc[:, 29].tolist()

        # Path -> agent indices, grouped once (see _group_agent_paths).
        _agentpath_index = _group_agent_paths(agentpath)



        ttt = np.sum(agent[:, 2])



        if netconfig.is_baltimore():
            # Zone-keyed choice sets: the DTALite output layout
            # carries the zone IDs at cols 5/6 (nodes at 7/8 never
            # match a zone pair).
            agentOD = np.column_stack([

                T.iloc[:, 5],

                T.iloc[:, 6]

            ])
        else:
            agentOD = np.column_stack([

                T.iloc[:, 7],

                T.iloc[:, 8]

            ])



    # ============================================================

    # Read time-dependent link performance

    # ============================================================



    if netconfig.is_baltimore() and itr == 1:
        df = None  # free-flow seed
    elif itr == 1:

        df = pd.read_csv("DTALite_Files/Each iteration.csv")



    elif itr == 100:

        df = pd.read_csv("DTALite_Files/UOinfor_LinkTDMOE.csv")

    else:

        df = pd.read_csv("DTALite_Files/output_LinkTDMOE.csv")



    if df is None:
        TDlink = np.empty((0, 4))
    else:
        TDlink = np.column_stack([

            df.iloc[:num_tdlink_rows, 0],   # from node

            df.iloc[:num_tdlink_rows, 1],   # to node

            df.iloc[:num_tdlink_rows, 4],   # timestamp

            df.iloc[:num_tdlink_rows, 5],   # travel time

        ])



    # ============================================================

    # Route attributes (distance + intersections)

    # ============================================================



    gas = 3.0


    

    # MATLAB reads the link table as xlsread('SiouxFalls_net',1,'B90:E165'):
    # (from_node, to_node, length, speed). The 4th column is required
    # by traveltimecal_fastv2.
    if netconfig.is_baltimore():
        _ldf = pd.read_csv('DTALite_Files/input_link.csv',
                         usecols=['from_node_id', 'to_node_id', 'length', 'free_speed'])
        length_data = _ldf.to_numpy()
    else:
        length_data = pd.read_excel(
            'DTALite_Files/SiouxFalls_net.xlsx', sheet_name = 0,
            usecols = 'B:E', skiprows = 89, nrows = 76, header = None
        ).to_numpy()



    # The same cached pass _assignment_impl already paid for, in this
    # function's flavour: the 1..max_node endpoint guard stays, and so
    # does the first row for a duplicated directed link.  A "[]" cell is
    # the one input that behaves differently, since the old copy here
    # forgot to skip it and died inside int("[]"); no choice set the
    # pipeline builds holds one, and skipping it matches every other
    # reader of the same matrix.
    len_mat, nc = _static_arrays_for("fixed", choiceset, length_data)

    # Travel time, planning time, fuel cost

    # ============================================================



    tt = {}

    pltt = {}

    fuelcost = {}



    # Only fixed-route agents read anything below, and each of them
    # reads one minute of its own zone pair's routes.
    _od_to_rows = _od_to_route_rows(routelocation)
    _fix_rows = set(int(x) for x in fix_user)
    _needed = _needed_route_minutes(agent, agentOD, routelocation,
                                    _od_to_rows, dsize, _fix_rows,
                                    _fix_rows, clamp_hi=300)
    for i, h in _slots_in_old_order(_needed):





        path = choiceset[i, h]



        if path is None or (isinstance(path, np.ndarray) and path.size == 0) or path == "" or str(path).strip() == "[]":

            continue

        m = 1

        agentn = []



        if itr == 1:



            m = 2



        else:



            findagent = _agentpath_index.get(_canon_path_key(path), [])



            for idx in findagent:



                agentn.append([

                    agent[idx, 0],

                    agent[idx, 1],

                    agent[idx, 2]

                ])



                m += 1



            agentn = np.array(agentn)



        tt[(i, h)] = np.zeros(60)

        pltt[(i, h)] = np.zeros(60)

        fuelcost[(i, h)] = np.zeros(60)



        for k in sorted(_needed[(i, h)]):



            dep_time = k + netconfig.TIME_START  # MATLAB: (k+359) with k=1..60



            if m == 1:



                tt_val, fc_val = traveltimecal_fastv2(

                    dep_time,

                    TDlink,

                    path,

                    length_data,

                    gas,

                    itr,

                    0

                )



                tt[(i, h)][k] = tt_val

                pltt[(i, h)][k] = tt_val

                fuelcost[(i, h)][k] = fc_val



            else:



                if itr == 1:

                    ttloc = []



                else:



                    ttloc = np.where(

                        np.floor(agentn[:, 1]) == dep_time

                    )[0]



                if len(ttloc) == 0:



                    tt_val, fc_val = traveltimecal_fastv2(

                        dep_time,

                        TDlink,

                        path,

                        length_data,

                        gas,

                        itr,

                        0

                    )



                    tt[(i, h)][k] = tt_val

                    pltt[(i, h)][k] = tt_val

                    fuelcost[(i, h)][k] = fc_val



                else:



                    a = _finite_observed(agentn[ttloc, 2])

                    if a.size:
                        tt[(i, h)][k] = np.mean(a)
                        pltt[(i, h)][k] = np.max(a)
                    else:
                        _ttv, _fcv = traveltimecal_fastv2(
                            dep_time, TDlink, path, length_data, gas,
                            itr, 0)
                        _check_price(_ttv, _fcv, (i, h, k))
                        tt[(i, h)][k] = _ttv
                        pltt[(i, h)][k] = _ttv



                    _, fc_val = traveltimecal_fastv2(

                        dep_time,

                        TDlink,

                        path,

                        length_data,

                        gas,

                        itr,

                        0

                    )



                    fuelcost[(i, h)][k] = fc_val



# ============================================================

    # Route choice assignment

    # ============================================================



    fix_user_set = set(fix_user)



    for i in range(dsize):



        if i in fix_user_set:



            ff = _od_to_rows.get((agentOD[i, 0], agentOD[i, 1]), [])



            po = int(np.floor(agent[i, 1]) - netconfig.PERIOD_BASE)

            po = max(1, min(po, 300))

            po -= 1



            available = []



            for idx in ff:

                route_row = int(routelocation[idx, 4])

                route_col = int(routelocation[idx, 3])



                if (route_row, route_col) in tt:

                    available.append((route_row, route_col))



            if len(available) == 0:
                PRICING_COUNTERS["available_zero"] += 1
                print("warning: fixed agent row %d has no available "
                      "route; keeping prior choice" % i, flush=True)
                continue



            best_row, best_col = available[0]



            b1 = np.array([

                len_mat[best_row, best_col],

                float(tt[(best_row,best_col)][po]),

                float(pltt[(best_row, best_col)][po]),

                float(fuelcost[(best_row, best_col)][po]),

                nc[best_row,best_col]

            ])



            for route_row, route_col in available[1:]:

                if(

                    choiceset[route_row,route_col] is None or

                    choiceset[route_row, route_col] == ""

                ):

                    continue



                b0 = np.array([

                    len_mat[route_row, route_col],

                    float(tt[(route_row, route_col)][po]),

                    float(pltt[(route_row,route_col)][po]),

                    float(fuelcost[(route_row,route_col)][po]),

                    nc[route_row,route_col]

                ])



                b = b1 - b0



                if i in onlylike1:

                    choice = 0



                elif i in onlylike0:

                    choice = 1



                else:



                    if user[i, 1] < 16650:



                        bscale = b.copy()



                        # MATLAB weights() is 1-based; user preference IDs are 1-based

                        uid = _pref_uid(user, i, weights)



                        ojvalue = np.sum(

                            bscale *

                            weights[uid, :5]

                        )



                    else:



                        uid = _pref_uid(user, i, weights)
                        ojvalue = _ojvalue_dataset2(
                            b, weights[uid, :5], meanstd2)



                    if not np.isfinite(ojvalue):
                        PRICING_COUNTERS["nonfinite_ojvalue"] += 1
                    choice = _choice_from_ojvalue(ojvalue)



                if choice == 0:

                    b1 = b0

                    best_row = route_row

                    best_col = route_col



            nchoice[i] = best_row

            rposition[i] = best_col



    return nchoice, rposition

    

def comassignment(

    itr,

    choiceset,

    user,

    routelocation,

    weights,

    meanstd28,

    meanstd2,

    member,

    fix_user,

    realtime_user,

    a0,

    inputagent,

    bigloop,

    dsize,

    num_tdlink_rows,

    engine=None,

):

    import numpy as np

    import pandas as pd

    import scipy.io

    import os

    _engine = _engine_mod.resolve(engine)



    onlylike0 = []

    onlylike1 = []



    ttt = 0


    # Set copy for the per-agent membership test in the loop below;
    # `i in <ndarray>` scans the whole array for every agent.
    # Container values are integral agent indices, so int() preserves
    # the == membership outcomes.
    member_set = set(int(x) for x in member)



    # ------------------------------------------------------------------

    # Read agent files

    # ------------------------------------------------------------------

    if itr == 1:

        S = pd.read_csv("DTALite_Files/input_agent.csv")



        agent = np.zeros((len(S), 2))

        agent[:, 0] = S.iloc[:, 0]      # agent id

        agent[:, 1] = S.iloc[:, 6]      # departure time



        if netconfig.is_baltimore():
            # Baltimore choice sets are keyed by zone; node IDs never
            # match them, so the OD comes from the zone columns.
            _oc = netconfig.OD_COLS
            agentOD = np.column_stack(

                [S.iloc[:, _oc[0]].to_numpy(), S.iloc[:, _oc[1]].to_numpy()]

            )
        else:
            agentOD = np.column_stack(

                [S.iloc[:, 4].to_numpy(), S.iloc[:, 5].to_numpy()]

            )



    elif itr == 100:

        T = pd.read_csv("DTALite_Files/UOinfor_agent.csv", usecols=[0, 7, 8, 9, 12, 29])
        _assert_id_alignment(T.iloc[:, 0], inputagent, "UOinfor_agent.csv")



        agent = np.zeros((len(T), 3))

        agent[:, 0] = T.iloc[:, 0]

        agent[:, 1] = T.iloc[:, 3]

        agent[:, 2] = T.iloc[:, 4]



        agentpath = T.iloc[:, 5].tolist()

        # Path -> agent indices, grouped once (see _group_agent_paths).
        _agentpath_index = _group_agent_paths(agentpath)



        ttt = np.sum(agent[:, 2])



        if netconfig.is_baltimore():
            # Zone OD from the input (iteration-invariant; mirrors
            # _assignment_impl -- output zone columns are
            # DTALite-version-specific, node cols never match).
            _oc = netconfig.OD_COLS
            agentOD = np.array([[_r[_oc[0]], _r[_oc[1]]] for _r in inputagent], dtype=float)
        else:
            agentOD = np.column_stack(

                [T.iloc[:, 1].to_numpy(), T.iloc[:, 2].to_numpy()]

            )



    else:

        T = pd.read_csv("DTALite_Files/output_agent.csv")
        _assert_id_alignment(T.iloc[:, 0], inputagent, "output_agent.csv")



        agent = np.zeros((len(T), 3))

        agent[:, 0] = T.iloc[:, 0]

        agent[:, 1] = T.iloc[:, 9]

        agent[:, 2] = T.iloc[:, 12]



        agentpath = T.iloc[:, 29].tolist()

        # Path -> agent indices, grouped once (see _group_agent_paths).
        _agentpath_index = _group_agent_paths(agentpath)



        ttt = np.sum(agent[:, 2])



        if netconfig.is_baltimore():
            # Zone OD from the input (iteration-invariant; mirrors
            # _assignment_impl -- output zone columns are
            # DTALite-version-specific, node cols never match).
            _oc = netconfig.OD_COLS
            agentOD = np.array([[_r[_oc[0]], _r[_oc[1]]] for _r in inputagent], dtype=float)
        else:
            agentOD = np.column_stack(

                [T.iloc[:, 7].to_numpy(), T.iloc[:, 8].to_numpy()]

            )



    # ------------------------------------------------------------------

    # Read TD Link Data

    # ------------------------------------------------------------------

    if netconfig.is_baltimore() and itr == 1:
        tdfile = None  # free-flow seed
    elif itr == 1:

        tdfile = "DTALite_Files/Each iteration.csv"

    elif itr == 100:

        tdfile = "DTALite_Files/UOinfor_LinkTDMOE.csv"

    else:

        tdfile = "DTALite_Files/output_LinkTDMOE.csv"



    TD = None if tdfile is None else pd.read_csv(tdfile, usecols=[0, 1, 4, 5])



    TDlink = (np.empty((0, 4)) if TD is None else np.column_stack(

            [

                TD.iloc[:num_tdlink_rows, 0],

                TD.iloc[:num_tdlink_rows, 1],

                TD.iloc[:num_tdlink_rows, 2],

                TD.iloc[:num_tdlink_rows, 3],

            ]

        ))



    # ------------------------------------------------------------------

    # Route attributes

    # ------------------------------------------------------------------

    gas = 3.0


    

    # MATLAB reads the link table as xlsread('SiouxFalls_net',1,'B90:E165'):
    # (from_node, to_node, length, speed). The 4th column is required
    # by traveltimecal_fastv2.
    if netconfig.is_baltimore():
        _ldf = pd.read_csv('DTALite_Files/input_link.csv',
                         usecols=['from_node_id', 'to_node_id', 'length', 'free_speed'])
        length_data = _ldf.to_numpy()
    else:
        length_data = pd.read_excel(
            'DTALite_Files/SiouxFalls_net.xlsx', sheet_name = 0,
            usecols = 'B:E', skiprows = 89, nrows = 76, header = None
        ).to_numpy()



    # Shared cached arrays.  The loop that stood here built a NumPy mask
    # over the whole link table for every link of every route, which at
    # Baltimore scale is hundreds of thousands of routes times tens of
    # links times 297,732 links, and it would not have finished in any
    # useful sense.  _route_values keeps this function's own nc
    # convention and the same first row for a duplicated directed link.
    route_len, nc = _static_arrays_for("com", choiceset, length_data)

    # Travel times

    # ------------------------------------------------------------------

    tt = {}

    pltt = {}

    fuelcost = {}



    # Every agent gets its first available route from these keys, so
    # every agent's zone pair keeps a key; only member agents run a
    # tournament, so only their departure minutes get priced.
    _od_to_rows = _od_to_route_rows(routelocation)
    _needed = _needed_route_minutes(agent, agentOD, routelocation,
                                    _od_to_rows, dsize, None, member_set,
                                    clamp_hi=300)
    for i, h in _slots_in_old_order(_needed):



        path = choiceset[i, h]



        if path is None or (isinstance(path, np.ndarray) and path.size == 0) or path == "" or str(path).strip() == "[]":

            continue



        m = 1

        agentn = np.empty((0, 3))



        if itr == 1:

            m = 2



        else:

            matches = _agentpath_index.get(_canon_path_key(path), [])



            rows = []



            for idx in matches:

                rows.append(

                    [

                        agent[idx, 0],

                        agent[idx, 1],

                        agent[idx, 2],

                    ]

                )



            if len(rows) > 0:

                agentn = np.array(rows)

                m = len(rows) + 1



        tt[(i, h)] = np.zeros(60)

        pltt[(i, h)] = np.zeros(60)

        fuelcost[(i, h)] = np.zeros(60)



        for k in sorted(_needed[(i, h)]):



            current_time = k + netconfig.TIME_START



            if m == 1:



                travel_time, fuel = traveltimecal_fastv2(

                    current_time,

                    TDlink,

                    path,

                    length_data,

                    gas,

                    itr,

                    0,

                )



                tt[(i, h)][k] = travel_time

                pltt[(i, h)][k] = travel_time

                fuelcost[(i, h)][k] = fuel



            else:



                if itr == 1:

                    ttloc = []

                else:

                    ttloc = np.where(

                        np.floor(agentn[:, 1]) == current_time

                    )[0]



                if len(ttloc) == 0:



                    travel_time, fuel = traveltimecal_fastv2(

                        current_time,

                        TDlink,

                        path,

                        length_data,

                        gas,

                        itr,

                        0,

                    )



                    tt[(i, h)][k] = travel_time

                    pltt[(i, h)][k] = travel_time

                    fuelcost[(i, h)][k] = fuel



                else:



                    observed_tt = _finite_observed(agentn[ttloc, 2])

                    if observed_tt.size:
                        tt[(i, h)][k] = np.mean(observed_tt)
                        pltt[(i, h)][k] = np.max(observed_tt)
                    else:
                        _ttv, _fcv = traveltimecal_fastv2(
                            current_time, TDlink, path, length_data,
                            gas, itr, 0)
                        _check_price(_ttv, _fcv, (i, h, k))
                        tt[(i, h)][k] = _ttv
                        pltt[(i, h)][k] = _ttv



                    _, fuel = traveltimecal_fastv2(

                        current_time,

                        TDlink,

                        path,

                        length_data,

                        gas,

                        itr,

                        0,

                    )



                    fuelcost[(i, h)][k] = fuel



# ------------------------------------------------------------------

    # Initial route assignment

    # ------------------------------------------------------------------

    rposition = np.zeros(dsize, dtype=int)

    nchoice = np.zeros(dsize, dtype=int)



    for i in range(dsize):



        ff = _od_to_rows.get((agentOD[i, 0], agentOD[i, 1]), [])



        po = int(np.floor(agent[i, 1]) - netconfig.PERIOD_BASE)

        po = max(1, min(po, 300))

        po -= 1



        available = []



        for idx in ff:

            route_row = int(routelocation[idx, 4])

            route_col = int(routelocation[idx, 3])



            if (route_row, route_col) in tt:

                available.append((route_row, route_col))



        if len(available) == 0:
            PRICING_COUNTERS["available_zero"] += 1
            if i in member_set:
                raise RuntimeError(
                    "comassignment: member agent row %d (agent_id %s, "
                    "zone pair %s) has no available route; refusing to "
                    "leave it on the (0, 0) default choice"
                    % (i, agent[i, 0], tuple(agentOD[i])))
            continue



        best_row, best_col = available[0]



        nchoice[i] = best_row

        rposition[i] = best_col



        if i in member_set:



            best_row, best_col = available[0]



            b1 = np.array([

                route_len[best_row, best_col],

                float(tt[(best_row, best_col)][po]),

                float(pltt[(best_row, best_col)][po]),

                float(fuelcost[(best_row, best_col)][po]),

                nc[best_row, best_col]

            ])



            for route_row, route_col in available:

                if (

                    choiceset[route_row, route_col] is None or

                    choiceset[route_row, route_col] == ""

                ):

                    continue



                b0 = np.array([



                    route_len[route_row, route_col],

                    float(tt[(route_row, route_col)][po]),

                    float(pltt[(route_row, route_col)][po]),

                    float(fuelcost[(route_row, route_col)][po]),

                    nc[route_row, route_col]

                ])



                b = b1 - b0



                if i in onlylike1:

                    choice = 0



                elif i in onlylike0:

                    choice = 1



                else:



                    if user[i, 1] < 16650:



                        bscale = b.copy()



                        # MATLAB weights() is 1-based; user preference IDs are 1-based

                        uid = _pref_uid(user, i, weights)



                        ojvalue = np.sum(

                            bscale * weights[uid, :5]

                        )



                    else:



                        uid = _pref_uid(user, i, weights)
                        ojvalue = _ojvalue_dataset2(
                            b, weights[uid, :5], meanstd2)



                    if not np.isfinite(ojvalue):
                        PRICING_COUNTERS["nonfinite_ojvalue"] += 1
                    choice = _choice_from_ojvalue(ojvalue)



                if choice != 1:

                    b1 = b0

                    best_row = route_row

                    best_col = route_col



            nchoice[i] = best_row

            rposition[i] = best_col



    # ------------------------------------------------------------------

    _log_pricing_counters("comassignment itr=%s" % (itr,))

    # Fixed-route users

    # ------------------------------------------------------------------

    # Fixed users priced with the real iteration (fixB comprehensive):
    # itr=1 hard-coded here priced them on free-flow/seed times in
    # every actual-phase call (itr=100) instead of UOinfor times.
    nchoice, rposition = fixedcomassignment(

        itr,

        choiceset,

        routelocation,

        nchoice,

        rposition,

        weights,

        meanstd28,

        meanstd2,

        user,

        fix_user,

        dsize,

        num_tdlink_rows,

    )





    # ------------------------------------------------------------------

    # Real-time assignment process

    # ------------------------------------------------------------------

    phase = 6

    phlength = 60 / phase



    final_choice = np.zeros(dsize)

    final_rposition = np.zeros(dsize)

    final_pre_choice = np.zeros(dsize)



    # File-row indices of the agents processed so far, in phase
    # order (parallel to final_choice). Filled in per phase below.
    _all_phase_rows = []
    _phase_row_index = None
    # Phase-sim population (fixB comprehensive): background agents
    # departing before TIME_START (warmup 960-1019, EE preload
    # 900-1019) belong in every phase sim from the first one -- they
    # are the congestion the peak phases react to -- but the phase
    # windows (TIME_START, ...] never contained them, so phase sims
    # ran without pre-peak background. _sim_rows is the sim file's
    # row set; _all_phase_rows stays parallel to final_choice.
    _realtime_rows = set(int(x) for x in np.asarray(realtime_user).ravel())
    _sim_rows = set()
    for _r_idx, _r in enumerate(inputagent):
        try:
            _dep = float(_r[6])
        except (TypeError, ValueError, IndexError):
            continue
        if is_background_agent(_r[0]) and _dep < netconfig.TIME_START:
            _sim_rows.add(_r_idx)
    if _sim_rows:
        print("comassignment: %d pre-%d background agents included in "
              "phase sims" % (len(_sim_rows), netconfig.TIME_START),
              flush=True)

    for subitr in range(1, phase + 1):



        p_agent = a0[a0[:, 0] <= (netconfig.TIME_START + phlength * subitr)]

        p_agent = p_agent[

            ((netconfig.TIME_START + phlength * (subitr - 1)) < p_agent[:, 0]) | ((subitr == 1) & (p_agent[:, 0] == netconfig.TIME_START))

        ]



        (

            ite_choice,

            updaterposition,

            tt,

            b,

            p_agent,

            pre_choice

        ) = comrealtimeassignment(

            subitr,

            itr,

            choiceset,

            routelocation,

            phlength,

            realtime_user,

            nchoice,

            rposition,

            weights,

            meanstd28,

            meanstd2,

            user,

            bigloop,

            dsize,

            num_tdlink_rows,

        )



        if subitr == 1:



            final_choice = np.asarray(ite_choice)

            final_rposition = np.asarray(updaterposition)

            final_pre_choice = np.asarray(pre_choice)



            x = 0



        else:



            x = len(final_choice)



            final_choice = np.concatenate(

                [final_choice, np.asarray(ite_choice)]

            )



            final_rposition = np.concatenate(

                [final_rposition, np.asarray(updaterposition)]

            )



            final_pre_choice = np.concatenate(

                [final_pre_choice, np.asarray(pre_choice)]

            )



        # Map this phase's agents to file rows by agent_id. p_agent
        # arrives in file order within the window, but final_choice
        # is phase-grouped, so prefix positions do NOT line up with
        # file rows unless the input file happens to be sorted by
        # departure time. Place by identity, not by position.
        if _phase_row_index is None:
            _phase_row_index = {float(_r[0]): _i for _i, _r in enumerate(inputagent)}
        _phase_rows = []
        for _aid in p_agent[:, 0]:
            _row = _phase_row_index.get(float(_aid))
            if _row is None:
                raise RuntimeError(
                    "comassignment phase %d: agent %s not found in inputagent" % (subitr, _aid))
            _phase_rows.append(_row)
        _all_phase_rows.extend(_phase_rows)
        for _k, _row in enumerate(_phase_rows):
            _path = choiceset[int(ite_choice[_k]), int(updaterposition[_k])]
            if isinstance(_path, list):
                _path = _path[0]
                raise SystemExit
            elif isinstance(_path, np.ndarray):
                _path = _path.flat[0]
                raise SystemExit
            if len(inputagent[_row]) < 12:
                raise RuntimeError(
                    "comassignment: inputagent row %d has %d columns; "
                    "path/endpoint columns (4, 5, 11) are absent"
                    % (_row, len(inputagent[_row])))
            if not is_background_agent(inputagent[_row][0]):
                _nd_chk = [x.strip() for x in str(_path).split(';')
                           if x.strip()]
                if len(_nd_chk) < 2 or int(float(_nd_chk[0])) < 1 \
                        or int(float(_nd_chk[-1])) < 1:
                    raise RuntimeError(
                        "comassignment phase %d: agent %s assigned "
                        "path %r with invalid endpoints"
                        % (subitr, inputagent[_row][0], _path))
                inputagent[_row][11] = str(_path)
                # DTALite rejects the whole agent file when from/to
                # nodes do not match path endpoints (distributed
                # endpoints differ from template row; Dec 21 2026).
                _nd = [x.strip() for x in str(_path).split(';')
                       if x.strip()]
                if len(_nd) >= 2:
                    inputagent[_row][4] = _nd[0]
                    inputagent[_row][5] = _nd[-1]
            # else: frozen background -- inputagent[_row][11]
            # keeps the given path. The row still joins
            # _all_phase_rows below, so DTALite simulates it
            # and it still loads the links.
        _sim_rows.update(_phase_rows)
        _phase_has_realtime = any(_r in _realtime_rows
                                  for _r in _phase_rows)
        if subitr == phase:
            # Final flush: every remaining row joins the sim file
            # (exactly-TIME_START internal agents fall in no phase
            # window; give them their nchoice/rposition path).
            for _r_idx, _r in enumerate(inputagent):
                if _r_idx in _sim_rows:
                    continue
                if not is_background_agent(_r[0]):
                    _p = choiceset[int(nchoice[_r_idx]),
                                   int(rposition[_r_idx])]
                    _nd = [x.strip() for x in str(_p).split(';')
                           if x.strip()]
                    if len(_nd) >= 2:
                        _r[11] = str(_p)
                        _r[4] = _nd[0]
                        _r[5] = _nd[-1]
                _sim_rows.add(_r_idx)
        # Skip phase sims when the real-time group is empty overall
        # (fixB comprehensive): no agent can react in any phase, so
        # five of the six sims only re-simulate a growing prefix.
        # The final phase always sims (flush above), once, with every
        # agent. Per-phase-empty still sims: those agents' load feeds
        # later phases' observed/TD pricing.
        if not _realtime_rows and subitr != phase:
            print("comassignment phase %d: real-time group empty, "
                  "skipping phase sim" % subitr, flush=True)
            continue
        if os.path.exists("DTALite_Files/input_agent.csv"):
            os.remove("DTALite_Files/input_agent.csv")
        _processed = sorted(_sim_rows)
        final_inputagent = [inputagent[_i] for _i in _processed]
        df = pd.DataFrame(
            final_inputagent,
            columns=[
                "agent_id",
                "tour_id",
                "from_zone_id",
                "to_zone_id",
                "from_origin_node_id",
                "to_destination_node_id",
                "departure_time_in_min",
                "demand_type",
                "PCE",
                "information_type",
                "vehicle_age",
                "path_node_sequence",
                "vehicle_type",
                "pricing_type",
                "value_of_time"
            ],
        )
        df.to_csv("DTALite_Files/input_agent.csv", index=False)
        _phase_log = "DTALite_Files/dtalite_comassignment_phase%d.log" % subitr
        _dt_t0 = time.time()
        clear_stale_outputs("DTALite_Files")
        if _engine == "pysim":
            with open(_phase_log, "w") as _lf:
                _engine_mod.run_pysim(
                    "DTALite_Files", _dtalite_timeout(),
                    "comassignment phase %d" % subitr, stdout=_lf)
        else:
            try:
                with open(_phase_log, "w") as _lf:
                    resource_profiler.run_subprocess(
                        [r"DTALite_Files/DTALite.exe"],
                        phase="dtalite_comassignment", iteration=subitr,
                        cwd = 'DTALite_Files', check = True,
                        stdin=subprocess.DEVNULL, timeout=_dtalite_timeout(),
                        stdout=_lf, stderr=subprocess.STDOUT,
                    )
            except subprocess.TimeoutExpired:
                kill_dtalite_leftovers()
                raise RuntimeError(
                    f"DTALite.exe timed out after {_dtalite_timeout()}s in comassignment phase {subitr}")
        check_dtalite_outputs("comassignment phase %d" % subitr, _phase_log, since=_dt_t0)

        sanitize_dtalite_outputs()



    return (

        final_choice,

        final_rposition,

        tt,

        ttt,

        b,

        final_pre_choice,
        _all_phase_rows

    )
