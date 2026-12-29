import os

import shutil

import subprocess

from assignment import assignment, comassignment, sanitize_dtalite_outputs
try:
    from progress import get_pbar, dtalite_kwargs, kill_dtalite_leftovers, dtalite_timeout, check_dtalite_outputs, clear_stale_outputs, run_dtalite_call
    _HAS_PROGRESS = True
except ImportError:
    _HAS_PROGRESS = False
    def get_pbar(*a, **k):
        class _D:
            def update(self, n=1): pass
            def set_description(self, d): pass
            def set_postfix_str(self, s): pass
            def close(self): pass
        return _D()
    def dtalite_kwargs():
        return {}
    def dtalite_timeout():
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
    def run_dtalite_call(cmd, cwd=None, timeout=None, stdout=None,
                         stderr=None, phase="dtalite", iteration=None):
        # Fallback without progress.py: direct child only. On timeout
        # subprocess.run kills the child; grandchildren may linger,
        # but never kill by image name (sibling jobs share the box).
        return resource_profiler.run_subprocess(
                              cmd, phase=phase, iteration=iteration,
                              cwd=cwd, check=True,
                              stdin=subprocess.DEVNULL, timeout=timeout,
                              stdout=stdout, stderr=stderr)

import numpy as np

import pandas as pd

from scipy.io import loadmat, savemat

import time

import netconfig

import engine as _engine_mod
import resource_profiler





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


def dividerand_matlab(bigloop):

    filename = f"DTALite_Files/{bigloop}_userassignment.mat"



    data = loadmat(filename)



    member = data['member'].flatten()

    realtime_user = data['realtime_user'].flatten()

    fix_user = data['fix_user'].flatten()



    return member, realtime_user, fix_user



def dividerand(driver_ids, p, p_realtime, p_fix, seed=1):



    rng = np.random.default_rng(seed)



    driver_ids = np.array(driver_ids)

    rng.shuffle(driver_ids)



    n = len(driver_ids)



    # Exact split: member and realtime are rounded, fix takes the
    # remainder, so every agent is assigned exactly once at any (p, N).
    # (Rounding all three independently could drop an agent, e.g. at
    # p=0.33; the remainder is never rounded separately.)
    n_member = int(round(p * n))

    n_realtime = int(round(p_realtime * n))

    n_fix = n - n_member - n_realtime



    member = driver_ids[:n_member]

    realtime_user = driver_ids[n_member:n_member + n_realtime]

    fix_user = driver_ids[n_member + n_realtime:n_member + n_realtime + n_fix]



    return member, realtime_user, fix_user



def parse_path_endpoints(raw_path, row_index=None):

    """

    Convert a scalar path such as '1;2;6;5;' into its origin and

    destination nodes.



    Returns

    -------

    origin, destination, normalized_path



    Returns (None, None, None) for an empty choiceset entry.

    """



    # Unwrap NumPy arrays only if they contain exactly one scalar value.

    if isinstance(raw_path, np.ndarray):

        if raw_path.size == 0:

            return None, None, None



        if raw_path.size == 1:

            raw_path = raw_path.item()

        else:

            # An array containing multiple choiceset cells is not one path.

            all_empty = all(

                isinstance(value, np.ndarray) and value.size == 0

                for value in raw_path.ravel()

            )



            if all_empty:

                return None, None, None



            raise ValueError(

                "Expected one path string but received an entire array. "

                f"row_index={row_index}, "

                f"shape={raw_path.shape}, "

                f"value={raw_path!r}"

            )



    # Handle lists and tuples similarly.

    if isinstance(raw_path, (list, tuple)):

        if len(raw_path) == 0:

            return None, None, None



        if len(raw_path) == 1:

            raw_path = raw_path[0]

        else:

            raise ValueError(

                "Expected one path string but received a list of paths. "

                f"row_index={row_index}, value={raw_path!r}"

            )



    if raw_path is None:

        return None, None, None



    # Handle pandas/NumPy missing values.

    try:

        if pd.isna(raw_path):

            return None, None, None

    except (TypeError, ValueError):

        pass



    if not isinstance(raw_path, str):

        raise TypeError(

            "Path must be a string. "

            f"row_index={row_index}, "

            f"type={type(raw_path).__name__}, "

            f"value={raw_path!r}"

        )



    raw_path = raw_path.strip()



    if not raw_path:

        return None, None, None



    # Catch array representations accidentally converted to strings.

    if raw_path.startswith("[array(") or "dtype=" in raw_path:

        return None, None, None



    parts = [

        value.strip()

        for value in raw_path.split(";")

        if value.strip()

    ]



    if len(parts) < 2:

        return None, None, None



    try:

        nodes = [

            int(float(value))

            for value in parts

        ]

    except ValueError as exc:

        raise ValueError(

            "The path contains a nonnumeric node. "

            f"row_index={row_index}, path={raw_path!r}"

        ) from exc



    normalized_path = ";".join(

        str(node) for node in nodes

    ) + ";"



    return nodes[0], nodes[-1], normalized_path



# Module-level cache for the Baltimore free-flow adjacency (v32).
# Built once per process from input_link.csv with pandas; the earlier
# concern about Dijkstra cost was really the csv-module load, and only
# a handful of ODs need fallback paths anyway.
_baltimore_adj_cache = None

def _baltimore_adjacency():
    """Adjacency {from_node: [(to_node, free_flow_time_min), ...]}."""
    global _baltimore_adj_cache
    if _baltimore_adj_cache is not None:
        return _baltimore_adj_cache
    links = pd.read_csv('DTALite_Files/input_link.csv',
                        usecols=lambda c: c in ('from_node_id', 'to_node_id',
                                                'free_flow_time', 'length',
                                                'free_speed'))
    adj = {}
    has_fft = 'free_flow_time' in links.columns
    for _f, _t, _fft, _ln, _fs in zip(links['from_node_id'],
                                      links['to_node_id'],
                                      links['free_flow_time'] if has_fft else [None] * len(links),
                                      links['length'],
                                      links['free_speed']):
        try:
            _w = float(_fft)
        except (TypeError, ValueError):
            _w = float('nan')
        if not (_w > 0):
            # free-flow time from length (miles) / free_speed (mph) * 60
            try:
                _w = float(_ln) / float(_fs) * 60.0
            except (TypeError, ValueError, ZeroDivisionError):
                continue
        if not (_w > 0):
            continue
        adj.setdefault(int(_f), []).append((int(_t), _w))
    _baltimore_adj_cache = adj
    return adj





def _baltimore_fallback_paths(missing_ods):
    """Free-flow shortest paths (Dijkstra) for ODs with no choice set.

    Restored in v32: the v25 single-node placeholders made DTALite
    silently drop those agents, desyncing input/output agent counts.
    With the pandas-based adjacency build this runs in seconds for
    the handful of missing ODs.
    """
    import heapq
    adj = _baltimore_adjacency()
    out = {}
    for _oz, _dz, _o, _d in missing_ods:
        _o, _d = int(_o), int(_d)
        if _o == _d:
            out[(_oz, _dz)] = [_o]
            continue
        dist = {_o: 0.0}
        prev = {}
        pq = [(0.0, _o)]
        found = False
        while pq:
            _du, _u = heapq.heappop(pq)
            if _u == _d:
                found = True
                break
            if _du > dist.get(_u, float('inf')):
                continue
            for _v, _w in adj.get(_u, ()):
                _nd = _du + _w
                if _nd < dist.get(_v, float('inf')):
                    dist[_v] = _nd
                    prev[_v] = _u
                    heapq.heappush(pq, (_nd, _v))
        if not found and _d not in prev:
            # No free-flow path exists; leave a single-node path so the
            # agent still appears (same last resort as before).
            out[(_oz, _dz)] = [_o]
            continue
        path = [_d]
        while path[-1] != _o:
            path.append(prev[path[-1]])
        path.reverse()
        out[(_oz, _dz)] = path
    return out
# Module-level cache for SiouxFalls_net.xlsx weights (v26).
# Four pd.read_excel() calls each re-parse the entire xlsx via openpyxl
# (~3 min each = 13 min total). Values are static; load once per process.
_xlsx_weights_cache = None

def _load_xlsx_weights():
    """Load weights/realweights/meanstd28/meanstd2 from xlsx, cached."""
    global _xlsx_weights_cache
    if _xlsx_weights_cache is not None:
        return _xlsx_weights_cache
    weights = pd.read_excel(
        'DTALite_Files/SiouxFalls_net.xlsx',
        sheet_name='weights',
        usecols='A:F',
        skiprows=5,
        header=None
    ).values
    realweights = pd.read_excel(
        'DTALite_Files/SiouxFalls_net.xlsx',
        sheet_name='weights',
        usecols='J:O',
        skiprows=5,
        header=None
    ).values
    meanstd28 = pd.read_excel(
        'DTALite_Files/SiouxFalls_net.xlsx',
        sheet_name='weights',
        usecols='A:E',
        skiprows=0,
        nrows=3,
        header=None,
    ).values
    meanstd2 = pd.read_excel(
        'DTALite_Files/SiouxFalls_net.xlsx',
        sheet_name='weights',
        usecols='H:L',
        skiprows=0,
        nrows=3,
        header=None,
    ).values
    _xlsx_weights_cache = (weights, realweights, meanstd28, meanstd2)
    return _xlsx_weights_cache


def msa(bigloop, p, p_fix, p_realtime, seed=1, network='siouxfalls',
        engine=None):

    netconfig.configure(network)
    _engine = _engine_mod.resolve(engine)

    start_time = time.time()



    temp_agent_data = pd.read_csv('DTALite_Files/input_agent_initial.csv')



    inputagent = temp_agent_data.values.tolist()



    dsize = len(inputagent)



    if netconfig.is_baltimore():
        # No per-minute seed file: iteration 1 runs on free-flow times.
        # traveltimecal falls back to length/speed whenever a
        # (timestamp, from, to) key is absent from the TDlink map, so an
        # empty table is exactly the free-flow seed (avoids a ~2GB CSV).
        temp_tdlink = pd.DataFrame()
        # No seed row count to cap TD reads with: None makes every
        # downstream TDLinkMOE read take the full table (its real row
        # count). Capping at len(temp_tdlink) = 0 emptied them all and
        # silently priced predict/actual/realtime routes at free-flow.
        num_tdlink_rows = None
    else:
        temp_tdlink = pd.read_csv('DTALite_Files/Each iteration.csv')
        num_tdlink_rows = len(temp_tdlink)



    # Frozen background (v1.2): the MPR split applies to internal agents
    # only. Background agents (ID >= 60,000,000) are in no group, so no
    # later write loop touches their paths. These are row positions, not
    # agent IDs: internal rows are the rows whose agent_id is < 60M.
    _agent_ids = pd.to_numeric(temp_agent_data["agent_id"]).to_numpy()
    internal_rows = np.where(_agent_ids < BACKGROUND_ID_MIN)[0]
    n_int, n_ee, n_wu = count_agent_bands(_agent_ids)
    print("  [background] internal=%d, EE=%d, warmup=%d (frozen)"
          % (n_int, n_ee, n_wu), flush=True)
    member, realtime_user, fix_user = dividerand(internal_rows, p, p_realtime, p_fix, seed=seed)

    # member, realtime_user, fix_user = dividerand_matlab(bigloop)



    if netconfig.is_baltimore():
        import pickle as _pickle
        with open('DTALite_Files/choice_sets.pkl', 'rb') as _fh:
            _choice_dict = _pickle.load(_fh)
        # Same shapes the Sioux Falls branch produces: choiceset is a
        # 2-D object array of ';'-joined node-id strings indexed
        # [od_row, route_col]; routelocation rows are [o, d, 1, col, row].
        # Baltimore ODs are zones (mirrors the MATLAB od_path_map).
        # Fallback for agent ODs with no precomputed choice set
        # (rare ODs + intrazonal): free-flow shortest path.
        _agent_ods = {}
        for _ar in temp_agent_data.itertuples():
            _oz = int(float(_ar.from_zone_id))
            _dz = int(float(_ar.to_zone_id))
            if (_oz, _dz) not in _choice_dict and (_oz, _dz) not in _agent_ods:
                _agent_ods[(_oz, _dz)] = (int(float(_ar.from_origin_node_id)),
                                          int(float(_ar.to_destination_node_id)))
        if _agent_ods:
            # v32: real free-flow shortest paths for missing ODs
            # (Dijkstra restored; see _baltimore_fallback_paths).
            _fb = _baltimore_fallback_paths(
                [(_oz, _dz, _o, _d) for (_oz, _dz), (_o, _d) in _agent_ods.items()])
            for _od, _path in _fb.items():
                _choice_dict[_od] = [_path]
            print(f"  [baltimore] Dijkstra fallback paths for "
                  f"{len(_fb)} missing ODs", flush=True)
        _od_list = sorted(_choice_dict.keys())
        _k_max = max(len(_v) for _v in _choice_dict.values())
        choiceset = np.empty((len(_od_list), _k_max), dtype=object)
        _rl = []
        # Optimization (result-identical): join each distinct path once;
        # duplicate slots (multiplicity encoding) share the same string
        # object instead of rebuilding an identical string per slot.
        _joined_paths = {}
        for _ri, (_oz, _dz) in enumerate(_od_list):
            _paths = _choice_dict[(_oz, _dz)]
            for _ci, _path in enumerate(_paths):
                _key = tuple(_path)
                _joined = _joined_paths.get(_key)
                if _joined is None:
                    _joined = ';'.join(str(_n) for _n in _path)
                    _joined_paths[_key] = _joined
                choiceset[_ri, _ci] = _joined
                _rl.append([_oz, _dz, 1, _ci, _ri])
            for _ci in range(len(_paths), _k_max):
                choiceset[_ri, _ci] = None
        routelocation = np.array(_rl)
        # The matrix holds every string now; _choice_dict (the full
        # unpickled path lists) is not referenced again in this run.
        del _choice_dict, _od_list, _joined_paths
        resource_profiler.snapshot("choice_set_loaded", iteration=bigloop, duration_s=time.time() - start_time)
    else:
        mat = loadmat('DTALite_Files/choice set no overlap try.mat', simplify_cells = True)



        choiceset = mat['finallist'].T



        routelocation = []



        for row_idx in range(choiceset.shape[0]):

            for col_idx in range(choiceset.shape[1]):



                route_string = choiceset[row_idx, col_idx]



                if not isinstance(route_string, str):

                    continue



                parts = route_string.strip(';').split(';')



                o = float(parts[0])

                d = float(parts[-1])



                routelocation.append([o,d,1,col_idx,row_idx])



        routelocation = np.array(routelocation)



    od_to_column = {}



    for row in routelocation:

        o = int(row[0])

        d = int(row[1])

        col = int(row[3])



        if (o, d) not in od_to_column:

            od_to_column[(o, d)] = col



    if netconfig.is_baltimore():
        # agent_weights.csv: agent_id,pref in input_agent.csv row order.
        # Match by agent_id so the mapping survives any row reordering.
        _wdf = pd.read_csv('DTALite_Files/agent_weights.csv')
        _pref_by_agent = dict(zip(_wdf['agent_id'].astype(str),
                                  _wdf['pref'].astype(int)))
        # Pref coverage (fixB certain): background agents may have no
        # pref (placeholder 1, never tournamented), but an internal
        # agent silently defaulting to pref 1 prices it with the
        # wrong person's preferences.
        _missing_pref = [int(_aid) for _aid in temp_agent_data['agent_id']
                         if int(_aid) < BACKGROUND_ID_MIN
                         and str(_aid) not in _pref_by_agent]
        if _missing_pref:
            raise ValueError(
                "%d internal agent(s) missing from agent_weights.csv, "
                "e.g. %s" % (len(_missing_pref), _missing_pref[:5]))
        _bad_pref = [(int(_aid), _pref_by_agent[str(_aid)])
                     for _aid in temp_agent_data['agent_id']
                     if int(_aid) < BACKGROUND_ID_MIN
                     and _pref_by_agent.get(str(_aid), 1) < 1]
        if _bad_pref:
            raise ValueError(
                "internal agent(s) with pref < 1, e.g. %s" % (_bad_pref[:5],))
        user = np.array([
            [int(_aid), _pref_by_agent.get(str(_aid), 1)]
            for _aid in temp_agent_data['agent_id']
        ], dtype=int)
    else:
        user = pd.read_excel(

            'DTALite_Files/SiouxFalls_net.xlsx',

            sheet_name='users',

            usecols = 'A:B',

            nrows = dsize

        ).values



    weights, realweights, meanstd28, meanstd2 = _load_xlsx_weights()



    meanstd28 = meanstd28[1:3].astype(float)

    meanstd2 = meanstd2[1:3].astype(float)



    a0 = np.zeros((dsize, 3))



    # Extract only the numeric columns needed. np.asarray(inputagent)
    # would build a fixed-width unicode array sized by the longest
    # path_node_sequence string (~8k chars x 15 cols x 1.07M rows
    # = 485 GiB on Baltimore) and die before iteration 1.
    a0[:, 0] = [float(_r[6]) for _r in inputagent]
    a0[:, 1] = [float(_r[4]) for _r in inputagent]
    a0[:, 2] = [float(_r[5]) for _r in inputagent]



    a = np.floor(a0)




    cc = np.zeros(25)






    prev_choice = None
    prev_rposition = None



    _pbar = get_pbar(bigloop, total=20)
    # MSA convergence: stop early if no agent changes routes for
    # 3 consecutive iterations (min 10, max 18). This is a pre-registered
    # criterion: a fixed point with cc==0 is mathematically stable, and
    # further MSA iterations with diminishing weights (1/itr) cannot move it.
    _converged_streak = 0
    _min_itr = 10
    _required_streak = 3
    # Smoke-test knob (env DTALITE_MSA_MAX_ITR): cap the MSA loop below
    # 18 iterations. Production runs never set this; the default is the
    # full 18. The smoke test sets 2 to check plumbing (files, manifest,
    # per-iteration runtime) without waiting for convergence.
    _max_itr = int(os.environ.get("DTALITE_MSA_MAX_ITR", "18"))
    _max_itr = max(1, min(18, _max_itr))
    # Optimization caches (result-identical): see normalize_route_path
    # and normalize_choiceset_slot below. Defined before the iteration
    # loop so entries persist across iterations and the predict/actual
    # phases, which reuse the last iteration's definitions.
    _normalize_slot_cache = {}
    _normalize_str_cache = {}
    for itr in range(1, _max_itr + 1):
        _iter_t0 = time.time()

        _pbar.set_description(f"Bigloop {bigloop} itr {itr}/18")



        (

            choice,

            final_rposition,

            nchoice,

            pre_rposition,

            ttt

        ) = assignment(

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

            num_tdlink_rows

        )






        # choiceset has shape [od_index, route_index] (transposed).



        n_od, n_routes = choiceset.shape





        def _normalize_route_path_uncached(raw_path):

            """

            Convert one choiceset cell into a valid path string and node list.



            Returns

            -------

            normalized_path : str or None

                Example: "1;2;6;5;"

            nodes : list[int] or None

                Example: [1, 2, 6, 5]

            """



            if raw_path is None:

                return None, None



            # Handle MATLAB-loaded empty arrays and scalar arrays.

            if isinstance(raw_path, np.ndarray):

                if raw_path.size == 0:

                    return None, None



                if raw_path.size == 1:

                    raw_path = raw_path.item()

                else:

                    # An array with multiple elements is not one route string.

                    return None, None



            # Handle NaN values.

            try:

                if pd.isna(raw_path):

                    return None, None

            except (TypeError, ValueError):

                pass



            if not isinstance(raw_path, str):

                return None, None



            raw_path = raw_path.strip()



            if not raw_path:

                return None, None



            try:

                nodes = [

                    int(float(part.strip()))

                    for part in raw_path.split(";")

                    if part.strip()

                ]

            except (TypeError, ValueError):

                return None, None



            if len(nodes) < 2:

                return None, None



            normalized_path = ";".join(

                str(node) for node in nodes

            ) + ";"



            return normalized_path, nodes







        def normalize_route_path(raw_path):
            # Optimization (result-identical): normalization is a pure
            # function of the raw string, so memoize it, including
            # invalid strings -> (None, None). Non-str inputs (None,
            # arrays, NaN) go straight through uncached. Callers only
            # read the returned node list ([0]/[-1]); never mutate it.
            if isinstance(raw_path, str):
                _cached = _normalize_str_cache.get(raw_path)
                if _cached is None:
                    _cached = _normalize_route_path_uncached(raw_path)
                    _normalize_str_cache[raw_path] = _cached
                return _cached
            return _normalize_route_path_uncached(raw_path)

        def normalize_choiceset_slot(od_index, route_index):
            # Optimization (result-identical): lazy per-(OD row, slot)
            # cache. The choiceset never changes during a run, so a
            # slot's normalized result, valid or (None, None), is fixed.
            _key = (od_index, route_index)
            _cached = _normalize_slot_cache.get(_key)
            if _cached is None:
                _cached = normalize_route_path(
                    choiceset[od_index, route_index])
                _normalize_slot_cache[_key] = _cached
            return _cached

        # =====================================================

        # Put each agent's selected path in inputagent

        # =====================================================



        # Fixed users are included: their tournament-chosen path has to
        # be written too, or they simulate on the initial file's path
        # every iteration (Baltimore's initial file has no paths).
        # member/realtime_user/fix_user hold internal rows only
        # (see the dividerand call above), so background paths
        # are never written here.
        for j in list(member) + list(realtime_user) + list(fix_user):

            # choice / final_rposition are the post-realtime OD and route
            # indices (transposed choiceset: [od_index, route_index]).

            od_index = int(choice[j])

            route_index = int(final_rposition[j])

            if not (

                0 <= od_index < n_od

                and 0 <= route_index < n_routes

            ):

                # Skip out-of-bounds indices (see note above).

                continue

            selected_path, nodes = normalize_choiceset_slot(
                od_index, route_index)

            if selected_path is None:

                # Skip agents with no valid path (e.g. realtime user with
                # no valid realtime route). Their path stays at the
                # previous iteration's value. (Was ValueError; too strict
                # for production runs with mixed user types.)

                continue



            inputagent[j][11] = selected_path
            # DTALite requires path endpoints to match OD nodes
            _nd = [x.strip() for x in str(selected_path).split(';') if x.strip()]
            if len(_nd) >= 2:
                inputagent[j][4] = _nd[0]
                inputagent[j][5] = _nd[-1]



        columns = ['agent_id', 'tour_id', 'from_zone_id', 'to_zone_id', 'from_origin_node_id', 'to_destination_node_id', 'departure_time_in_min','demand_type', 'PCE', 'information_type', 'vehicle_age', 'path_node_sequence', 'vehicle_type', 'pricing_type', 'value_of_time']



        pd.DataFrame(

            inputagent,

            columns =columns

        ).to_csv(

            'DTALite_Files/input_agent.csv', index = False

        )



        _dt_t0 = time.time()
        _call_log = "DTALite_Files/dtalite_itr%d.log" % itr
        clear_stale_outputs("DTALite_Files")
        if _engine == "pysim":
            with open(_call_log, "w") as _lf:
                _engine_mod.run_pysim(
                    "DTALite_Files", dtalite_timeout(),
                    "bigloop=%d, itr=%d" % (bigloop, itr), stdout=_lf, iteration=itr)
        else:
            try:
                with open(_call_log, "w") as _lf:
                    run_dtalite_call(
                        [r"DTALite_Files/DTALite.exe"], phase="dtalite_iteration", iteration=itr, cwd = 'DTALite_Files',
                        timeout=dtalite_timeout(),
                        stdout=_lf, stderr=subprocess.STDOUT,
                    )
            except subprocess.TimeoutExpired:
                raise RuntimeError(
                    f"DTALite.exe timed out after {dtalite_timeout()}s (bigloop={bigloop}, itr={itr})")
        print(f"  [timing] DTALite call took {time.time() - _dt_t0:.1f}s (itr={itr})", flush=True)
        check_dtalite_outputs("bigloop %d itr %d" % (bigloop, itr), _call_log, since=_dt_t0)
        _pbar.update(1)

        sanitize_dtalite_outputs()
        resource_profiler.snapshot("msa_iteration" , iteration=itr, duration_s=time.time() - _iter_t0, bigloop=bigloop)



        shutil.copyfile(

            'DTALite_Files/output_LinkTDMOE.csv',

            'DTALite_Files/iteration_LinkTDMOE.csv'

        )



        if itr > 1:

            # MATLAB counts agents whose *route* changed (msa.m cc block).

            # Under the transposed choiceset, `choice` holds the OD index

            # (never changes per agent); the route index is final_rposition.

            # Convergence counts internal agents only; background agents
            # keep their frozen paths, so their rposition never changes.
            cc[itr - 1] = np.sum(final_rposition[internal_rows] != prev_rposition[internal_rows])

            # Convergence check: 3 consecutive iterations with zero changes
            if cc[itr - 1] == 0:
                _converged_streak += 1
            else:
                _converged_streak = 0
            if itr >= _min_itr and _converged_streak >= _required_streak:
                print("MSA converged at iteration %d "
                      "(no route changes for %d iterations)" %
                      (itr, _required_streak), flush=True)
                break



        prev_choice = np.array(choice)
        prev_rposition = np.array(final_rposition)






    shutil.copyfile(

        'DTALite_Files/output_agent.csv',

        f"DTALite_Files/{bigloop}UOinfor_agent.csv"

    )






    shutil.copyfile(

        'DTALite_Files/output_agent.csv',

        'DTALite_Files/UOinfor_agent.csv'

    )



    shutil.copyfile(

        'DTALite_Files/output_LinkMOE.csv',

        'DTALite_Files/UOinfor_LinkMOE.csv'

    )



    shutil.copyfile(

        'DTALite_Files/output_LinkMOE.csv',

        f"DTALite_Files/{bigloop}UOinfor_LinkMOE.csv"

    )



    shutil.copyfile(

        'DTALite_Files/output_LinkTDMOE.csv',

        'DTALite_Files/UOinfor_LinkTDMOE.csv'

    )



    shutil.copyfile(

        'DTALite_Files/output_LinkTDMOE.csv',

        f"DTALite_Files/{bigloop}UOinfor_LinkTDMOE.csv"

    )



    (

        pre_choice,

        pre_rposition,

        pre_tt,

        pre_ttt,

        pre_inform

    ) = assignment(

        2,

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

        num_tdlink_rows

    )



    # FIX (parity): write the PREDICTED paths into inputagent before running
    # DTALite, mirroring MATLAB msa.m lines 236-249 and the actual phase below.
    # Previously this wrote the stale iteration-18 paths.
    for j in range(dsize):
        if is_background_agent(inputagent[j][0]):
            # Frozen background: keep the given path, never the
            # tournament-predicted route for this row.
            continue



        _p = choiceset[
            int(pre_choice[j]), int(pre_rposition[j])
        ]
        _norm, _norm_nodes = normalize_choiceset_slot(
            int(pre_choice[j]), int(pre_rposition[j]))
        if _norm is not None:
            inputagent[j][11] = _norm
            inputagent[j][4] = _norm_nodes[0]
            inputagent[j][5] = _norm_nodes[-1]
        else:
            print(f"  [predict-validate] bigloop={bigloop} agent={inputagent[j][0]}: "
                  f"predicted route invalid ({_p!r}), keeping prior path", flush=True)
            if normalize_route_path(inputagent[j][11])[0] is None:
                raise RuntimeError(
                    f"bigloop={bigloop} phase=predict agent={inputagent[j][0]}: "
                    f"predicted route invalid and no prior path to fall back to")



    pd.DataFrame(inputagent, columns=columns).to_csv('DTALite_Files/input_agent.csv', index = False)



    _dt_t0 = time.time()
    _call_log = "DTALite_Files/dtalite_predict.log"
    clear_stale_outputs("DTALite_Files")
    if _engine == "pysim":
        with open(_call_log, "w") as _lf:
            _engine_mod.run_pysim(
                "DTALite_Files", dtalite_timeout(),
                "bigloop=%d, phase=predict" % bigloop, stdout=_lf)
    else:
        try:
            with open(_call_log, "w") as _lf:
                run_dtalite_call(
                    [r"DTALite_Files/DTALite.exe"], phase="dtalite_predict", iteration=None, cwd = 'DTALite_Files',
                    timeout=dtalite_timeout(),
                    stdout=_lf, stderr=subprocess.STDOUT,
                )
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                f"DTALite.exe timed out after {dtalite_timeout()}s (bigloop={bigloop}, phase=predict)")
    print(f"  [timing] DTALite call took {time.time() - _dt_t0:.1f}s (phase=predict)", flush=True)
    check_dtalite_outputs("bigloop %d predict" % bigloop, _call_log, since=_dt_t0)

    sanitize_dtalite_outputs()






    shutil.copyfile(

        'DTALite_Files/output_LinkMOE.csv',

        f"DTALite_Files/{bigloop}predict_LinkMOE.csv"

    )






    _pbar.set_description(f"Bigloop {bigloop} predict+comassign")
    _pbar.update(1)
    if os.environ.get('DTALITE_VERBOSE') == '1':
        print('#' * 20)
        print('\n' * 5)
        print('Starting comassignment')
        print('\n' * 5)
        print('#' * 20)
        print(f"It's been {time.time() - start_time} seconds")



    (

        com_choice,

        com_rposition,

        com_tt,

        com_ttt,

        com_inform,

        pre_choice,
        com_rows

    ) = comassignment(

        100,

        choiceset,

        user,

        routelocation,

        realweights,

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

        engine=_engine

    )



    # com_choice/com_rposition arrive in phase order (see
    # comassignment); map them to file rows by the returned row
    # indices. The old prefix loop assigned phase-grouped choices
    # to file rows by position, which is only correct when the
    # input file is sorted by departure time.
    for _k, _row in enumerate(com_rows):
        if is_background_agent(inputagent[_row][0]):
            # Frozen background: keep the given path.
            continue



        _p = choiceset[
            int(com_choice[_k]), int(com_rposition[_k])
        ]
        _norm, _norm_nodes = normalize_choiceset_slot(
            int(com_choice[_k]), int(com_rposition[_k]))
        if _norm is not None:
            inputagent[_row][11] = _norm
            inputagent[_row][4] = _norm_nodes[0]
            inputagent[_row][5] = _norm_nodes[-1]
        else:
            print(f"  [actual-validate] bigloop={bigloop} agent={inputagent[_row][0]}: "
                  f"predicted route invalid ({_p!r}), keeping prior path", flush=True)
            if normalize_route_path(inputagent[_row][11])[0] is None:
                raise RuntimeError(
                    f"bigloop={bigloop} phase=actual agent={inputagent[_row][0]}: "
                    f"predicted route invalid and no prior path to fall back to")



    pd.DataFrame(inputagent, columns=columns).to_csv('DTALite_Files/input_agent.csv', index = False)



    _dt_t0 = time.time()
    _call_log = "DTALite_Files/dtalite_actual.log"
    clear_stale_outputs("DTALite_Files")
    if _engine == "pysim":
        with open(_call_log, "w") as _lf:
            _engine_mod.run_pysim(
                "DTALite_Files", dtalite_timeout(),
                "bigloop=%d, phase=actual" % bigloop, stdout=_lf)
    else:
        try:
            with open(_call_log, "w") as _lf:
                run_dtalite_call(
                    [r"DTALite_Files/DTALite.exe"], phase="dtalite_actual", iteration=None, cwd = 'DTALite_Files',
                    timeout=dtalite_timeout(),
                    stdout=_lf, stderr=subprocess.STDOUT,
                )
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                f"DTALite.exe timed out after {dtalite_timeout()}s (bigloop={bigloop}, phase=actual)")
    print(f"  [timing] DTALite call took {time.time() - _dt_t0:.1f}s (phase=actual)", flush=True)
    check_dtalite_outputs("bigloop %d actual" % bigloop, _call_log, since=_dt_t0)

    sanitize_dtalite_outputs()



    shutil.copyfile(

        'DTALite_Files/output_agent.csv',

        f"DTALite_Files/{bigloop}actual_agent.csv"

    )



    shutil.copyfile(

        'DTALite_Files/output_LinkMOE.csv',

        f"DTALite_Files/{bigloop}actual_LinkMOE.csv"

    )






    _pbar.set_description(f"Bigloop {bigloop} done")
    _pbar.update(1)
    resource_profiler.snapshot("msa_end", iteration=bigloop, duration_s=time.time() - start_time)
    _pbar.close()
