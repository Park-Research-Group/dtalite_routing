"""
msa_ue.py
=========

UE-guidance variant of ``msa.py``.

This is a copy of ``msa.msa`` with the guidance mechanism changed: instead
of giving guided members the tournament-selected UO (user-optimal /
personalized) route from the choice set, every guided member receives its
route from a UE (user-equilibrium) reference solution loaded from
``ue_routes.csv``.

What differs from the Proposed (UO-guidance) version
-----------------------------------------------------
- ``msa_ue(bigloop, p, p_fix, p_realtime, ue_routes_path, seed=1)`` takes
  one extra required argument: the path to ``ue_routes.csv``.  The CSV has
  two columns: an agent-id column (header containing ``agent_id``) and a
  route-path column (header containing ``path``; ``scenarios_ue.py`` writes
  it as ``path_node_sequence``) with format ``"n1;n2;...;nK;"``.  Column
  names are detected flexibly by substring match.  ``agent_id`` values are
  the agent_ids in ``input_agent_initial.csv`` column 0.  The ``j`` loop
  variable is a ROW POSITION (0..dsize-1), not an agent_id: with sampled
  demand the agent_ids are sparse, so every ``ue_route`` lookup maps the
  position to its agent_id first via ``inputagent[j][0]``.  The CSV must be
  generated from the SAME demand file as ``input_agent_initial.csv`` (36k vs
  54k alignment is by ``agent_id``), and it is loaded once, before the MSA
  iteration loop.
- In the MSA iteration loop (injection point A), guided members get
  ``inputagent[j][11] = ue_route[int(inputagent[j][0])]`` instead of the
  choiceset lookup.
  A missing ``agent_id`` raises ``KeyError`` immediately (fail fast -- a
  silent UO fallback would contaminate the guidance).
- In the predict phase (injection point B), guided members again receive
  their UE route; non-members keep the tournament-predicted UO path.

What is NOT changed
-------------------
- The ``assignment()`` tournament still runs (its outputs are kept for
  bookkeeping), the ``dividerand`` MPR split logic is untouched, and the
  ``comassignment`` actual phase still models real user reaction to the
  guidance.
- Output CSV names and formats are identical to ``msa.py`` so downstream
  analysis code works unchanged.

Known side effect
-----------------
v41 note: ``myfile{bigloop}.mat`` (``cc``/``rprime``/``linkV``) is no longer
saved (see README). ``cc`` is still computed in the convergence block
but not written out; ``rprime`` is no longer accumulated.
"""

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
import warnings

import netconfig

import engine as _engine_mod
import resource_profiler





# DTALite executable
# ---------------------------------------------------------------------------
# DTALite.exe is a Windows binary. On Linux (e.g. UVA Rivanna) it is launched
# under Wine instead: ``wine DTALite.exe`` with cwd='DTALite_Files'.
# Requirements on Linux: the ``wine`` command on PATH, and ``mfc140.dll``
# sitting next to DTALite.exe inside DTALite_Files/.
# Note the bare exe name on Linux: with cwd='DTALite_Files' the child process
# resolves it *after* chdir, whereas Windows resolves the 'DTALite_Files/...'
# path against the parent directory.
import platform as _platform

if _platform.system() == 'Windows':
    DTALITE_CMD = ['DTALite_Files/DTALite.exe']
else:
    # Linux (e.g. UVA Rivanna): prefer the NATIVE DTALite build -- drop the
    # `DTALite` binary into DTALite_Files/ next to the inputs (see README).
    # Falls back to the Windows exe under Wine (needs mfc140.dll beside it).
    # NOTE: './DTALite' carries no directory prefix because, with
    # cwd='DTALite_Files', the child resolves it *after* chdir. This also
    # holds inside RunX/ sandboxes: parallel_msa.py copytrees the whole
    # DTALite_Files/ folder (binary included) and chdirs into RunX/.
    if os.path.isfile(os.path.join('DTALite_Files', 'DTALite')):
        DTALITE_CMD = ['./DTALite']
    else:
        DTALITE_CMD = ['wine', 'DTALite.exe']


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



    total_share = p + p_realtime + p_fix

    if total_share > 1:

        warnings.warn(

            f"User-type shares sum to {total_share:.3f} > 1 "

            f"(p={p}, p_realtime={p_realtime}, p_fix={p_fix}); "

            "the fix_user group takes the remainder after the member "

            "and realtime groups, so it is smaller than p_fix implies."

        )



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






def _baltimore_fallback_paths(missing_ods):
    """Free-flow shortest node path for each missing (oz, dz).

    missing_ods: iterable of (oz, dz, origin_node, dest_node).
    Returns { (oz, dz): [nodes] }.  Dijkstra on free_flow_time from
    input_link.csv; intrazonal (origin == dest) -> single-node path.
    """
    import csv as _csv
    import heapq as _hq
    adj = {}
    with open('DTALite_Files/input_link.csv', newline='',
              encoding='utf-8-sig') as _fh:
        for _row in _csv.DictReader(_fh):
            try:
                _u = int(float(_row['from_node_id']))
                _v = int(float(_row['to_node_id']))
                _t_raw = _row.get('free_flow_time')
                if _t_raw:
                    _t = float(_t_raw)
                else:
                    _t = float(_row['length']) / float(_row['free_speed']) * 60.0
            except (ValueError, TypeError, KeyError):
                continue
            if _t > 0:
                adj.setdefault(_u, []).append((_v, _t))
    out = {}
    for _oz, _dz, _o, _d in missing_ods:
        if _o == _d:
            out[(_oz, _dz)] = [_o]
            continue
        _dist = {_o: 0.0}
        _prev = {}
        _pq = [(0.0, _o)]
        _done = False
        while _pq:
            _du, _u = _hq.heappop(_pq)
            if _u == _d:
                _done = True
                break
            if _du > _dist.get(_u, float('inf')):
                continue
            for _v, _t in adj.get(_u, ()):
                _nd = _du + _t
                if _nd < _dist.get(_v, float('inf')):
                    _dist[_v] = _nd
                    _prev[_v] = _u
                    _hq.heappush(_pq, (_nd, _v))
        if _done:
            _path = [_d]
            while _path[-1] != _o:
                _path.append(_prev[_path[-1]])
            out[(_oz, _dz)] = _path[::-1]
    return out


def msa_ue(bigloop, p, p_fix, p_realtime, ue_routes_path, seed=1,
           network='siouxfalls', engine=None):
    """
    UE-guidance variant of ``msa``: guided members receive UE routes from
    ``ue_routes.csv`` instead of the tournament-selected UO route.

    Parameters
    ----------
    bigloop, p, p_fix, p_realtime : as in ``msa.msa``.
    ue_routes_path : str or path-like (required, no default)
        Path to ``ue_routes.csv`` with an agent-id column (header containing
        ``agent_id``) and a route-path column (header containing ``path``;
        ``scenarios_ue.py`` writes ``path_node_sequence``), format
        ``"n1;n2;...;nK;"``.  Column headers are matched flexibly by
        substring.  ``agent_id`` must cover the same agent index space as
        the demand file (0..dsize-1), so the CSV has to be generated from
        the SAME demand file as ``DTALite_Files/input_agent_initial.csv``
        (36k vs 54k alignment is by ``agent_id``).  A missing or unreadable
        path raises immediately.
    seed : RNG seed for ``dividerand`` (user-type assignment). Default: 1.

    Known side effect
    -----------------
    v41 note: ``myfile{bigloop}.mat`` is no longer saved (see README).
    ``cc`` is still computed in the convergence block but not written out;
    ``rprime`` is no longer accumulated.
    """

    netconfig.configure(network)
    _engine = _engine_mod.resolve(engine)

    start_time = time.time()



    temp_agent_data = pd.read_csv('DTALite_Files/input_agent_initial.csv')



    inputagent = temp_agent_data.values.tolist()



    dsize = len(inputagent)



    if netconfig.is_baltimore():
        # Free-flow seed via the traveltimecal length/speed fallback
        # (see msa.py); avoids a ~2GB per-minute CSV.
        temp_tdlink = pd.DataFrame()
        # No seed row count to cap TD reads with: None makes every
        # downstream TDLinkMOE read take the full table. Capping at
        # len(temp_tdlink) = 0 emptied them all and silently priced
        # predict/actual/realtime routes at free-flow (see msa.py).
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
        _agent_ods = {}
        for _ar in temp_agent_data.itertuples():
            _oz = int(float(_ar.from_zone_id))
            _dz = int(float(_ar.to_zone_id))
            if (_oz, _dz) not in _choice_dict and (_oz, _dz) not in _agent_ods:
                _agent_ods[(_oz, _dz)] = (int(float(_ar.from_origin_node_id)),
                                          int(float(_ar.to_destination_node_id)))
        if _agent_ods:
            _fb = _baltimore_fallback_paths(
                [(_oz, _dz, _o, _d) for (_oz, _dz), (_o, _d) in _agent_ods.items()])
            for _od, _path in _fb.items():
                _choice_dict[_od] = [_path]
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



    weights = pd.read_excel(

        'DTALite_Files/SiouxFalls_net.xlsx',

        sheet_name='weights',

        usecols = 'A:F',

        skiprows = 5,

        header = None

    ).values



    realweights = pd.read_excel(

        'DTALite_Files/SiouxFalls_net.xlsx',

        sheet_name='weights',

        usecols = 'J:O',

        skiprows = 5,

        header = None

    ).values



    meanstd28 = pd.read_excel(

        'DTALite_Files/SiouxFalls_net.xlsx',

        sheet_name ='weights',

        usecols = 'A:E',

        skiprows = 0,

        nrows = 3,

        header = None,

    ).values



    meanstd2 = pd.read_excel(

        'DTALite_Files/SiouxFalls_net.xlsx',

        sheet_name = 'weights',

        usecols = 'H:L',

        skiprows = 0,

        nrows = 3,

        header = None,

    ).values



    meanstd28 = meanstd28[1:3].astype(float)

    meanstd2 = meanstd2[1:3].astype(float)



    a0 = np.zeros((dsize, 3))



    for i in range(dsize):

        a0[i, 0] = inputagent[i][6]

        a0[i, 1] = inputagent[i][4]

        a0[i, 2] = inputagent[i][5]



    a = np.floor(a0)




    cc = np.zeros(25)






    prev_choice = None
    prev_rposition = None



    _pbar = get_pbar(bigloop, total=20)

    # =====================================================
    # UE-guidance routes (loaded once, before the MSA loop)
    # =====================================================
    # ue_routes.csv must be generated from the SAME demand file as
    # DTALite_Files/input_agent_initial.csv.  `ue_route` is keyed by
    # agent_id (input_agent_initial.csv column 0), while `member` holds
    # dividerand ROW POSITIONS (0..dsize-1): with sampled demand the
    # agent_ids are sparse, so positions != agent_ids.  Every ue_route
    # lookup/validation below therefore maps a position to its agent_id
    # via inputagent[j][0] first.  36k vs 54k alignment is by agent_id,
    # so a CSV from the wrong demand silently misaligns -- hence the
    # explicit coverage check below.
    if ue_routes_path is None:
        raise ValueError(
            "ue_routes_path is required (no default); pass the path to "
            "ue_routes.csv."
        )
    # Column names are detected flexibly: scenarios_ue.py writes the agent-id
    # column under the demand file's own header (fuzzy-matched "agent_id"),
    # and older runs may use a different path-column name.  Match by
    # normalized substring instead of requiring exact headers.
    _ue_df = pd.read_csv(ue_routes_path)
    _ue_cols = list(_ue_df.columns)
    _ue_lowered = {c: str(c).strip().lower() for c in _ue_cols}
    _ue_agent_col = next(
        (c for c in _ue_cols if "agent_id" in _ue_lowered[c]), None)
    _ue_path_col = next(
        (c for c in _ue_cols
         if c != _ue_agent_col and "path" in _ue_lowered[c]), None)
    if _ue_agent_col is None or _ue_path_col is None:
        raise ValueError(
            f"ue_routes.csv ({ue_routes_path!r}) has unexpected columns "
            f"{_ue_cols}; expected an agent_id column and a path column."
        )
    if _ue_df[_ue_agent_col].duplicated().any():
        _dups = _ue_df.loc[
            _ue_df[_ue_agent_col].duplicated(), _ue_agent_col].unique()[:5]
        raise ValueError(
            f"ue_routes.csv ({ue_routes_path!r}) has duplicate agent_id rows, "
            f"e.g. {list(_dups)}"
        )
    ue_route = dict(zip(
        _ue_df[_ue_agent_col].astype(int),
        _ue_df[_ue_path_col].astype(str),
    ))
    del _ue_df
    # MINOR 1 fix: catch NaN/empty paths that .astype(str) turns into 'nan'
    _bad = [k for k, v in ue_route.items() if not v or not v.strip() or v == 'nan']
    if _bad:
        raise ValueError(
            f"ue_routes.csv ({ue_routes_path!r}) has empty/invalid "
            f"routes ({_ue_path_col!r}) for {len(_bad)} agent(s), "
            f"e.g. {_bad[:5]}"
        )
    member_set = set(int(x) for x in member)
    # member holds dividerand ROW POSITIONS, not agent_ids: map each
    # guided member's position to its agent_id (inputagent column 0)
    # before comparing against ue_route's agent_id keys.  (With sampled
    # demand the agent_ids are sparse, so comparing positions directly
    # would report nearly every guided member as missing.)  member_set
    # itself stays positions: the predict phase below tests `jj in
    # member_set` with jj a row position.
    _member_agent_ids = set(int(inputagent[int(x)][0]) for x in member)
    _missing_guided = _member_agent_ids - set(ue_route.keys())
    if _missing_guided:
        raise KeyError(
            f"ue_routes.csv ({ue_routes_path!r}) is missing UE routes for "
            f"{len(_missing_guided)} guided agent(s), e.g. "
            f"{sorted(_missing_guided)[:5]}. The CSV must cover every guided "
            "member and must come from the SAME demand file as "
            "input_agent_initial.csv (36k vs 54k alignment by agent_id)."
        )

    # Smoke-test knob (env DTALITE_MSA_MAX_ITR): cap the MSA loop below
    # 18 iterations. Production runs never set this; the default is the
    # full 18. See msa.py for the rationale.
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



        # Fix/realtime paths first (fixB comprehensive, mirroring
        # msa.py): the iteration writer used to write only member UE
        # routes, so fixed and real-time agents simulated on their
        # initial/template path every iteration and the iteration
        # TD times never reflected their assignment.
        for j in list(realtime_user) + list(fix_user):
            jj = int(j)
            od_index = int(choice[jj])
            route_index = int(final_rposition[jj])
            if not (0 <= od_index < n_od and 0 <= route_index < n_routes):
                continue
            selected_path, _nodes = normalize_choiceset_slot(
                od_index, route_index)
            if selected_path is None:
                continue
            inputagent[jj][11] = selected_path
            if len(_nodes) >= 2:
                inputagent[jj][4] = _nodes[0]
                inputagent[jj][5] = _nodes[-1]

        # member holds internal rows only (see the dividerand
        # call above), so background agents never receive UE
        # routes here.
        for j in member:

            # UE-guidance variant: guided members receive their UE
            # equilibrium route from ue_routes.csv instead of the
            # tournament-selected UO route.  Fail fast on a missing
            # agent_id so a silent UO fallback can never contaminate
            # the guidance.

            jj = int(j)
            # j is a dividerand row POSITION; ue_route is keyed by
            # agent_id, so map it via inputagent column 0 first.
            _aid = int(inputagent[jj][0])

            if _aid not in ue_route:

                raise KeyError(

                    "Agent "

                    f"{_aid} (bigloop={bigloop}) missing from UE routes "

                    f"file {ue_routes_path!r}. ue_routes.csv must be "

                    "generated from the SAME demand file as "

                    "input_agent_initial.csv (36k vs 54k alignment by "

                    "agent_id)."

                )



            _norm, _norm_nodes = normalize_route_path(ue_route[_aid])
            if _norm is not None:
                inputagent[j][11] = _norm
                inputagent[j][4] = _norm_nodes[0]
                inputagent[j][5] = _norm_nodes[-1]
            else:
                print(f"  [ue-validate] bigloop={bigloop} agent={inputagent[j][0]}: "
                      f"UE route invalid ({ue_route[_aid]!r}), keeping prior path", flush=True)
                if normalize_route_path(inputagent[j][11])[0] is None:
                    raise RuntimeError(
                        f"bigloop={bigloop} phase=ue-route agent={inputagent[j][0]}: "
                        f"UE route invalid and no prior path to fall back to")



        columns = ['agent_id', 'tour_id', 'from_zone_id', 'to_zone_id', 'from_origin_node_id', 'to_destination_node_id', 'departure_time_in_min','demand_type', 'PCE', 'information_type', 'vehicle_age', 'path_node_sequence', 'vehicle_type', 'pricing_type', 'value_of_time']



        pd.DataFrame(

            inputagent,

            columns =columns

        ).to_csv(

            'DTALite_Files/input_agent.csv', index = False,

            lineterminator="\r\n"

        )



        _dt_t0 = time.time()
        clear_stale_outputs("DTALite_Files")
        if _engine == "pysim":
            _engine_mod.run_pysim(
                "DTALite_Files", dtalite_timeout(),
                "bigloop=%d, itr=%d" % (bigloop, itr), iteration=itr)
        else:
            try:
                run_dtalite_call(DTALITE_CMD, phase="dtalite_iteration", iteration=itr, cwd = 'DTALite_Files',
                    timeout=dtalite_timeout(),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL)
            except subprocess.TimeoutExpired:
                raise RuntimeError(
                    f"DTALite.exe timed out after {dtalite_timeout()}s (bigloop={bigloop}, itr={itr})")
        _pbar.update(1)
        # Same debug.log pointer as the predict check below: no
        # per-call log is written here (stdout goes to DEVNULL via
        # dtalite_kwargs), so the helper only uses it in its message.
        check_dtalite_outputs("bigloop %d itr %d" % (bigloop, itr),
                              "DTALite_Files/debug.log", since=_dt_t0)

        sanitize_dtalite_outputs()
        resource_profiler.snapshot("msa_ue_iteration" , iteration=itr, duration_s=time.time() - _iter_t0, bigloop=bigloop)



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



    # UE-guidance variant: guided members receive their UE route in the
    # predict phase; non-members keep the tournament-predicted UO path.
    # (The comassignment "actual" phase below is deliberately untouched:
    # it models real user reaction to the guidance.)
    for j in range(dsize):
        if is_background_agent(inputagent[j][0]):
            # Frozen background: keep the given path, never the
            # tournament-predicted route for this row.
            continue

        jj = int(j)

        if jj in member_set:
            # jj is a dividerand row POSITION; ue_route is keyed by
            # agent_id, so map it via inputagent column 0 first.
            _aid = int(inputagent[jj][0])

            if _aid not in ue_route:

                raise KeyError(

                    "Agent "

                    f"{_aid} (bigloop={bigloop}) missing from UE routes "

                    f"file {ue_routes_path!r}."

                )

            _norm, _norm_nodes = normalize_route_path(ue_route[_aid])
            if _norm is not None:
                inputagent[j][11] = _norm
                inputagent[j][4] = _norm_nodes[0]
                inputagent[j][5] = _norm_nodes[-1]
            else:
                print(f"  [ue-validate] bigloop={bigloop} agent={inputagent[j][0]}: "
                      f"UE route invalid ({ue_route[_aid]!r}), keeping prior path", flush=True)
                if normalize_route_path(inputagent[j][11])[0] is None:
                    raise RuntimeError(
                        f"bigloop={bigloop} phase=ue-route agent={inputagent[j][0]}: "
                        f"UE route invalid and no prior path to fall back to")

        else:

            _p_ue = choiceset[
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
                      f"predicted route invalid ({_p_ue!r}), keeping prior path", flush=True)
                if normalize_route_path(inputagent[j][11])[0] is None:
                    raise RuntimeError(
                        f"bigloop={bigloop} phase=predict agent={inputagent[j][0]}: "
                        f"predicted route invalid and no prior path to fall back to")



    pd.DataFrame(inputagent, columns=columns).to_csv('DTALite_Files/input_agent.csv', index = False, lineterminator="\r\n")



    _dt_t0 = time.time()
    clear_stale_outputs("DTALite_Files")
    if _engine == "pysim":
        _engine_mod.run_pysim(
            "DTALite_Files", dtalite_timeout(),
            "bigloop=%d, phase=predict" % bigloop)
    else:
        try:
            run_dtalite_call(DTALITE_CMD, phase="dtalite_predict", iteration=None, cwd = 'DTALite_Files',
                    timeout=dtalite_timeout(),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                f"DTALite.exe timed out after {dtalite_timeout()}s (bigloop={bigloop}, phase=predict)")

    # Fail loud here (as msa.py does) instead of letting a later
    # pandas read die with a context-free EmptyDataError. No
    # per-call log is written here (stdout goes to DEVNULL via
    # dtalite_kwargs), so point at DTALite's own debug.log.
    check_dtalite_outputs("bigloop %d predict" % bigloop, "DTALite_Files/debug.log", since=_dt_t0)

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
    # indices. Rows from no phase keep their iteration paths.
    for _k, _row in enumerate(com_rows):
        if is_background_agent(inputagent[_row][0]):
            # Frozen background: keep the given path.
            continue



        _p_ue = choiceset[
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
                  f"predicted route invalid ({_p_ue!r}), keeping prior path", flush=True)
            if normalize_route_path(inputagent[_row][11])[0] is None:
                raise RuntimeError(
                    f"bigloop={bigloop} phase=actual agent={inputagent[_row][0]}: "
                    f"predicted route invalid and no prior path to fall back to")



    pd.DataFrame(inputagent, columns=columns).to_csv('DTALite_Files/input_agent.csv', index = False, lineterminator="\r\n")



    _dt_t0 = time.time()
    clear_stale_outputs("DTALite_Files")
    if _engine == "pysim":
        _engine_mod.run_pysim(
            "DTALite_Files", dtalite_timeout(),
            "bigloop=%d, phase=actual" % bigloop)
    else:
        try:
            run_dtalite_call(DTALITE_CMD, phase="dtalite_actual", iteration=None, cwd = 'DTALite_Files',
                    timeout=dtalite_timeout(),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                f"DTALite.exe timed out after {dtalite_timeout()}s (bigloop={bigloop}, phase=actual)")

    # Same debug.log pointer as the predict check above.
    check_dtalite_outputs("bigloop %d actual" % bigloop,
                          "DTALite_Files/debug.log", since=_dt_t0)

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
    resource_profiler.snapshot("msa_ue_end", iteration=bigloop, duration_s=time.time() - start_time)
    _pbar.close()


