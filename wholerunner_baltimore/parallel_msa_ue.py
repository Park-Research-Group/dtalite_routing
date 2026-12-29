"""
parallel_msa_ue.py
==================

UE-guidance variant of ``parallel_msa.py``.

Identical sandboxing machinery (``RunX/`` per iteration), but every worker
runs ``msa_ue.msa_ue`` instead of ``msa.msa``: guided members receive their
routes from a UE reference solution (``ue_routes.csv``) rather than the
tournament-selected UO route.

The parallel-safe entry points are:

- ``msa_parallel_ue``  -> ``msa_ue.msa_ue`` (takes the extra ``ue_routes_path``
  argument, threaded through from the orchestrator)
- ``run_parallel_msa_ue`` -> orchestrator over a ``(bigloop, p, p_fix,
  p_realtime)`` schedule, threading ``ue_routes_path`` into every worker task

All other helpers (``assignment_parallel``, ``comassignment_parallel``,
``fixedcomassignment_parallel``, ``comrealtimeassignment_parallel``,
``realtimeassignment_fast_parallel``, ``runner_schedule``) are unchanged
from ``parallel_msa.py``.
"""

import contextlib
import multiprocessing
import os
import shutil
import subprocess
import sys
import threading
import time
import warnings

# Import the *modules* (not the functions) so the underlying implementations
# stay patchable / mockable in tests: e.g. ``msa_ue.msa_ue = fake`` works because
# the worker resolves the attribute at call time.
import msa_ue as _msa_mod
import assignment as _assignment_mod
import realtimeassignment as _realtime_mod
import engine as _engine_mod


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Name of the shared DTALite working folder (relative to the repo root).
SOURCE_DIR = "DTALite_Files"
NETWORK_SOURCE_DIRS = {
    "siouxfalls": "DTALite_Files",
    "baltimore": "baltimore_files",
}

#: Sandbox folders are named ``Run0``, ``Run1``, ... under the repo root.
SANDBOX_PREFIX = "Run"


# A single bigloop that produces no result within this long is treated
# as hung: fail with a clear error instead of blocking forever (which
# used to hang runner_parallel.py -- and therefore wholerunner --
# indefinitely at 100%%).
BIGLOOP_TIMEOUT_S = 3600

#: Per-bigloop wall-clock budget, measured from the bigloop's own start.
#: A bigloop still pending after this long is killed and marked failed (then retried
#: once) instead of holding the whole sweep hostage.
PER_BIGLOOP_TIMEOUT_S = 3000

#: Worker self-watchdog (see parallel_msa.py): os._exit(2) if the worker is
#: still alive after this long. Backstop for worker-side hangs.
WORKER_WATCHDOG_S = 3300

#: Retries for a failed/timed-out bigloop before permanent failure.
MAX_RETRIES = 1


# Floor for the dynamic (peer-median) timeout. A module variable rather
# than a literal so the tests can shrink it; production never touches it.
_DYNAMIC_TIMEOUT_FLOOR_S = 1800.0


def _timeouts_for_network(network):
    """(per-bigloop, worker watchdog, one-wave absolute, dynamic?) seconds.

    The module constants above are sized for Sioux Falls (~40-45 min
    per bigloop) and Sioux Falls keeps them exactly, dynamic tightening
    included.

    Baltimore needs real numbers instead of scaled-up guesses. A
    Proposed or UE-guidance bigloop makes up to 26 DTALite calls -- 18
    MSA iterations, the six comassignment phases, predict and actual --
    and a 700k-agent UE iteration took about 58 minutes end to end with
    emissions on, Python included. Even if emissions off doesn't help
    at all, 26 calls at that pace plus the assignment work between them
    lands somewhere around a day, and a heavier seed or a slower week
    on the lab box could stretch it well past that. The old 12 h cap
    couldn't hold a healthy bigloop, let alone a slow one. 48 h gives
    roughly twice the expected worst case, which is the right shape
    for a hang guard: a bigloop that's actually stuck in DTALite dies
    much sooner on the per-call timeout (progress.dtalite_timeout,
    2 h for Baltimore), so this cap only has to catch Python-side
    hangs and workers that stop making progress between calls.

    Dynamic tightening stays off for Baltimore. Bigloops in one sweep
    aren't peers there -- a 0% MPR bigloop runs every real-time phase
    and a 100% one runs almost none of them, and convergence can end
    one bigloop at iteration 12 and the next at 18 -- so twice the
    median of whichever bigloops happened to finish first isn't
    evidence that a slower one is hung. Sioux Falls bigloops are
    homogeneous enough that the dynamic cap earns its keep.

    DTALITE_BIGLOOP_TIMEOUT_S overrides the per-bigloop budget for
    either network; the watchdog and the batch backstop keep their
    margins over whatever it says. These budgets only decide when a
    run is declared hung. They can't change what a bigloop that
    finishes computes.
    """
    if network == 'baltimore':
        per_bigloop, watchdog_margin, absolute_margin = 48*3600.0, 3600.0, 7200.0
        dynamic = False
    else:
        per_bigloop = float(PER_BIGLOOP_TIMEOUT_S)
        watchdog_margin = float(WORKER_WATCHDOG_S) - per_bigloop
        absolute_margin = float(BIGLOOP_TIMEOUT_S) - per_bigloop
        dynamic = True
    raw = os.environ.get('DTALITE_BIGLOOP_TIMEOUT_S')
    if raw:
        try:
            override = float(raw)
        except ValueError:
            override = 0.0
        if override > 0:
            per_bigloop = override
    return (per_bigloop, per_bigloop + watchdog_margin,
            per_bigloop + absolute_margin, dynamic)


# Budgets for the batch currently running; run_parallel_msa_ue() sets
# this from the network before each batch.
_ACTIVE_TIMEOUTS = _timeouts_for_network('siouxfalls')



def _result_names(bigloop):
    """Per-iteration result files produced for a given ``bigloop``."""
    i = bigloop
    return [
    # Harvest every file wholerunner collect requires (_BIGLOOP_REQUIRED);
    # omitting UOinfor LinkMOE/TDMOE made collect reject every bigloop.
        f"{i}UOinfor_agent.csv",
        f"{i}UOinfor_LinkMOE.csv",
        f"{i}UOinfor_LinkTDMOE.csv",
        f"{i}predict_LinkMOE.csv",
        f"{i}actual_agent.csv",
        f"{i}actual_LinkMOE.csv",
    ]


# ---------------------------------------------------------------------------
# Sandbox helpers
# ---------------------------------------------------------------------------

def sandbox_path(run_id, repo_root=None):
    """Absolute path of the ``RunX`` sandbox directory."""
    repo_root = os.path.abspath(repo_root or os.getcwd())
    return os.path.join(repo_root, f"{SANDBOX_PREFIX}{run_id}")


def stage_run_dir(run_id, source_dir=SOURCE_DIR, repo_root=None):
    """
    Create ``Run{run_id}/`` and copy the DTALite inputs into
    ``Run{run_id}/DTALite_Files/``.

    Any stale sandbox left by a crashed run is removed first.  Returns the
    absolute sandbox path.
    """
    repo_root = os.path.abspath(repo_root or os.getcwd())
    run_dir = sandbox_path(run_id, repo_root)
    src = os.path.join(repo_root, source_dir)
    dst = os.path.join(run_dir, SOURCE_DIR)

    if not os.path.isdir(src):
        raise FileNotFoundError(
            f"Source DTALite folder not found: {src}"
        )

    if os.path.exists(run_dir):
        warnings.warn(f"Removing stale sandbox: {run_dir}")
        shutil.rmtree(run_dir, ignore_errors=True)

    # dirs_exist_ok=True: a retry after a crashed run can find the
    # sandbox half-removed (the rmtree above uses ignore_errors=True),
    # and without this the copy fails with FileExistsError.
    shutil.copytree(src, dst, dirs_exist_ok=True)
    # bigloop1-fix: staged inputs must never carry another run's outputs.
    # The sweep sandbox accumulates {n}actual_/{n}predict_/{n}UOinfor_ files
    # via collect_results, so a late-staging Run would otherwise inherit them.
    for _stale in os.listdir(dst):
        if _stale and _stale[0].isdigit() and (
            "actual_" in _stale or "predict_" in _stale or "UOinfor_" in _stale
        ):
            _stale_path = os.path.join(dst, _stale)
            if os.path.isfile(_stale_path):
                os.remove(_stale_path)
    return run_dir


def collect_results(run_dir, bigloop, dest_dir=SOURCE_DIR):
    """
    Copy one iteration's result files from ``RunX/DTALite_Files/`` back to
    the real ``DTALite_Files/`` folder.

    Files that were not produced are skipped with a warning.  Returns the list
    of files actually copied.
    """
    src_dir = os.path.join(os.path.abspath(run_dir), SOURCE_DIR)
    dest_dir = os.path.abspath(dest_dir)
    os.makedirs(dest_dir, exist_ok=True)

    copied = []
    for name in _result_names(bigloop):
        src = os.path.join(src_dir, name)
        if os.path.isfile(src):
            shutil.copyfile(src, os.path.join(dest_dir, name))
            copied.append(name)
        else:
            warnings.warn(
                f"Expected result file not produced in {run_dir}: {name}"
            )
    return copied



def cleanup_run_dir(run_dir):
    """Delete the ``RunX`` sandbox directory to reclaim disk space."""
    shutil.rmtree(os.path.abspath(run_dir), ignore_errors=True)


@contextlib.contextmanager
def _sandbox_cwd(run_dir):
    """
    Temporarily ``chdir`` into the sandbox so every relative
    ``DTALite_Files/...`` path used by the existing code (including the
    ``DTALite.exe`` subprocess calls) resolves inside ``RunX/``.
    """
    prev = os.getcwd()
    os.chdir(os.path.abspath(run_dir))
    try:
        yield
    finally:
        os.chdir(prev)


# ---------------------------------------------------------------------------
# Parallel-safe versions of the pipeline functions
# ---------------------------------------------------------------------------

def msa_parallel_ue(bigloop, p, p_fix, p_realtime, ue_routes_path,
                    run_id=None, repo_root=None, keep_on_failure=True,
                    cleanup=True, msa_fn=None, seed=1,
                    network='siouxfalls', engine=None):
    """
    Parallel-safe version of ``msa_ue.msa_ue`` (UE-guidance MSA).

    Stages ``RunX/``, runs the full MSA pipeline inside it (including the
    ``DTALite.exe`` calls), copies that iteration's results back to the real
    ``DTALite_Files/`` and deletes the sandbox.

    Parameters
    ----------
    bigloop, p, p_fix, p_realtime : as in ``msa_ue.msa_ue``.
    ue_routes_path : path to ``ue_routes.csv`` (required; see
        ``msa_ue.msa_ue`` -- the CSV must be generated from the SAME demand
        file, with ``agent_id`` values 0..dsize-1).  Relative paths resolve
        against the repo root, not the sandbox: it is resolved to absolute
        before workers ``chdir`` into ``RunX/``.
    run_id : sandbox number; defaults to ``bigloop`` (``Run{bigloop}/``).
    repo_root : repo root containing ``DTALite_Files/``; defaults to cwd.
    keep_on_failure : if True, a failed run keeps its ``RunX/`` folder on
        disk for inspection instead of deleting it.
    cleanup : if False, the sandbox is left on disk even on success (used
        by ``run_parallel_msa_ue`` to harvest shared result files afterwards).
    msa_fn : optional
        ``(bigloop, p, p_fix, p_realtime, ue_routes_path)`` callable used
        instead of ``msa_ue.msa_ue``.  Testing hook: on Windows (spawn start
        method) monkeypatching ``msa_ue.msa_ue`` does not propagate into worker
        processes, so pass the fake explicitly.  Must be a top-level
        function to survive pickling to the workers.
    seed : RNG seed for ``dividerand`` (user-type assignment). Default: 1.
    """
    run_id = bigloop if run_id is None else run_id
    repo_root = os.path.abspath(repo_root or os.getcwd())
    _engine = _engine_mod.resolve(engine)
    source_dir = NETWORK_SOURCE_DIRS.get(network, SOURCE_DIR)
    dest_dir = os.path.join(repo_root, source_dir)

    run_dir = stage_run_dir(run_id, source_dir=source_dir, repo_root=repo_root)
    try:
        with _sandbox_cwd(run_dir):
            # Mirror runner.py's per-iteration setup inside the sandbox.
            shutil.copyfile(
                os.path.join(SOURCE_DIR, "input_agent_initial.csv"),
                os.path.join(SOURCE_DIR, "input_agent.csv"),
            )
            # Resolve ue_routes_path against the absolute repo_root, so it
            # stays valid inside the RunX/ sandbox after chdir.
            _ue_path = os.path.abspath(os.path.join(repo_root, ue_routes_path))
            if msa_fn is not None:
                msa_fn(bigloop, p, p_fix, p_realtime, _ue_path)
            else:
                _msa_mod.msa_ue(bigloop, p, p_fix, p_realtime, _ue_path,
                                seed=seed, network=network, engine=_engine)

        copied = collect_results(run_dir, bigloop, dest_dir=dest_dir)
    except Exception:
        if not keep_on_failure:
            cleanup_run_dir(run_dir)
        else:
            warnings.warn(
                f"Run {run_id} failed; sandbox kept at {run_dir} for inspection."
            )
        raise
    else:
        if cleanup:
            cleanup_run_dir(run_dir)

    return {"bigloop": bigloop, "run_id": run_id,
            "run_dir": run_dir, "results": copied}


def assignment_parallel(run_dir, itr, choiceset, user, routelocation, weights,
                        meanstd28, meanstd2, member, fix_user, realtime_user,
                        a0, inputagent, bigloop, dsize, num_tdlink_rows):
    """
    Parallel-safe version of ``assignment.assignment``.

    ``run_dir`` must be a staged sandbox (see ``stage_run_dir``); the call
    executes with cwd inside it so all ``DTALite_Files/...`` file access is
    isolated.  Signature is otherwise identical to ``assignment.assignment``.
    """
    with _sandbox_cwd(run_dir):
        return _assignment_mod.assignment(
            itr, choiceset, user, routelocation, weights, meanstd28, meanstd2,
            member, fix_user, realtime_user, a0, inputagent, bigloop, dsize,
            num_tdlink_rows,
        )


def comassignment_parallel(run_dir, itr, choiceset, user, routelocation,
                           weights, meanstd28, meanstd2, member, fix_user,
                           realtime_user, a0, inputagent, bigloop, dsize,
                           num_tdlink_rows):
    """
    Parallel-safe version of ``assignment.comassignment``.

    ``run_dir`` must be a staged sandbox (see ``stage_run_dir``); otherwise
    identical to ``assignment.comassignment``.
    """
    with _sandbox_cwd(run_dir):
        return _assignment_mod.comassignment(
            itr, choiceset, user, routelocation, weights, meanstd28, meanstd2,
            member, fix_user, realtime_user, a0, inputagent, bigloop, dsize,
            num_tdlink_rows,
        )


def fixedcomassignment_parallel(run_dir, itr, choiceset, routelocation,
                                nchoice, rposition, weights, meanstd28,
                                meanstd2, user, fix_user, dsize,
                                num_tdlink_rows):
    """
    Parallel-safe version of ``assignment.fixedcomassignment``.

    ``run_dir`` must be a staged sandbox (see ``stage_run_dir``); otherwise
    identical to ``assignment.fixedcomassignment``.
    """
    with _sandbox_cwd(run_dir):
        return _assignment_mod.fixedcomassignment(
            itr, choiceset, routelocation, nchoice, rposition, weights,
            meanstd28, meanstd2, user, fix_user, dsize, num_tdlink_rows,
        )


def comrealtimeassignment_parallel(run_dir, itr, choiceset, routelocation,
                                   phlength, realtime_user, nchoice,
                                   rposition, weights, meanstd28, meanstd2,
                                   user, bigloop, dsize, num_tdlink_rows):
    """
    Parallel-safe version of
    ``realtimeassignment.comrealtimeassignment``.

    ``run_dir`` must be a staged sandbox (see ``stage_run_dir``); otherwise
    identical to ``realtimeassignment.comrealtimeassignment``.
    """
    with _sandbox_cwd(run_dir):
        return _realtime_mod.comrealtimeassignment(
            itr, choiceset, routelocation, phlength, realtime_user, nchoice,
            rposition, weights, meanstd28, meanstd2, user, bigloop, dsize,
            num_tdlink_rows,
        )


def realtimeassignment_fast_parallel(run_dir, itr, choiceset, routelocation,
                                     phlength, realtime_user, nchoice,
                                     rposition, bigloop, dsize,
                                     num_tdlink_rows):
    """
    Parallel-safe version of
    ``realtimeassignment.realtimeassignment_fast``.

    ``run_dir`` must be a staged sandbox (see ``stage_run_dir``); otherwise
    identical to ``realtimeassignment.realtimeassignment_fast``.
    """
    with _sandbox_cwd(run_dir):
        return _realtime_mod.realtimeassignment_fast(
            itr, choiceset, routelocation, phlength, realtime_user, nchoice,
            rposition, bigloop, dsize, num_tdlink_rows,
        )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def runner_schedule(n=11):
    """
    Reproduce ``runner.py``'s (bigloop, p, p_fix, p_realtime) schedule for
    ``n`` iterations.
    """
    schedule = []
    for i in range(n):
        if i == 0:
            p, p_realtime, p_fix = 0.001, 0.4, 0.6
        else:
            p = 0.1 * i
            p_fix = (1 - p) * 0.6
            p_realtime = (1 - p) * 0.4
        schedule.append((i, p, p_fix, p_realtime))
    return schedule


def _worker_initializer():
    """Arm the watchdog for this worker process.

    _task_process calls this once, at the start of the only bigloop the
    process will ever run. The pool version armed it once per reused
    worker, which measured worker lifetime rather than task time: at
    one worker, the first bigloop's watchdog would fire in the middle
    of a healthy later bigloop. Now the two are the same interval, and
    the budget sits above the per-bigloop timeout so the parent's
    orderly kill normally happens first. This is the backstop for when
    the parent itself can't act.
    """
    def _watchdog():
        # Spawned workers re-import this module; the budget arrives via
        # env (set by run_parallel_msa_ue), not parent globals.
        budget = float(os.environ.get('DTALITE_WORKER_WATCHDOG_S',
                                      WORKER_WATCHDOG_S))
        time.sleep(budget)
        try:
            sys.stderr.write(
                "\nWORKER WATCHDOG: worker still alive after %ds; "
                "it is stuck -- forcing os._exit(2)\n" % budget)
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(2)

    t = threading.Thread(target=_watchdog, daemon=True,
                         name="worker-watchdog")
    t.start()


class SweepResults(list):
    """Per-bigloop result dicts with an explicit failure record.

    Behaves as a plain list of the successful per-bigloop result dicts,
    plus a ``failures`` attribute mapping bigloop -> error string.
    """

    def __init__(self, results=(), failures=None):
        super().__init__(results)
        self.failures = dict(failures or {})


def _msa_ue_worker(task):
    """
    Top-level worker entry point (must stay top-level for pickling with the
    *spawn* start method on Windows).  ``task`` is a plain dict of keyword
    arguments for ``msa_parallel_ue``.

    The parent times the bigloop from the moment it launches this
    process, so no start-timestamp file is needed any more.
    """
    task = {k: v for k, v in task.items() if not k.startswith("_")}
    return msa_parallel_ue(**task)



def _kill_worker_tree(proc):
    """Kill one worker process and everything it launched.

    taskkill /F /T on Windows takes the whole tree, DTALite child
    included, even though progress.py starts DTALite in its own process
    group. POSIX gets SIGKILL on the worker itself; a DTALite child in
    its own session can survive that, which is the same limit the old
    pool-wide kill had, and production runs on Windows. Scoped to this
    one worker on purpose: a hung bigloop shouldn't take healthy
    siblings down with it.
    """
    if proc is None or not proc.is_alive():
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/PID", str(proc.pid), "/T"],
                capture_output=True, timeout=10,
            )
        else:
            os.kill(proc.pid, 9)  # SIGKILL
    except Exception:
        pass
    try:
        proc.terminate()
    except Exception:
        pass
    proc.join(timeout=10)


def _task_process(worker_fn, task, result_queue):
    """Run one bigloop in this process and report the outcome.

    The watchdog gets armed here, at the start of the only task this
    process will ever run, so worker lifetime and task time are the
    same thing and the watchdog can't fire during a later bigloop
    because an earlier one used up most of the budget. Failures go
    back as the same "Type: message" string the pool version recorded,
    with the traceback printed to the log where somebody can read it.
    """
    _worker_initializer()
    try:
        outcome = ("ok", worker_fn(task))
    except BaseException as exc:  # noqa: BLE001 -- report, never vanish
        import traceback
        traceback.print_exc()
        outcome = ("error", "%s: %s" % (type(exc).__name__, exc))
    result_queue.put(outcome)
    result_queue.close()
    result_queue.join_thread()


def _run_batch(task_list, max_workers, repo_root, msa_fn, seed,
               worker_fn):
    """Run one batch of bigloop tasks to completion-or-failure.

    Returns ``(ok, failed)`` where ``ok`` maps bigloop -> result dict and
    ``failed`` maps bigloop -> human-readable error string.

    Every bigloop gets a fresh worker process, and at most
    ``max_workers`` of them run at once. That one choice is what makes
    the timeouts honest at any worker count. The old process pool
    reused workers, so its lifetime watchdog and its batch-level
    absolute cap were both sized as if every task started at once;
    forcing Baltimore to one worker then killed a healthy serial sweep
    partway through, and the retry walked into the same wall. Now the
    per-bigloop budget measures one bigloop from the moment its process
    launches, the watchdog covers that same process and nothing after
    it, and the batch backstop scales with the number of waves,
    ceil(tasks / workers), so a serial sweep gets a serial sweep's
    worth of time. When the workers cover the tasks -- Sioux Falls in
    production -- there's one wave and every budget is what it was.

    Guarantees:
    * Per-bigloop failures (task exception, worker death/crash, timeout)
      are recorded, never raised: the batch always returns.
    * A timed-out bigloop's worker tree gets killed on its own. Healthy
      siblings keep running, where the pool version had to break the
      whole pool and fail everything still pending.
    * The dynamic timeout (2x the median peer duration, once >=3
      bigloops finish, where the network enables it) works from true
      task durations. It used to record time since batch submission,
      which serially is a cumulative total, not a duration.
    * Sandboxes are left untouched on disk; the caller decides cleanup.
    """
    import math
    import queue as _queue

    ok = {}
    failed = {}
    if not task_list:
        return ok, failed
    max_workers = max(1, min(max_workers, len(task_list)))
    per_bigloop, watchdog_s, one_wave_s, dynamic = _ACTIVE_TIMEOUTS
    # Spawned workers re-import this module, so the watchdog budget
    # travels by environment, not by parent globals.
    os.environ['DTALITE_WORKER_WATCHDOG_S'] = str(watchdog_s)
    waves = math.ceil(len(task_list) / max_workers)
    batch_cap_s = waves * per_bigloop + (one_wave_s - per_bigloop)

    context = multiprocessing.get_context()
    pending = list(task_list)
    active = []  # dicts: task, proc, queue, started
    completed_durations = []
    batch_started = time.monotonic()

    def _budget():
        if dynamic and len(completed_durations) >= 3:
            median = sorted(completed_durations)[
                len(completed_durations) // 2]
            return min(per_bigloop,
                       max(_DYNAMIC_TIMEOUT_FLOOR_S, 2.0 * median))
        return per_bigloop

    try:
        while pending or active:
            while pending and len(active) < max_workers:
                task = pending.pop(0)
                result_queue = context.Queue()
                proc = context.Process(
                    target=_task_process,
                    args=(worker_fn, task, result_queue))
                started = time.monotonic()
                proc.start()
                active.append({"task": task, "proc": proc,
                               "queue": result_queue,
                               "started": started})
            time.sleep(0.5)
            now = time.monotonic()
            budget = _budget()
            still_active = []
            for record in active:
                task, proc = record["task"], record["proc"]
                bl = task["bigloop"]
                outcome = None
                try:
                    outcome = record["queue"].get_nowait()
                except _queue.Empty:
                    pass
                except Exception:
                    outcome = None
                if outcome is not None:
                    proc.join(timeout=10)
                    if proc.is_alive():
                        # Result in hand but the process won't leave:
                        # the observed teardown hang. The result counts,
                        # the process doesn't get to hold the batch.
                        _kill_worker_tree(proc)
                    if outcome[0] == "ok":
                        ok[bl] = outcome[1]
                        completed_durations.append(now - record["started"])
                    else:
                        failed[bl] = outcome[1]
                    continue
                if not proc.is_alive():
                    proc.join()
                    # The worker may have put its outcome and exited
                    # between the queue check above and is_alive();
                    # one re-check now that it's known dead keeps a
                    # finished bigloop from being recorded as a crash.
                    try:
                        outcome = record["queue"].get_nowait()
                    except Exception:
                        outcome = None
                    if outcome is not None:
                        if outcome[0] == "ok":
                            ok[bl] = outcome[1]
                            completed_durations.append(
                                now - record["started"])
                        else:
                            failed[bl] = outcome[1]
                        continue
                    # No outcome and no process: the watchdog's
                    # os._exit(2), a crash, or an external kill.
                    failed[bl] = (
                        "worker process died without a result "
                        "(exit code %s) after %.0fs; watchdog kill or "
                        "crash" % (proc.exitcode, now - record["started"]))
                    continue
                elapsed = now - record["started"]
                if elapsed > budget:
                    failed[bl] = (
                        "timed out after %.0fs (budget %.0fs); "
                        "worker killed" % (elapsed, budget))
                    _kill_worker_tree(proc)
                    continue
                still_active.append(record)
            active = still_active
            if (pending or active) and now - batch_started > batch_cap_s:
                # Backstop for the backstops. The per-task budget should
                # have resolved everything by now -- the cap allows every
                # wave its full budget plus margin -- so reaching it means
                # the bookkeeping above is stuck, not that work is slow.
                for record in active:
                    bl = record["task"]["bigloop"]
                    if bl not in ok and bl not in failed:
                        failed[bl] = (
                            "batch backstop: %.0fs elapsed over %d wave(s) "
                            "(cap %.0fs); worker killed"
                            % (now - batch_started, waves, batch_cap_s))
                    _kill_worker_tree(record["proc"])
                for task in pending:
                    failed.setdefault(
                        task["bigloop"],
                        "batch backstop: never started within %.0fs "
                        "(%d wave(s))" % (batch_cap_s, waves))
                pending, active = [], []
    finally:
        for record in active:
            _kill_worker_tree(record["proc"])
    return ok, failed


def run_parallel_msa_ue(schedule, ue_routes_path, max_workers=None,
                        repo_root=None, keep_on_failure=True, msa_fn=None,
                        seed=1, network='siouxfalls', engine=None,
                        max_retries=MAX_RETRIES):
    """
    Run many UE-guidance MSA iterations concurrently, one sandbox
    (``RunX/``) per iteration.

    Parameters
    ----------
    schedule : list of ``(bigloop, p, p_fix, p_realtime)`` tuples, e.g. from
        ``runner_schedule()``.
    ue_routes_path : path to ``ue_routes.csv`` (required; see
        ``msa_ue.msa_ue``).  Threaded into every worker task; relative paths
        resolve against ``repo_root``.
    max_workers : number of parallel worker processes; defaults to
        ``min(len(schedule), os.cpu_count())``.  Each worker runs its own
        copy of ``DTALite.exe``, so size this to your CPU/RAM.
    repo_root : repo root containing ``DTALite_Files/``; defaults to cwd.
    keep_on_failure : keep failed runs' ``RunX/`` folders for inspection.
        (v3: on any failure ALL sandboxes are kept regardless.)
    msa_fn : optional
        ``(bigloop, p, p_fix, p_realtime, ue_routes_path)`` callable used
        instead of ``msa_ue.msa_ue`` in every worker (testing hook; must be a
        top-level function to survive pickling).
    seed : RNG seed for ``dividerand`` (user-type assignment). Default: 1.
    max_retries : retries for a failed/timed-out bigloop before permanent
        failure. Default: 1.

    Returns
    -------
    SweepResults
        List of per-iteration result dicts for succeeded bigloops, with a
        ``.failures`` dict mapping bigloop -> error string. Non-empty
        ``.failures`` means the sweep was partial.

    Failure handling (v3): per-bigloop failures (exception, worker death,
    timeout) are recorded as warnings and retried once; the sweep continues
    with the remaining bigloops. Each worker arms a watchdog thread that
    calls ``os._exit(2)`` if stuck, converting hangs into loud failures.
    Sandboxes are deleted ONLY on full success; on any failure everything
    is kept. Shared result files come from the highest *successful* bigloop.
    Raises ``RuntimeError`` only if ALL bigloops failed.
    """
    global _ACTIVE_TIMEOUTS
    _ACTIVE_TIMEOUTS = _timeouts_for_network(network)
    os.environ['DTALITE_WORKER_WATCHDOG_S'] = str(_ACTIVE_TIMEOUTS[1])
    repo_root = os.path.abspath(repo_root or os.getcwd())
    if not schedule:
        return SweepResults()
    if max_workers is None:
        max_workers = min(len(schedule), os.cpu_count() or 1)
    max_workers = max(1, max_workers)

    def _make_task(bigloop, p, p_fix, p_realtime):
        return {
            "bigloop": bigloop,
            "p": p,
            "p_fix": p_fix,
            "p_realtime": p_realtime,
            "ue_routes_path": ue_routes_path,
            "run_id": bigloop,
            "repo_root": repo_root,
            "keep_on_failure": keep_on_failure,
            "cleanup": False,  # orchestrator deletes only on full success
            "msa_fn": msa_fn,
            "seed": seed,
            "network": network,
            "engine": engine,
        }

    schedule_tuples = list(schedule)
    all_ok = {}
    all_failed = {}
    remaining = list(schedule_tuples)
    attempt = 0
    while remaining:
        attempt += 1
        task_list = [_make_task(*s) for s in remaining]
        ok, failed = _run_batch(task_list, max_workers, repo_root,
                                msa_fn, seed, _msa_ue_worker)
        all_ok.update(ok)
        # Resilient: record failures, continue; retry failed bigloops.
        for bl, err in sorted(failed.items()):
            warnings.warn(
                "UE-guidance MSA run failed for bigloop=%s (attempt %d): %s"
                % (bl, attempt, err))
        if not failed:
            break
        if attempt > max_retries:
            all_failed.update(failed)
            break
        warnings.warn(
            "run_parallel_msa_ue: retrying %d failed bigloop(s) with fresh "
            "workers." % len(failed))
        remaining = [s for s in schedule_tuples if s[0] in failed]


    # Cleanup: delete sandboxes ONLY on full success.
    if not all_failed:
        for bl in sorted(all_ok):
            run_dir = sandbox_path(all_ok[bl]["run_id"], repo_root)
            if os.path.exists(run_dir):
                cleanup_run_dir(run_dir)
    else:
        warnings.warn(
            "run_parallel_msa_ue: sweep partial: %d/%d bigloops succeeded; "
            "%d failed %s. Keeping ALL sandboxes for inspection." % (
                len(all_ok), len(schedule_tuples), len(all_failed),
                sorted(all_failed)))

    if all_failed and not all_ok:
        raise RuntimeError(
            "All %d UE-guidance MSA runs failed (bigloops=%s). Sandboxes "
            "kept for inspection." % (len(all_failed), sorted(all_failed)))
    if all_failed:
        warnings.warn(
            "UE-guidance MSA sweep partially completed: %d succeeded, %d "
            "failed (bigloops=%s). Failed sandboxes kept." % (
                len(all_ok), len(all_failed), sorted(all_failed)))
    if all_failed:
        # bigloop1-fix: failures must be visible in a file, not just console.
        try:
            with open(os.path.join(repo_root, "sweep_failures.txt"), "w") as _ff:
                for _bl in sorted(all_failed):
                    print("bigloop %s: %s" % (_bl, all_failed[_bl]), file=_ff)
        except Exception:
            pass
    return SweepResults([all_ok[bl] for bl in sorted(all_ok)],
                        failures=all_failed)

