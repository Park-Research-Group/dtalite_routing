"""progress.py -- quiet DTALite + per-bigloop progress bars for Eli's pipeline.

Usage: workers call ``get_pbar(bigloop, total)`` once, then ``.update(1)``
per unit of work and ``.close()`` at the end. Falls back to plain
carriage-return lines if tqdm is not installed.

Set DTALITE_VERBOSE=1 in the environment to restore DTALite's console
output (by default it is silenced to keep the bars readable).
"""

import glob
import os
import sys
import time

import resource_profiler

try:
    from tqdm import tqdm as _tqdm
    _HAS_TQDM = True
except ImportError:  # pragma: no cover
    _HAS_TQDM = False


class _DummyBar:
    """Minimal tqdm-like fallback: one updating line per worker."""

    def __init__(self, desc, total):
        self.desc = desc
        self.total = total
        self.n = 0
        self._show()

    def _show(self, extra=""):
        sys.stderr.write(
            f"\r{self.desc}: {self.n}/{self.total} {extra}".ljust(80))
        sys.stderr.flush()

    def update(self, n=1):
        self.n += n
        self._show()

    def set_description(self, desc):
        self.desc = desc
        self._show()

    def set_postfix_str(self, s):
        self._show(extra=s)

    def close(self):
        sys.stderr.write("\n")
        sys.stderr.flush()


def get_pbar(bigloop, total=20, position=None):
    """Return a progress bar for one bigloop worker.

    ``position`` stacks the 11 worker bars vertically; defaults to
    ``bigloop`` so bigloops 0..10 each get their own row.
    """
    desc = f"Bigloop {bigloop}"
    if position is None:
        try:
            position = int(bigloop)
        except (TypeError, ValueError):
            position = 0
    if _HAS_TQDM:
        return _tqdm(total=total, desc=desc, position=position,
                     leave=True, dynamic_ncols=True,
                     bar_format="{desc}: {percentage:3.0f}%|{bar}| "
                                "{n_fmt}/{total_fmt} [{elapsed}<{remaining}]")
    return _DummyBar(desc, total)


def dtalite_timeout():
    """Per-call DTALite timeout in seconds.

    900 s is ample for Sioux Falls and hasn't changed. Baltimore gets
    2 h, up from 1 h, because 1 h sat right on top of the observed
    work: a 700k-agent UE iteration took about 58 minutes end to end
    with emissions on, and scenarios_ue.py already allowed 5400 s for
    the same call that this function capped at 3600. A Proposed call
    at the same demand, on a box that's also holding the Python side
    of the bigloop, had no real margin left. Emissions off should
    shorten each call, but nobody has measured by how much yet, and a
    hang guard isn't the place to bank an unmeasured saving. Two hours
    is a little over twice the slowest iteration we've seen, so a
    genuinely stuck DTALite still dies the same afternoon rather than
    holding a bigloop's 48 h budget hostage.

    DTALITE_CALL_TIMEOUT_S overrides either network. The timeout only
    decides when a call counts as hung; it doesn't change any
    computation that finishes.
    """
    raw = os.environ.get("DTALITE_CALL_TIMEOUT_S")
    if raw:
        try:
            override = float(raw)
        except ValueError:
            override = 0.0
        if override > 0:
            return override
    try:
        import netconfig
        if netconfig.is_baltimore():
            return 7200
    except Exception:
        pass
    return 900


def dtalite_kwargs():
    """kwargs for subprocess.run to silence DTALite (unless overridden).

    Includes stdin=DEVNULL (prevents hangs on stdin reads) and a
    timeout (see dtalite_timeout; prevents infinite hangs if DTALite
    stalls). Callers should wrap in try/except
    subprocess.TimeoutExpired for clear error messages.
    """
    import subprocess
    if os.environ.get("DTALITE_VERBOSE") == "1":
        return {"stdin": subprocess.DEVNULL, "timeout": dtalite_timeout()}
    return {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL,
            "stdin": subprocess.DEVNULL, "timeout": dtalite_timeout()}


def _kill_process_tree(proc):
    """Kill proc and its descendants, scoped to proc's own PID tree.

    Never kills by image name: sibling jobs on the same machine run
    their own DTALite.exe and must survive this job's timeout.
    Windows: taskkill /F /PID <pid> /T. POSIX: the child was started
    in its own session (see run_dtalite_call), so killpg targets only
    its process group.
    """
    import signal
    import subprocess
    if proc is None or proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/PID", str(proc.pid), "/T"],
                           stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=30)
        else:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        proc.wait(timeout=30)
    except Exception:
        pass


def kill_dtalite_leftovers(proc=None):
    """Kill a timed-out DTALite child tree. proc is required in effect:
    with no proc there is nothing safe to kill, so this is a no-op
    rather than the old image-name taskkill/pkill, which murdered
    sibling jobs' engines on parallel runs."""
    if proc is not None:
        _kill_process_tree(proc)


def run_dtalite_call(cmd, cwd=None, timeout=None, stdout=None,
                     stderr=None, phase="dtalite", iteration=None):
    """subprocess.run(check=True) equivalent that owns its child tree.

    The child starts in its own process group/session; on timeout
    only that tree is killed (by PID), then TimeoutExpired re-raises
    so existing call-site handling is unchanged. stdin is DEVNULL.
    """
    import subprocess
    kwargs = {"cwd": cwd, "stdin": subprocess.DEVNULL,
              "stdout": stdout, "stderr": stderr}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    resource_profiler.snapshot(phase + "_before", iteration=iteration)
    _t0 = time.time()
    proc = subprocess.Popen(cmd, **kwargs)
    try:
        sampler = resource_profiler.ChildSampler(proc.pid).start()
    except BaseException:
        _kill_process_tree(proc)
        raise
    try:
        returncode = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_process_tree(proc)
        resource_profiler.snapshot(phase + "_after", iteration=iteration,
                                   duration_s=time.time() - _t0,
                                   timed_out=True, **sampler.stop())
        raise
    except BaseException:
        # Ctrl+C / SystemExit: never leave the DTALite tree running
        # behind a dead parent (it would keep writing outputs into a
        # sandbox the next run may reuse, and hold the files open).
        _kill_process_tree(proc)
        try:
            sampler.stop()
        except Exception:
            pass
        raise
    resource_profiler.snapshot(phase + "_after", iteration=iteration,
                               duration_s=time.time() - _t0,
                               returncode=returncode, **sampler.stop())
    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, cmd)
    return proc


# Outputs DTALite refreshes each run. Deleted before each call so a
# partial/failed run can never be mistaken for fresh results (the
# scenarios_ue/preference_reaction freshness discipline). Note:
# "Each iteration.csv" is an INPUT in the msa paths, never deleted.
STALE_OUTPUTS = ("output_agent.csv", "output_link.csv",
                 "output_LinkTDMOE.csv", "output_LinkMOE.csv")


def clear_stale_outputs(data_dir="DTALite_Files"):
    """Delete stale DTALite outputs (output_*.csv) in data_dir.

    Returns the list of removed paths. Missing files are fine, but a
    file that exists and cannot be removed raises OSError: silently
    leaving it would let a failed call's stale outputs pass the
    freshness check as if they were fresh.
    """
    removed = []
    for path in glob.glob(os.path.join(data_dir, "output_*.csv")):
        try:
            os.remove(path)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise OSError(
                "could not delete stale DTALite output %s: %s; refusing "
                "to run, since the leftover could be mistaken for fresh "
                "results" % (path, exc))
        removed.append(path)
    return removed


def _has_data_row(path):
    """True when a CSV file holds at least one non-blank line after
    its header. Streamed in binary chunks and stops at the first data
    line, so a multi-GB output_agent.csv costs two line reads."""
    try:
        with open(path, "rb") as f:
            header = f.readline()
            if not header.strip():
                return False
            for line in f:
                if line.strip().strip(b","):
                    return True
    except OSError:
        return False
    return False


def check_dtalite_outputs(label, log_path, since=None):
    """Fail loud when DTALite exits 0 but leaves empty/stale outputs.

    DTALite's g_ProgramStop() exits 0 mid-assignment, so a zero exit
    code does NOT mean the run completed: the step-0 truncation leaves
    0-byte outputs and only the MOE writers (which never ran) would
    have filled them. Catch that here, at the call site, instead of
    letting a later pandas read die with a context-free EmptyDataError.
    When since (epoch seconds, call start) is given, outputs older
    than the call are stale leftovers and also fail. A small grace
    covers filesystem timestamp granularity.
    """
    for _name in ("output_agent.csv", "output_LinkTDMOE.csv"):
        _path = os.path.join("DTALite_Files", _name)
        if (not os.path.exists(_path)) or os.path.getsize(_path) == 0 \
                or not _has_data_row(_path):
            raise RuntimeError(
                "DTALite wrote an empty/header-only %s after %s. The exe "
                "exits 0 even when it stops mid-assignment (and on input "
                "rejection), so this means the run stopped early -- see "
                "%s for the exe's own stop message."
                % (_name, label, log_path)
            )
        if since is not None and os.path.getmtime(_path) < since - 2:
            raise RuntimeError(
                "DTALite left a stale %s after %s (mtime predates the "
                "call). The exe exited 0 without refreshing its outputs "
                "-- see %s for the exe's own stop message."
                % (_name, label, log_path)
            )
