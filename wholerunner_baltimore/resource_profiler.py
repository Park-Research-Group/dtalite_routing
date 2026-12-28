"""Optional resource snapshots for long pipeline runs.

Profiling is off unless ``DTALITE_PROFILE_RESOURCES`` is set to a true
value (wholerunner.py's ``--profile-resources`` flag sets it for the
jobs it launches).  Each snapshot is one JSON line, so a job killed
halfway through still leaves everything recorded up to that point.
The wholerunner gives every job its own file in that job's results
directory; a script run on its own can set ``DTALITE_PROFILE_PATH``,
or it writes ``resource_profile.jsonl`` in the current directory.

Nothing here may take a simulation down with it.  Memory and CPU
readings come from psutil when it happens to be installed, otherwise
from the Windows API through ctypes or from /proc on Linux, and any
reading that fails is recorded as null.  Writing a snapshot is wrapped
the same way: a full disk or a read-only results directory costs the
profile, never the run.  The profiler reads no simulation state and
changes none, which is why flag-on and flag-off runs produce the same
outputs.
"""

import json
import os
import subprocess
import sys
import threading
import time

ENV_VAR = "DTALITE_PROFILE_RESOURCES"
PATH_ENV_VAR = "DTALITE_PROFILE_PATH"
JOB_ENV_VAR = "DTALITE_PROFILE_JOB"
START_ENV_VAR = "DTALITE_PROFILE_START_EPOCH"
INTERVAL_ENV_VAR = "DTALITE_PROFILE_INTERVAL_S"

_TRUE = ("1", "true", "yes", "on")
_process_start = time.time()
_last_cpu = None        # (wall time, busy, total) at the previous snapshot
_psutil = None
_psutil_checked = False


def enabled():
    return os.environ.get(ENV_VAR, "").strip().lower() in _TRUE


def profile_path():
    return os.environ.get(PATH_ENV_VAR) or "resource_profile.jsonl"


def _load_psutil():
    global _psutil, _psutil_checked
    if not _psutil_checked:
        _psutil_checked = True
        try:
            import psutil
            _psutil = psutil
        except Exception:
            _psutil = None
    return _psutil


def _mb(value):
    return None if value is None else round(float(value) / (1024.0 * 1024.0), 3)


# --- Windows readings through ctypes ---------------------------------------

def _windows_memory():
    import ctypes
    from ctypes import wintypes

    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    status = MemoryStatusEx()
    status.dwLength = ctypes.sizeof(MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return {}
    # Windows counts RAM plus pagefile in the pagefile totals, so the
    # commit charge beyond physical memory is the closest honest
    # equivalent of "swap used" here.  Both raw totals go in the record
    # too, under their own names, so nobody has to guess at the basis.
    return {
        "system_ram_total_mb": _mb(status.ullTotalPhys),
        "system_ram_used_mb": _mb(status.ullTotalPhys - status.ullAvailPhys),
        "system_ram_available_mb": _mb(status.ullAvailPhys),
        "pagefile_total_mb": _mb(status.ullTotalPageFile),
        "pagefile_available_mb": _mb(status.ullAvailPageFile),
        "swap_used_mb": _mb(max(0, (status.ullTotalPageFile
                                    - status.ullAvailPageFile)
                                - status.ullTotalPhys)),
        "swap_total_mb": _mb(max(0, status.ullTotalPageFile
                                 - status.ullTotalPhys)),
    }


def _windows_process_memory(pid):
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCountersEx(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t)]

    kernel32 = ctypes.windll.kernel32
    if pid == os.getpid():
        handle = kernel32.GetCurrentProcess()
        close = False
    else:
        # PROCESS_QUERY_LIMITED_INFORMATION is enough for the counters
        # and doesn't need any special privilege for our own child.
        handle = kernel32.OpenProcess(0x1000, False, int(pid))
        close = True
        if not handle:
            return {}
    try:
        counters = ProcessMemoryCountersEx()
        counters.cb = ctypes.sizeof(ProcessMemoryCountersEx)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb)
        if not ok:
            return {}
        return {"rss_mb": _mb(counters.WorkingSetSize),
                "private_mb": _mb(counters.PrivateUsage),
                "peak_rss_mb": _mb(counters.PeakWorkingSetSize),
                "pagefile_mb": _mb(counters.PagefileUsage)}
    finally:
        if close:
            kernel32.CloseHandle(handle)


def _windows_cpu_times():
    import ctypes
    from ctypes import wintypes

    class FileTime(ctypes.Structure):
        _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]

    def value(ft):
        return (ft.high << 32) | ft.low

    idle, kernel, user = FileTime(), FileTime(), FileTime()
    if not ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        return None
    total = value(kernel) + value(user)   # kernel time includes idle
    return total - value(idle), total


# --- Linux readings from /proc ----------------------------------------------

def _proc_values(path):
    values = {}
    with open(path) as fh:
        for line in fh:
            parts = line.split(":", 1)
            if len(parts) == 2:
                fields = parts[1].split()
                if fields:
                    try:
                        values[parts[0].strip()] = float(fields[0])
                    except ValueError:
                        pass
    return values


def _linux_memory():
    mem = _proc_values("/proc/meminfo")   # values are in kB
    kb = lambda key: mem.get(key, 0.0) * 1024.0
    return {
        "system_ram_total_mb": _mb(kb("MemTotal")),
        "system_ram_used_mb": _mb(kb("MemTotal") - kb("MemAvailable")),
        "system_ram_available_mb": _mb(kb("MemAvailable")),
        "swap_used_mb": _mb(kb("SwapTotal") - kb("SwapFree")),
        "swap_total_mb": _mb(kb("SwapTotal")),
    }


def _linux_process_memory(pid):
    status = _proc_values("/proc/%d/status" % int(pid))
    if "VmRSS" not in status:
        return {}
    out = {"rss_mb": _mb(status["VmRSS"] * 1024.0)}
    if "RssAnon" in status:
        out["private_mb"] = _mb(status["RssAnon"] * 1024.0)
    if "VmHWM" in status:
        out["peak_rss_mb"] = _mb(status["VmHWM"] * 1024.0)
    if "VmSwap" in status:
        out["pagefile_mb"] = _mb(status["VmSwap"] * 1024.0)
    return out


def _linux_cpu_times():
    with open("/proc/stat") as fh:
        fields = fh.readline().split()
    times = [float(x) for x in fields[1:]]
    idle = times[3] + (times[4] if len(times) > 4 else 0.0)
    return sum(times) - idle, sum(times)


# --- One reading, from whichever source works ------------------------------

def _psutil_process_memory(pid):
    psutil = _load_psutil()
    proc = psutil.Process(int(pid))
    info = proc.memory_info()
    out = {"rss_mb": _mb(getattr(info, "rss", None))}
    private = getattr(info, "private", None)
    if private is None:
        try:
            private = proc.memory_full_info().uss
        except Exception:
            private = None
    if private is not None:
        out["private_mb"] = _mb(private)
    return out


def process_memory(pid=None):
    pid = os.getpid() if pid is None else pid
    for reader in ((_psutil_process_memory,) if _load_psutil() else ()) + (
            (_windows_process_memory,) if sys.platform == "win32"
            else (_linux_process_memory,)):
        try:
            out = reader(pid)
        except Exception:
            out = {}
        if out:
            return out
    return {}


def _system_memory():
    psutil = _load_psutil()
    if psutil is not None:
        try:
            ram = psutil.virtual_memory()
            swap = psutil.swap_memory()
            return {"system_ram_total_mb": _mb(ram.total),
                    "system_ram_used_mb": _mb(ram.total - ram.available),
                    "system_ram_available_mb": _mb(ram.available),
                    "swap_used_mb": _mb(swap.used),
                    "swap_total_mb": _mb(swap.total)}
        except Exception:
            pass
    try:
        return _windows_memory() if sys.platform == "win32" else _linux_memory()
    except Exception:
        return {}


def _cpu_percent():
    """System CPU use since this process took its previous snapshot.

    The first snapshot in a process has nothing to compare against, so
    it reports null rather than a made-up number.
    """
    global _last_cpu
    try:
        times = (_windows_cpu_times() if sys.platform == "win32"
                 else _linux_cpu_times())
    except Exception:
        times = None
    if not times:
        return None
    now = time.time()
    previous = _last_cpu
    _last_cpu = (now, times[0], times[1])
    if previous is None or times[1] <= previous[2]:
        return None
    busy = times[0] - previous[1]
    return round(100.0 * busy / (times[1] - previous[2]), 2)


def snapshot(phase, iteration=None, duration_s=None, path=None, **extra):
    """Append one snapshot.  Returns the record, or None when profiling
    is off or anything at all goes wrong."""
    if not enabled():
        return None
    try:
        now = time.time()
        try:
            start = float(os.environ.get(START_ENV_VAR) or _process_start)
        except ValueError:
            start = _process_start
        record = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z",
                                       time.localtime(now)),
            "epoch_s": round(now, 3),
            "job": os.environ.get(JOB_ENV_VAR) or None,
            "script": os.path.basename(sys.argv[0]) if sys.argv else None,
            "pid": os.getpid(),
            "phase": phase,
            "iteration": iteration,
            "elapsed_s": round(now - start, 3),
            "duration_s": (None if duration_s is None
                           else round(float(duration_s), 3)),
            "cpu_percent": _cpu_percent(),
            "cpu_count": os.cpu_count(),
        }
        mine = process_memory()
        record["process_rss_mb"] = mine.get("rss_mb")
        record["process_private_mb"] = mine.get("private_mb")
        record["process_peak_rss_mb"] = mine.get("peak_rss_mb")
        record["process_pagefile_mb"] = mine.get("pagefile_mb")
        record.update(_system_memory())
        record.update(extra)
        target = path or profile_path()
        folder = os.path.dirname(os.path.abspath(target))
        os.makedirs(folder, exist_ok=True)
        with open(target, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
        return record
    except Exception:
        return None


class ChildSampler:
    """Poll a child process's memory while it runs.

    DTALite's peak is the number that matters on the lab box, and a
    reading taken after it exits can't see it.  The sampler is a daemon
    thread taking a reading every couple of seconds; every reading is
    guarded, so a child that exits mid-poll just ends the sampling.
    """

    def __init__(self, pid, interval_s=None):
        self.pid = pid
        if interval_s is None:
            try:
                interval_s = float(os.environ.get(INTERVAL_ENV_VAR) or 2.0)
            except ValueError:
                interval_s = 2.0
        self.interval_s = max(0.1, interval_s)
        self.peak_rss_mb = None
        self.peak_private_mb = None
        self.samples = 0
        self._stop = threading.Event()
        self._thread = None

    def _sample(self):
        try:
            out = process_memory(self.pid)
        except Exception:
            out = {}
        if not out:
            return False
        self.samples += 1
        for key, attr in (("rss_mb", "peak_rss_mb"),
                          ("private_mb", "peak_private_mb")):
            value = out.get(key)
            if value is not None and (getattr(self, attr) is None
                                      or value > getattr(self, attr)):
                setattr(self, attr, value)
        # The operating system's own peak working set beats anything a
        # two-second poll can catch, when it offers one.
        peak = out.get("peak_rss_mb")
        if peak is not None and (self.peak_rss_mb is None
                                 or peak > self.peak_rss_mb):
            self.peak_rss_mb = peak
        return True

    def start(self):
        if not enabled():
            return self
        try:
            self._sample()

            def run():
                while not self._stop.wait(self.interval_s):
                    if not self._sample():
                        return

            self._thread = threading.Thread(target=run, daemon=True)
            self._thread.start()
        except Exception:
            self._thread = None
        return self

    def stop(self):
        try:
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=5)
        except Exception:
            pass
        return {"child_peak_rss_mb": self.peak_rss_mb,
                "child_peak_private_mb": self.peak_private_mb,
                "child_samples": self.samples}


def _kill_child_tree(proc):
    """Kill proc and its descendants, scoped to proc's own PID tree.

    Never kills by image name (sibling jobs run their own DTALite).
    Windows: taskkill /F /PID <pid> /T. POSIX: run_subprocess starts
    the child in its own session, so killpg targets only its group
    (a wine wrapper's DTALite grandchild included)."""
    import signal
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


def _drain_after_kill(proc, input_data=None):
    """communicate() after a tree kill, with its own timeout: a
    grandchild that survived and still holds the stdout pipe would
    otherwise hang communicate() forever. Returns (stdout, stderr),
    either possibly None when the drain itself timed out."""
    try:
        return proc.communicate(input=input_data, timeout=30)
    except Exception:
        try:
            proc.wait(timeout=30)
        except Exception:
            pass
        return None, None


def run_subprocess(cmd, phase="dtalite", iteration=None, **kwargs):
    """subprocess.run with a snapshot on each side of the call.

    The call always goes through Popen (profiling on or off) so the
    child starts in its own process group/session and a timeout or
    Ctrl+C kills the whole tree -- a wine wrapper or shell shim must
    not leave a DTALite grandchild running -- instead of only the
    direct child, which is all subprocess.run kills. Semantics mirror
    subprocess.run: check/timeout/input/capture_output are honoured,
    TimeoutExpired carries whatever output had been captured, and
    callers keep the exceptions they already catch. Snapshots are
    still written only when profiling is enabled.
    """
    check = kwargs.pop("check", False)
    timeout = kwargs.pop("timeout", None)
    input_data = kwargs.pop("input", None)
    if kwargs.pop("capture_output", False):
        kwargs.setdefault("stdout", subprocess.PIPE)
        kwargs.setdefault("stderr", subprocess.PIPE)
    if sys.platform == "win32":
        kwargs.setdefault("creationflags",
                          subprocess.CREATE_NEW_PROCESS_GROUP)
    else:
        kwargs.setdefault("start_new_session", True)
    snapshot(phase + "_before", iteration=iteration)
    started = time.time()
    proc = subprocess.Popen(cmd, **kwargs)
    try:
        sampler = ChildSampler(proc.pid).start()
    except BaseException:
        _kill_child_tree(proc)
        _drain_after_kill(proc)
        raise
    try:
        stdout, stderr = proc.communicate(input=input_data, timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_child_tree(proc)
        stdout, stderr = _drain_after_kill(proc)
        child = sampler.stop()
        snapshot(phase + "_after", iteration=iteration,
                 duration_s=time.time() - started, timed_out=True, **child)
        raise subprocess.TimeoutExpired(
            proc.args, timeout, output=stdout, stderr=stderr)
    except BaseException:
        # Ctrl+C lands here. Kill the whole tree and wait for it: a
        # killed-but-unwaited child stays a zombie on POSIX and keeps
        # its handles on Windows, which can hold the output files the
        # next run wants to overwrite; a surviving grandchild would
        # keep writing into the sandbox outright.
        _kill_child_tree(proc)
        _drain_after_kill(proc)
        sampler.stop()
        raise
    child = sampler.stop()
    snapshot(phase + "_after", iteration=iteration,
             duration_s=time.time() - started,
             returncode=proc.returncode, **child)
    result = subprocess.CompletedProcess(proc.args, proc.returncode,
                                         stdout, stderr)
    if check:
        result.check_returncode()
    return result

def read_records(path):
    records = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except ValueError:
                        continue
    except OSError:
        return []
    return records


def summary_lines(path):
    records = read_records(path)
    if not records:
        return ["resource profile: no snapshots in %s" % path]

    def peak(key):
        values = [r[key] for r in records if isinstance(r.get(key), (int, float))]
        return max(values) if values else None

    def gb(value):
        return "n/a" if value is None else "%.2f GB" % (value / 1024.0)

    lines = ["resource profile: %d snapshots in %s" % (len(records), path),
             "  peak system RAM used %s of %s, peak swap/pagefile %s"
             % (gb(peak("system_ram_used_mb")), gb(peak("system_ram_total_mb")),
                gb(peak("swap_used_mb"))),
             "  peak Python RSS %s, peak DTALite child RSS %s"
             % (gb(peak("process_rss_mb")), gb(peak("child_peak_rss_mb")))]
    durations = {}
    counts = {}
    for record in records:
        value = record.get("duration_s")
        if isinstance(value, (int, float)):
            phase = record.get("phase") or "?"
            durations[phase] = durations.get(phase, 0.0) + value
            counts[phase] = counts.get(phase, 0) + 1
    if durations:
        # Phases nest (an MSA iteration contains its assignment and its
        # DTALite call), so these totals overlap on purpose.  They split
        # Python time from DTALite time; they aren't meant to add up to
        # the job's wall clock.
        lines.append("  recorded durations (nested phases overlap):")
        for phase in sorted(durations, key=lambda p: -durations[p]):
            lines.append("    %-34s %9.1f s over %d call(s)"
                         % (phase, durations[phase], counts[phase]))
    return lines


def print_summary(path=None, print_fn=print):
    if not enabled():
        return
    try:
        for line in summary_lines(path or profile_path()):
            print_fn(line)
    except Exception:
        pass
