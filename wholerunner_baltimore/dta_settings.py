"""dta_settings.py -- targeted DTASettings.txt patching for the pipeline.

DTALite reads DTASettings.txt from its working directory (the sandbox
DTALite_Files/ copy), so per-job settings are applied by patching that
copy -- never the read-only data dir. This module does single-key
replacement only: every other line, including comments, section headers,
spacing, and line endings, is preserved byte-for-byte.

Used by:
  - wholerunner.py setup_sandbox(): Baltimore overrides -- emissions off
    unless --emissions asked for them (output_emission_data) and, for above-pool Test 3 levels, the
    demand scaling factor (demand_capcaity_scaling_factor -- DTALite's
    own misspelled key name).
  - scenarios_realtime.py: the TDMOE split -- 1-min (sigma) aggregation
    for the Step-1 DTALite call only, restored to the sandbox default
    (300 min) before Step 2.

Pure stdlib; no third-party imports.
"""

import os
import re
import tempfile


def read_settings(path):
    """(text, newline) of a DTASettings.txt file, endings preserved."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        text = f.read()
    newline = "\r\n" if "\r\n" in text else "\n"
    return text, newline


# A value may carry a trailing comment ("key = 300  ; minutes" or
# "# ..."). The comment is not part of the value: get_value strips it
# (callers int() the result) and set_value preserves it byte-for-byte.
_COMMENT_RE = re.compile(r"^(.*?)([ \t]+(?:;|#|//)[^\r\n]*)$")


def _key_matches(text, key):
    return list(re.finditer(
        r"(?m)^[ \t]*%s[ \t]*=[ \t]*([^\r\n]*)" % re.escape(key), text))


def get_value(text, key):
    """Current value string of `key` in DTASettings text, or None.

    Raises ValueError when the key appears more than once: DTALite's
    INI reader takes one of them (which one is version-dependent), so
    a duplicate means the effective setting is unknowable from here
    and patching only the first could silently do nothing.
    """
    matches = _key_matches(text, key)
    if len(matches) > 1:
        raise ValueError(
            "DTASettings key %s appears %d times; refusing to guess "
            "which one DTALite reads" % (key, len(matches)))
    if not matches:
        return None
    raw = matches[0].group(1).strip()
    m = _COMMENT_RE.match(raw)
    return m.group(1).strip() if m else raw


def set_value(text, key, value):
    """DTASettings text with `key` set to `value`.

    Only the value after '=' is replaced; the key, spacing, trailing
    comment, and line ending are untouched. Raises KeyError if the
    key is absent (a typo'd key or a settings file from another
    DTALite version fails loudly instead of silently running with the
    wrong settings) and ValueError if it appears more than once.
    """
    if len(_key_matches(text, key)) > 1:
        raise ValueError(
            "DTASettings key %s appears more than once; refusing to "
            "patch only one occurrence" % key)
    pattern = re.compile(r"(?m)^([ \t]*%s[ \t]*=[ \t]*)([^\r\n]*)"
                         % re.escape(key))

    def _sub(m):
        cm = _COMMENT_RE.match(m.group(2).strip())
        comment = cm.group(2) if cm else ""
        return m.group(1) + str(value) + comment

    new_text, n = pattern.subn(_sub, text, count=1)
    if n == 0:
        raise KeyError("DTASettings key not found: %s" % key)
    return new_text


def _atomic_write(path, text):
    """Write text to path atomically (temp file in the same directory
    + os.replace), so a crash mid-write never leaves a truncated
    settings file for DTALite to read. Line endings in `text` are
    written as-is (newline="")."""
    folder = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=".dta_settings_",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def patch_settings_file(path, overrides):
    """Apply {key: value} to a DTASettings.txt file in place.

    Returns the previous values {key: old_value}. Raises KeyError on a
    missing key and OSError on a missing/unreadable file.
    """
    text, newline = read_settings(path)
    previous = {}
    for key, value in overrides.items():
        previous[key] = get_value(text, key)
        text = set_value(text, key, value)
    # Atomic write, newline="" (no translation): `text` already
    # carries the file's original line endings. Writing with
    # newline="\r\n" would translate each "\n" to "\r\n" on top of
    # the "\r" already in the text and produce "\r\r\n" (the
    # doubled-carriage-return bug).
    _atomic_write(path, text)
    # Read back and verify every patched key actually landed; a
    # settings patch that silently did not take is a wrong-window /
    # wrong-aggregation run that still looks healthy.
    check_text, _ = read_settings(path)
    for key, value in overrides.items():
        got = get_value(check_text, key)
        if got != str(value):
            raise RuntimeError(
                "DTASettings patch did not land: %s is %r in %s after "
                "writing, expected %r" % (key, got, path, str(value)))
    return previous


def patch_demand_file_list_start(data_dir, start):
    """Set the demand loading start time in input_demand_file_list.csv.

    Mirrors the converter's patch (build_baltimore_inputs.py): for the
    row whose file column is "input_agent.csv" (columns: 6 = subtotal
    flag, 7 = start_time_in_min, 8 = end_time_in_min), set column 7 to
    `start`. Used when warmup agents are present: the converter writes
    the window as 1020-1080, but warmup departs 960-1019, so the
    simulation's demand window must start at 960 or DTALite never loads
    the warmup agents. Line endings are preserved. Returns the previous
    start value (string). Raises OSError if the file is missing and
    ValueError if no input_agent.csv row is found, so a wrong data dir
    fails loudly instead of silently running with the wrong window.
    """
    path = os.path.join(data_dir, "input_demand_file_list.csv")
    if not os.path.isfile(path):
        raise OSError("input_demand_file_list.csv not found in %s"
                      % data_dir)
    with open(path, "r", encoding="utf-8", newline="") as f:
        text = f.read()
    # Split on the file's own newline (not "\n"): splitting a CRLF
    # file on "\n" would leave a "\r" at the end of every row, and
    # joining with "\r\n" would then double it to "\r\r\n".
    newline = "\r\n" if "\r\n" in text else "\n"
    rows = text.split(newline)
    previous = None
    out = []
    for row in rows:
        cols = row.split(",")
        if len(cols) > 8 and cols[2].strip() == "input_agent.csv":
            if previous is not None:
                raise ValueError(
                    "multiple input_agent.csv rows in %s; refusing to "
                    "guess which demand window DTALite uses" % path)
            previous = cols[7]
            cols[7] = str(start)
            row = ",".join(cols)
        out.append(row)
    if previous is None:
        raise ValueError(
            "no input_agent.csv row in %s; cannot set demand start time"
            % path)
    _atomic_write(path, newline.join(out))
    with open(path, "r", encoding="utf-8", newline="") as f:
        landed = [r.split(",")[7] for r in f.read().split(newline)
                  if len(r.split(",")) > 8
                  and r.split(",")[2].strip() == "input_agent.csv"]
    if landed != [str(start)]:
        raise RuntimeError(
            "demand start patch did not land in %s: read back %r, "
            "expected [%r]" % (path, landed, str(start)))
    return previous


def set_tdmoe_aggregation(data_dir, minutes):
    """Set TDLinkMOE_aggregation_time_interval_in_min in data_dir's
    DTASettings.txt; returns the previous value (string)."""
    path = os.path.join(data_dir, "DTASettings.txt")
    return patch_settings_file(
        path, {"TDLinkMOE_aggregation_time_interval_in_min": minutes}
    )["TDLinkMOE_aggregation_time_interval_in_min"]
