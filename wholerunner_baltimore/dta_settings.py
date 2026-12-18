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


def read_settings(path):
    """(text, newline) of a DTASettings.txt file, endings preserved."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        text = f.read()
    newline = "\r\n" if "\r\n" in text else "\n"
    return text, newline


def get_value(text, key):
    """Current value string of `key` in DTASettings text, or None."""
    m = re.search(r"(?m)^[ \t]*%s[ \t]*=[ \t]*([^\r\n]*)"
                  % re.escape(key), text)
    return m.group(1).strip() if m else None


def set_value(text, key, value):
    """DTASettings text with `key` set to `value` (first occurrence).

    Only the value after '=' is replaced; the key, spacing, and line
    ending are untouched. Raises KeyError if the key is absent, so a
    typo'd key or a settings file from another DTALite version fails
    loudly instead of silently running with the wrong settings.
    """
    pattern = re.compile(r"(?m)^([ \t]*%s[ \t]*=[ \t]*)[^\r\n]*"
                         % re.escape(key))
    new_text, n = pattern.subn(lambda m: m.group(1) + str(value), text,
                               count=1)
    if n == 0:
        raise KeyError("DTASettings key not found: %s" % key)
    return new_text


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
    # Write with newline="" (no translation): `text` already carries the
    # file's original line endings. Writing with newline="\r\n" would
    # translate each "\n" to "\r\n" on top of the "\r" already in the
    # text and produce "\r\r\n" (the doubled-carriage-return bug).
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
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
            previous = cols[7]
            cols[7] = str(start)
            row = ",".join(cols)
        out.append(row)
    if previous is None:
        raise ValueError(
            "no input_agent.csv row in %s; cannot set demand start time"
            % path)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(newline.join(out))
    return previous


def set_tdmoe_aggregation(data_dir, minutes):
    """Set TDLinkMOE_aggregation_time_interval_in_min in data_dir's
    DTASettings.txt; returns the previous value (string)."""
    path = os.path.join(data_dir, "DTASettings.txt")
    return patch_settings_file(
        path, {"TDLinkMOE_aggregation_time_interval_in_min": minutes}
    )["TDLinkMOE_aggregation_time_interval_in_min"]
