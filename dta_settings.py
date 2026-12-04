"""dta_settings.py -- targeted DTASettings.txt patching for the pipeline.

DTALite reads DTASettings.txt from its working directory (the sandbox
DTALite_Files/ copy), so per-job settings are applied by patching that
copy -- never the read-only data dir. This module does single-key
replacement only: every other line, including comments, section headers,
spacing, and line endings, is preserved byte-for-byte.

Used by:
  - wholerunner.py setup_sandbox(): Baltimore overrides -- emissions ON
    (output_emission_data=1) and, for above-pool Test 3 levels, the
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


def set_tdmoe_aggregation(data_dir, minutes):
    """Set TDLinkMOE_aggregation_time_interval_in_min in data_dir's
    DTASettings.txt; returns the previous value (string)."""
    path = os.path.join(data_dir, "DTASettings.txt")
    return patch_settings_file(
        path, {"TDLinkMOE_aggregation_time_interval_in_min": minutes}
    )["TDLinkMOE_aggregation_time_interval_in_min"]
