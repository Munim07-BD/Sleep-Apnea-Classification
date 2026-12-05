"""Load a pandas pickle while refusing any class outside pandas/numpy/a few safe builtins.

A pickle can run arbitrary code on load; this whitelist blocks that for dataset_OSAS.pickle.
functools.partial is allowed because the callable it wraps must itself pass this whitelist.
"""
from __future__ import annotations

import pickle

from pandas.compat import pickle_compat

SAFE_PREFIXES = ("pandas.", "numpy.", "numpy")
SAFE_EXACT = {
    ("builtins", n) for n in ("slice", "range", "complex", "set", "frozenset", "bytearray", "object",
                              "int", "float", "str", "bytes", "list", "dict", "tuple", "bool")
} | {("copyreg", "_reconstructor"), ("_codecs", "encode"), ("collections", "OrderedDict"),
     ("functools", "partial"),
     ("datetime", "datetime"), ("datetime", "date"), ("datetime", "timedelta"), ("datetime", "timezone"),
     ("pytz", "_UTC"), ("pytz", "_p"), ("zoneinfo", "ZoneInfo")}
# Old pandas class paths -> current ones (same table pandas.read_pickle uses)
RENAMES = getattr(pickle_compat, "_class_locations_map", {})


class SafeUnpickler(pickle.Unpickler):  # C implementation: much faster than pandas' pure-Python one
    def find_class(self, module, name):
        module, name = RENAMES.get((module, name), (module, name))
        if module.startswith(SAFE_PREFIXES) or (module, name) in SAFE_EXACT:
            return super().find_class(module, name)
        raise RuntimeError(f"Blocked unsafe pickle global: {module}.{name}")


def load(path):
    with open(path, "rb") as f:
        return SafeUnpickler(f).load()
