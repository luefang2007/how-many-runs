"""Import the vendored roboeval subset (third_party/roboeval), and only that copy."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

_THIRD_PARTY = Path(__file__).resolve().parents[1] / "third_party"


def _load(name: str):
    path = str(_THIRD_PARTY)
    if path not in sys.path:
        sys.path.insert(0, path)
    module = importlib.import_module(name)
    origin = Path(module.__file__).resolve()
    if _THIRD_PARTY not in origin.parents:
        raise ImportError(f"{name} resolved to {origin}, not the vendored copy")
    return module


frontier = _load("roboeval.certify.frontier")
route_a = _load("roboeval.certify.route_a")
block_betting = _load("roboeval.sequential.block_betting")
