"""The vendored roboeval files are the published ones, byte for byte."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from mccert import _vendor

VENDORED = Path(__file__).resolve().parents[1] / "third_party" / "roboeval"


def test_hashes_match_the_provenance_table():
    table = (VENDORED / "PROVENANCE.md").read_text(encoding="utf-8")
    entries = re.findall(r"\| `([\w/]+\.py)` \| `([0-9a-f]{64})` \|", table)
    assert len(entries) == 4
    for relative, expected in entries:
        actual = hashlib.sha256((VENDORED / relative).read_bytes()).hexdigest()
        assert actual == expected, relative


def test_imports_resolve_to_the_vendored_copy():
    for module in (_vendor.frontier, _vendor.route_a, _vendor.block_betting):
        assert VENDORED in Path(module.__file__).resolve().parents
