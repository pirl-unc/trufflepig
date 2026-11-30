"""Facade lookup helper preserving monkeypatch seams on trufflepig.cancer_type_evidence."""

from __future__ import annotations

import sys


def evidence_attr(name: str, default=None):
    """Resolve *name* via ``trufflepig.cancer_type_evidence`` when loaded.

    Tests frequently monkeypatch helpers and constants directly on
    ``trufflepig.cancer_type_evidence``. Routing calls and lookups through the
    facade module preserves every monkeypatch seam across decomposed submodules.
    """
    mod = sys.modules.get("trufflepig.cancer_type_evidence")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default
