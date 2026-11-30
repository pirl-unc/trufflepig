"""Facade lookup helper preserving monkeypatch seams on trufflepig.main."""

from __future__ import annotations

import sys


def main_attr(name: str, default=None):
    """Resolve *name* via ``trufflepig.main`` when loaded.

    Tests frequently monkeypatch helpers and imported functions directly on
    ``trufflepig.main`` (and ``--no-figures`` temporarily rebinds ``plot_*``
    attributes). Routing lookups through the facade module preserves every
    patch seam across decomposed submodules.
    """
    mod = sys.modules.get("trufflepig.main")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default
