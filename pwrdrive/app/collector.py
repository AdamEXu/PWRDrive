"""Keeps Python's full garbage collections, which stop every thread, short during a match."""

from __future__ import annotations

import gc


def settle() -> None:
    """Collects everything now and exempts what is left from later collections. Call only when a
    pause does no harm. Calling it again also frees what was exempt and has since been dropped."""
    gc.unfreeze()
    gc.collect()
    gc.freeze()


def release() -> None:
    """Makes everything collectable again."""
    gc.unfreeze()
