"""Offscreen renderers over core state (DESIGN §5). Imports core; core never imports
render (dependency rule, DESIGN §2)."""

import threading

from pwrdrive.render.topdown import TopDownRenderer

# Shared lock around pygame font rendering. SDL_ttf makes no thread-safety guarantee
# and the decoupled pipeline (pipeline.py) renders text from worker threads (HUD in the
# top-down worker, panel labels at panel-worker construction). Text renders are tiny and
# infrequent, so serializing them costs nothing.
FONT_LOCK = threading.Lock()

__all__ = ["FONT_LOCK", "TopDownRenderer"]
