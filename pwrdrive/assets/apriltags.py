"""tag36h11 AprilTag bitmap generation (DESIGN §9, build step 5 deliverable 3).

Pure-Python, dependency-free. The 36h11 codeword table below is the canonical
AprilTag family (`apriltag/tag36h11.c`) — each entry is the 36-bit data payload
laid out MSB-first, row-major over the inner 6x6 data grid. Verified bit-for-bit
against a known-good generator (`moms_apriltag.TagGenerator2`, itself validated
against the upstream C table) at extraction time; ``tests/test_apriltags.py``
re-checks the first three codes against the published constants so a stale/edited
table fails loudly.

A rendered field tag is a 10x10 module bitmap: a 1-module WHITE quiet border, then
a 1-module BLACK frame, then the 6x6 data (black=0 / white=1). That 10x10 grid is
the 26.67 cm white panel; the 8x8 black-framed core is the 20.64 cm active tag
(the 2026 "36h11-6.5in" variant — 6.5 in = 0.1651 m tag edge is the black frame's
outer edge; the manual/dashboard use 20.64 cm active + 26.67 cm panel — see
render/tags.py for the physical sizing).
"""

from __future__ import annotations

import numpy as np

# Canonical tag36h11 codewords (family index 0..39; the field uses IDs 1..32).
# 36-bit payloads, MSB-first row-major over the 6x6 data grid.
_TAG36H11_CODES = [
    0x0D5D628584, 0x0D97F18B49, 0x0DD280910E, 0x0E479E9C98,
    0x0EBCBCA822, 0x0F31DAB3AC, 0x0056A5D085, 0x010652E1D4,
    0x022B1DFEAD, 0x0265AD0472, 0x034FE91B86, 0x03FF962CD5,
    0x043A25329A, 0x0474B4385F, 0x04E9D243E9, 0x05246149AE,
    0x05997F5538, 0x0683BB6C4C, 0x06BE4A7211, 0x07E3158EEA,
    0x081DA494AF, 0x0858339A74, 0x08CD51A5FE, 0x09F21CC2D7,
    0x0A2CABC89C, 0x0ADC58D9EB, 0x0B16E7DFB0, 0x0B8C05EB3A,
    0x0D25EF139D, 0x0D607E1962, 0x0E4ABA3076, 0x02DDE6A3DA,
    0x043D40C678, 0x05620BE351, 0x064C47FA65, 0x0686D7002A,
    0x06C16605EF, 0x06FBF50BB4, 0x08D06D39DC, 0x09F53856B5,
]

# Canonical tag36h11 codewords for family indices 0, 1, 2 (apriltag/tag36h11.c) — the
# published constants the test self-checks the embedded table against.
CANONICAL_INDEX_0_1_2 = (0x0D5D628584, 0x0D97F18B49, 0x0DD280910E)


def code_for_id(tag_id: int) -> int:
    """The tag36h11 codeword for WPILib field tag ``tag_id`` (1-based family index)."""
    if not 1 <= tag_id <= len(_TAG36H11_CODES):
        raise ValueError(f"tag id {tag_id} out of embedded range 1..{len(_TAG36H11_CODES)}")
    return _TAG36H11_CODES[tag_id]


def data_bits(tag_id: int) -> np.ndarray:
    """The inner 6x6 data grid for ``tag_id`` (1=white, 0=black), MSB-first row-major."""
    code = code_for_id(tag_id)
    bits = np.zeros((6, 6), dtype=np.uint8)
    for r in range(6):
        for c in range(6):
            shift = 35 - (r * 6 + c)
            bits[r, c] = (code >> shift) & 1
    return bits


def tag_bitmap(tag_id: int, *, border: bool = True) -> np.ndarray:
    """Render tag ``tag_id`` as an (N, N) uint8 grid (0=black, 255=white).

    With ``border`` (default): 10x10 — a 1-module WHITE quiet zone, a 1-module BLACK
    frame, then the 6x6 data (the full white-panel layout). Without: the 8x8
    black-framed core only.
    """
    data = data_bits(tag_id)
    if border:
        grid = np.ones((10, 10), dtype=np.uint8)  # white quiet zone
        grid[1:9, 1:9] = 0  # black frame
        grid[2:8, 2:8] = data  # data (1=white)
    else:
        grid = np.zeros((8, 8), dtype=np.uint8)
        grid[1:7, 1:7] = data
    return grid * np.uint8(255)


def tag_rgb(tag_id: int, *, scale: int = 40, border: bool = True) -> np.ndarray:
    """Nearest-neighbour-upscaled RGB (H, W, 3) uint8 bitmap for texturing.

    ``scale`` is the pixel size of one tag module. 40 px/module -> a 400x400 panel
    texture, crisp at battleroom camera-feed resolution.
    """
    grid = tag_bitmap(tag_id, border=border)
    big = np.repeat(np.repeat(grid, scale, axis=0), scale, axis=1)
    return np.repeat(big[:, :, None], 3, axis=2)
