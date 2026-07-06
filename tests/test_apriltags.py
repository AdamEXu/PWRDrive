"""tag36h11 generator tests (build step 5 deliverable 3).

Verifies the embedded codeword table against the published canonical AprilTag
constants (apriltag/tag36h11.c), so a stale or edited table fails loudly, plus the
bitmap layout (quiet border + black frame + 6x6 data).
"""

from __future__ import annotations

import numpy as np

from pwrdrive.assets import apriltags


def test_embedded_table_matches_canonical():
    """The embedded codeword table must equal the published tag36h11 family codes for
    indices 0, 1, 2 (apriltag/tag36h11.c) — proves the table is the real family, not a
    stale/edited copy. WPILib field tag ID N maps to family index N, so code_for_id(1)
    is family index 1."""
    for idx, expected in enumerate(apriltags.CANONICAL_INDEX_0_1_2):
        assert apriltags._TAG36H11_CODES[idx] == expected
    # ID mapping: field tag 1 -> family index 1.
    assert apriltags.code_for_id(1) == apriltags._TAG36H11_CODES[1]


def test_data_bits_reconstruct_code():
    """The 6x6 data grid must be the MSB-first row-major expansion of the codeword."""
    for tid in (1, 5, 17, 32):
        bits = apriltags.data_bits(tid)
        assert bits.shape == (6, 6)
        code = 0
        for r in range(6):
            for c in range(6):
                code = (code << 1) | int(bits[r, c])
        assert code == apriltags.code_for_id(tid)


def test_bitmap_layout():
    """10x10 bitmap: 1px white quiet zone, 1px black frame, 6x6 data inside."""
    grid = apriltags.tag_bitmap(1, border=True)
    assert grid.shape == (10, 10)
    # outer ring is white (quiet zone)
    assert (grid[0, :] == 255).all() and (grid[-1, :] == 255).all()
    assert (grid[:, 0] == 255).all() and (grid[:, -1] == 255).all()
    # frame ring (index 1 and 8) is black
    assert (grid[1, 1:9] == 0).all() and (grid[8, 1:9] == 0).all()
    # inner 6x6 matches the data bits
    data = apriltags.data_bits(1) * np.uint8(255)
    assert (grid[2:8, 2:8] == data).all()


def test_rgb_upscale_is_binary():
    rgb = apriltags.tag_rgb(1, scale=10, border=True)
    assert rgb.shape == (100, 100, 3)
    assert set(np.unique(rgb).tolist()) <= {0, 255}


def test_out_of_range_id_raises():
    import pytest

    with pytest.raises(ValueError):
        apriltags.code_for_id(0)
    with pytest.raises(ValueError):
        apriltags.code_for_id(999)
