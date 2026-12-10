"""NaN pixels: what each path does with them today, pinned.

The scalar clamps are ordered comparisons, and NaN fails every comparison, so
the scalar BT2390 path writes NaN through to the output — per channel in the
rgb representation, and across the whole pixel in ictcp, where the matrix
mixes it. The SIMD clamps are Highway Min/Max, which absorb NaN, so the SIMD
path writes a finite value. HLG differs again: the scalar path's luminance
guard turns a NaN pixel fully black, while the SIMD path's per-channel clamp
zeroes only the NaN channel and still renders the other two.

The shared fixtures carry no NaN, so none of this was pinned until now. These
tests record the current behaviour so it is visible and every change to it is
a deliberate one. Aligning the paths on invalid input is an open design
question — the scalar kernels are the declared reference (src/simd.h) — and
whoever decides it must update this file with the decision.

The assertions are about finiteness and position, not exact values: the
accuracy gates against the oracle live in the other plugin test files, and
the oracle does not model NaN inputs.
"""

import numpy as np

from vsharness import LINEAR_BT2020, make_clip, run

# One NaN channel per row, plus a clean control row.
NAN_ROWS = np.array(
    [
        [np.nan, 0.5, 0.25],
        [0.5, np.nan, 0.25],
        [0.5, 0.25, np.nan],
        [0.5, 0.5, 0.5],
    ],
    dtype=np.float32,
)

HLG_BT2020 = {"_Transfer": 18, "_Primaries": 9, "_Range": 1}

# BT2390 needs a source range unless the clip carries mastering metadata;
# these clips carry neither, so the arguments are given.
SRC = dict(src_min=0.0001, src_max=1000.0)


def test_scalar_bt2390_passes_nan_through_per_channel(plugin):
    """rgb is channel-independent: one NaN in, one NaN out, same position."""
    got, _ = run(
        plugin.BT2390(
            make_clip(NAN_ROWS, LINEAR_BT2020), representation="rgb", simd=False, **SRC
        )
    )
    for row, channel in ((0, 0), (1, 1), (2, 2)):
        assert np.isnan(got[row, channel]), (row, channel)
    assert not np.isfinite(got).all()
    # The control row and the non-NaN channels of the NaN rows stay finite.
    assert np.isfinite(got[3]).all()
    for row, channel in ((0, 0), (1, 1), (2, 2)):
        others = [c for c in range(3) if c != channel]
        assert np.isfinite(got[row, others]).all()


def test_scalar_bt2390_ictcp_spreads_nan_across_the_pixel(plugin):
    """ictcp runs the matrices, so one NaN channel poisons all three."""
    got, _ = run(
        plugin.BT2390(
            make_clip(NAN_ROWS, LINEAR_BT2020),
            representation="ictcp",
            simd=False,
            **SRC,
        )
    )
    for row in (0, 1, 2):
        assert np.isnan(got[row]).all(), row
    assert np.isfinite(got[3]).all()


def test_simd_bt2390_absorbs_nan(plugin):
    """The Highway Min/Max clamps keep NaN out of the output entirely."""
    for representation in ("rgb", "ictcp"):
        got, _ = run(
            plugin.BT2390(
                make_clip(NAN_ROWS, LINEAR_BT2020), representation=representation, **SRC
            )
        )
        assert np.isfinite(got).all(), representation


def test_scalar_hlg_makes_a_nan_pixel_black(plugin):
    """The luminance guard !(ys > 0) fails for NaN, so the whole pixel is 0."""
    got, _ = run(plugin.HLG(make_clip(NAN_ROWS, HLG_BT2020), simd=False))
    for row in (0, 1, 2):
        assert (got[row] == 0.0).all(), row
    assert np.isfinite(got[3]).all()
    assert (got[3] != 0.0).all()


def test_simd_hlg_zeroes_only_the_nan_channel(plugin):
    """The per-channel clamp absorbs NaN; the other channels still render."""
    got, _ = run(plugin.HLG(make_clip(NAN_ROWS, HLG_BT2020)))
    for row, channel in ((0, 0), (1, 1), (2, 2)):
        assert got[row, channel] == 0.0, (row, channel)
        others = [c for c in range(3) if c != channel]
        assert (got[row, others] > 0.0).all(), (row, channel)
    assert np.isfinite(got).all()
    assert (got[3] > 0.0).all()
