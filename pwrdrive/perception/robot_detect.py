"""Bumper-band robot detection: camera frame -> other robots' positions + covariance.

    row window -> alliance chroma -> per-COLUMN vertical runs -> fragments
      -> per-column known-height ranging -> square-footprint centre solve -> covariance

The cue is the rule-mandated alliance-coloured BUMPER ZONE (manual.md:366, z in
[0.0635, 0.14605] m). It is the only feature on an FRC robot that is simultaneously
required to exist, required to sit in a KNOWN HEIGHT BAND, and alliance-coded, so one
horizontal edge of it yields a range the way fuel's contact line does, plus identity.

Occlusion is the normal case, not the exception (docs/robot_detection.md, the census:
partial 45.1% of frames globally, 57.1% within 6 m, 91.7% when pinned; full 25.9%
within 6 m). Three consequences are baked into the representation:

  - **Per-column runs, never a rectangle.** A robot occluder removes whole COLUMNS, and
    a row-based range estimator barely cares: the edge row is one estimate per visible
    column, so ``sigma_r`` scales as ``1/sqrt(n_cols)``. A detector that fits a
    bounding box, or gates on band completeness, discards the 45-57% of frames that are
    partial. Fewer visible pixels must mean a LARGER covariance, never a dropped
    detection -- there is no ``truncated`` boolean here for that reason.
  - **The damaged axis is CROSS-range, not along-range.** With one end of the band cut,
    the centre lies anywhere in the width the occluder could be hiding, so
    ``sigma_cross`` saturates at ~0.26 m and is independent of range. Not knowing WHERE
    along the silhouette you are also costs range, but only at E[tan psi] = 0.44 of what
    it costs cross-range, so the ratio stays ~2.3:1 at 30% visibility. The previous
    detector inflated the along-range axis alone: right shape, wrong axis.
  - **The band ranges to a SURFACE, not to the centre.** The old detector had no model
    of this at all. For a square footprint of half-side ``a`` at line-of-sight-relative
    yaw ``psi``, the apparent width is ``2a(cos psi + sin psi)`` and the depth from the
    centre to the surface along the centre ray is ``a / cos psi`` -- so an unoccluded
    silhouette measures its own depth correction, and a truncated one falls back to the
    mean over psi (0.513 m) with the spread (0.054 m) carried in the covariance.

Two range estimators with disjoint systematics, as ``fuel_detect`` cross-checks its
plane and size estimates: ``band_range_from_edge`` (precise, needs mount height and
pitch and the target's ground elevation) and ``band_range_from_span`` (immune to all
three, ~4x noisier). EDGE off the band TOP supplies the number; SPAN is the shape gate
that says the thing is band-shaped at all, and -- only while its elevation resolution
beats the 0.165 m it has to resolve -- the elevation channel. Past ``max_range`` the
detector reports NOTHING rather than garbage.

No OpenCV. The whole per-frame cost lives in a horizon-anchored ROW WINDOW whose extent
is a function of mount height, pitch and calibration -- a constant, not a search.

Everything geometric here is round-tripped against forward projection in
``tests/test_robot_detect_geometry.py``; the end-to-end accuracy is measured, stratified
by ground-truth occlusion, by ``scripts/perception/robot_detect_eval.py``.

BAND HEIGHT IS A PARAMETER, and it has to be. ``RULE_BAND`` is what real hardware
wears. The sim does not wear it: the alliance mesh spans z in [-0.0437, +0.0833] m
instead of [0.0635, 0.14605], and the robot's own climber and chassis meshes cover most
of what is left, so the rendered band is 0.066 m tall with a bottom boundary that is an
occlusion accident rather than a height (``SIM_BAND``, calibrated by
``scripts/perception/sim_band_calibration.py``). Measure with ``SIM_BAND``, deploy with
``RULE_BAND``, and read ``docs/robot_detection.md`` §9.1 before trusting any end-to-end
number taken against the sim as a prediction of hardware.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from pwrdrive.perception.calibration import CameraCalibration
from pwrdrive.perception.fuel_detect import undistort_point  # noqa: F401  (re-export)

BUMP_CREST = 0.16542  # m, assets/field/rebuilt_2026_v2.toml — above the whole rule band
VMAX = 4.4  # m/s, docs/swerve_envelope_calibration.md
AMAX = 6.2  # m/s^2, ditto
FIELD_LX, FIELD_LY = 16.5410, 8.0690  # assets/field/rebuilt_2026_v2.toml

# E[sec psi] and sd[sec psi] for psi uniform on [0, 45 deg] — the depth correction from
# a square's centre to its surface along the centre ray when the aspect is unmeasurable.
SEC_MEAN, SEC_SD = 1.1222006, 0.1179310
# E[cos psi + sin psi] over the same — the apparent width of an unoccluded square.
KAPPA_MEAN = 1.2732389
# E[tan psi] over the same — how fast the surface range changes as you move sideways
# along a square's silhouette, i.e. what a cross-range error costs in along-range.
SLOPE_MEAN = 0.4413306


@dataclass(frozen=True)
class BandModel:
    """The alliance-coloured band's height above the carpet and the footprint under it.

    ``z_hi_sigma`` / ``z_lo_sigma`` are how well each boundary is a KNOWN height rather
    than an accident of the target's own structure. They are not decoration: the drop to
    an edge divides straight into the range, and the elevation the span estimator
    recovers is the edge heights amplified by ``r / height`` — 36x at 3 m — so a 5 mm
    doubt about where a bumper's bottom is becomes 0.18 m of doubt about whether the
    target is standing on a BUMP. Which estimator is trusted follows from these numbers.
    """

    z_lo: float
    z_hi: float
    footprint: float  # bumper perimeter side length, m
    source: str
    z_hi_sigma: float = 0.005
    z_lo_sigma: float = 0.005
    # How far BEHIND the footprint's own silhouette the nearest visible coloured pixel
    # sits. Zero for a real bumper, which IS the footprint's outer surface by rule. Not
    # zero for the sim, whose coloured mesh is inset and whose corners are covered by
    # the robot's own climber — measured, not fitted to make a number look better, and
    # declared here rather than in the detector so it cannot leak into a hardware claim.
    silhouette_inset: float = 0.0
    inset_sigma: float = 0.05

    @property
    def height(self) -> float:
        return self.z_hi - self.z_lo

    @property
    def half_width(self) -> float:
        return 0.5 * self.footprint


# manual.md:366 (glossary p161): BUMPER ZONE is 2.5 in to 5.75 in from the floor. G410
# forbids extensions that lift bumpers out of it, so every robot wears alliance colour
# across this band and across no other band. Footprint from RobotParams.bumper_width.
RULE_BAND = BandModel(0.0635, 0.14605, 0.9144, "manual.md:366 BUMPER ZONE + G410",
                      z_hi_sigma=0.005, z_lo_sigma=0.005)

# Measured against the RENDERED robot, not against the mesh bounding box: 18 placements
# x 15 columns, each chroma boundary ray-cast back to its 3-D hit
# (scripts/perception/sim_band_calibration.py). The TOP boundary is clean —
# 0.0827 +- 0.0018 m, the mesh's own top face. The BOTTOM boundary is not a height at
# all: it is wherever the robot's own climber and chassis meshes stop covering the
# bumper, 0.0169 +- 0.0135 m, drifting with aspect. So the sim's alliance band is 0.066 m
# tall instead of the rule's 0.0826, sits 0.06 m too low, AND has no usable lower edge.
# docs/robot_detection.md §9.1: the mesh height fix is necessary and not sufficient.
SIM_BAND = BandModel(0.0169, 0.0827, 0.870, "PWRDrive rendered robot, measured",
                     z_hi_sigma=0.0018, z_lo_sigma=0.0135,
                     silhouette_inset=0.25, inset_sigma=0.16)

# Backwards-compatible names for callers that predate BandModel.
BAND_LO, BAND_HI = RULE_BAND.z_lo, RULE_BAND.z_hi
BAND_H = RULE_BAND.height
ROBOT_WIDTH = RULE_BAND.footprint


# --- geometry primitives (verified in tests/test_robot_detect_geometry.py) --------------


def _axis_ratio(yn: float, pitch: float) -> float:
    """``forward / down`` for a normalised image ray under nose-down ``pitch``.

    Forward distance to a feature ``drop`` metres below the camera is ``drop * A``.
    Same convention as ``fuel_detect.ray_to_plane`` but SIGNED: a feature above the
    camera has drop < 0 and A < 0, and the product is still the right distance. That
    matters — a rear plate at 0.2527 m looks UP at the band of a robot on a BUMP.
    Returns nan for a ray behind the camera or one too near horizontal to range.
    """
    cp, sp = np.cos(pitch), np.sin(pitch)
    down = yn * cp + sp
    fwd = -yn * sp + cp
    if fwd <= 0.0 or abs(down) < 1e-9:
        return float("nan")
    return float(fwd / down)


def band_range_from_edge(
    u: float,
    v: float,
    z_edge: float,
    cam_h: float,
    calib: CameraCalibration,
    pitch: float = 0.0,
    elevation: float = 0.0,
) -> float:
    """Horizontal range to a band edge of KNOWN height ``z_edge`` above the carpet.

    The estimator that survives horizontal truncation: it needs one row, not a shape.
    Error obeys the same law ``fuel_detect`` does, with the ball's full camera height
    replaced by the DROP to the edge::

        sigma_r = r^2 * sigma_v / (f * (cam_h - z_edge - elevation))

    The drop is what makes mount height matter: 0.348 m to the band top from a front
    plate, 0.107 m from a rear plate, so the same pixel is worth 3.3x more range error
    on the rear pair (docs/robot_detection.md §3).

    ``elevation`` is the carpet height under the TARGET (BUMP crest 0.165 m). Leaving it
    at 0 for a robot on a bump reports ~1.9x the true range from a front plate; from a
    rear plate the drop changes SIGN, so an uncorrected estimate does not merely degrade,
    it is rejected.
    """
    xn, yn = undistort_point(u, v, calib)
    drop = cam_h - z_edge - elevation
    a = _axis_ratio(yn, pitch)
    if abs(drop) < 1e-6 or not np.isfinite(a):
        return np.inf
    fwd = drop * a
    if fwd <= 0.0:
        return np.inf
    cp, sp = np.cos(pitch), np.sin(pitch)
    f_comp = -yn * sp + cp
    return float(fwd * np.hypot(f_comp, xn) / f_comp)


def band_range_from_span(
    u: float,
    v_top: float,
    v_bot: float,
    cam_h: float,
    calib: CameraCalibration,
    pitch: float = 0.0,
    band: BandModel = RULE_BAND,
) -> tuple[float, float]:
    """Range AND target ground elevation from the band's angular span. Both edges needed.

    Writing ``A_i`` for each edge's forward/down ratio and ``r = (cam_h - z_i - e) A_i``
    for both edges, the camera height and the elevation cancel::

        r_forward = H_band * A_top * A_bot / (A_top - A_bot)
        e         = cam_h - (z_top A_top - z_bot A_bot) / (A_top - A_bot)

    So this estimator is immune to mount-height error, to mount-pitch error (both edges
    shift together) and to the target standing on a BUMP — the three systematics that
    bias ``band_range_from_edge``. It pays for that with precision: its effective drop
    is the band height, ~4x worse than a front plate's edge drop.

    The recovered ``e`` is also the cheapest false-positive filter available: a genuine
    bumper on carpet gives e ~ 0, on a BUMP ~ 0.165; painted field trim gives neither.
    """
    xn, yn_t = undistort_point(u, v_top, calib)
    _, yn_b = undistort_point(u, v_bot, calib)
    a_t, a_b = _axis_ratio(yn_t, pitch), _axis_ratio(yn_b, pitch)
    if not (np.isfinite(a_t) and np.isfinite(a_b)):
        return np.inf, np.nan
    denom = a_t - a_b
    if abs(denom) < 1e-9:
        return np.inf, np.nan
    fwd = band.height * a_t * a_b / denom
    if fwd <= 0.0:
        return np.inf, np.nan
    elev = cam_h - (band.z_hi * a_t - band.z_lo * a_b) / denom
    cp, sp = np.cos(pitch), np.sin(pitch)
    f_comp = -yn_t * sp + cp
    return float(fwd * np.hypot(f_comp, xn) / f_comp), float(elev)


def band_sigma_range(
    r: float, drop: float, f: float, sigma_v_px: float = 1.0, n_cols: int = 1
) -> float:
    """``sigma_r = r^2 sigma_v / (f * drop)``, with the edge row averaged over columns.

    ``n_cols`` is the whole point of the partial-occlusion design: the edge row is one
    estimate per visible column, so losing 90% of the band costs a factor sqrt(10) in
    range sigma, not the detection.
    """
    if drop <= 0.0:
        return np.inf
    return float(r * r * (sigma_v_px / np.sqrt(max(n_cols, 1))) / (f * drop))


def band_sigma_cross(
    r: float,
    w_visible: float,
    both_ends_free: bool,
    bearing_sigma_rad: float = 0.002,
    footprint: float = 0.9144,
) -> float:
    """Cross-range sigma for a band fragment.

    With both ends free the fragment IS the robot's silhouette and its midpoint is the
    centre. With one end cut, the centre lies uniformly anywhere in the width the
    occluder could be hiding, so sigma is that span / sqrt(12) — 0.24 m for a
    10%-visible band, independent of range. This is the axis partial occlusion damages;
    the previous width-based detector inflated the ALONG-range axis instead, which is
    the wrong one for a band detector.
    """
    s = r * bearing_sigma_rad
    if both_ends_free:
        return float(s)
    hidden = max(footprint - w_visible, 0.0)
    return float(np.hypot(s, hidden / np.sqrt(12.0)))


def band_cov(
    bearing_rad: float, sigma_along: float, sigma_cross: float, pose_sigma: float = 0.10
) -> np.ndarray:
    """Field-frame 2x2 covariance from along/cross-range sigmas at ``bearing_rad``."""
    s_a = sigma_along**2 + pose_sigma**2
    s_c = sigma_cross**2 + pose_sigma**2
    ct, st = np.cos(bearing_rad), np.sin(bearing_rad)
    return np.array(
        [
            [s_a * ct * ct + s_c * st * st, (s_a - s_c) * ct * st],
            [(s_a - s_c) * ct * st, s_a * st * st + s_c * ct * ct],
        ]
    )


def depth_correction(apparent_width: float, footprint: float) -> tuple[float, float]:
    """(depth, sigma) from a square footprint's centre to its surface along the centre ray.

    For half-side ``a`` and a line-of-sight-relative yaw ``psi``, a square's apparent
    width is ``2a(cos psi + sin psi)`` and its centre sits ``a / cos psi`` behind the
    point where the centre ray meets the surface. Both are monotone in psi over
    [0, 45 deg] and the square's 90 deg symmetry covers the rest, so an unoccluded
    silhouette measures its own correction. ``apparent_width <= 0`` means the width was
    not measurable (an end is cut): fall back to the mean over psi with its spread.
    """
    a = 0.5 * footprint
    if not (apparent_width > 0.0):
        return a * SEC_MEAN, a * SEC_SD
    k = float(np.clip(apparent_width / (2.0 * a), 1.0, math.sqrt(2.0)))
    psi = math.asin(min(k / math.sqrt(2.0), 1.0)) - math.pi / 4.0
    return a / math.cos(psi), a * 0.02


# --- chroma ----------------------------------------------------------------------------


def alliance_chroma(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(redness, blueness), each ``(C - max(other two)) / C`` normalised by intensity.

    Normalising by the dominant channel is what survives shadow, exactly as
    ``fuel_detect.yellowness`` does: cloth in shade is darker but no less red. The
    ``max`` of the OTHER TWO channels — not their mean — is what separates a red bumper
    from the field's orange BUMP, which is the one confusion that matters here. Measured
    on rendered frames: red bumper 0.92, blue bumper 0.92, BUMP crest 0.54, fuel 0.14,
    hub 0.13. A mean-based score puts the BUMP at 0.69 and the gap disappears.

    Sim materials, not a Bayer sensor: on hardware under venue lighting with AWB the
    orange/red separation is a genuine hue confusion at low saturation, and the
    elevation gate in ``detect_robots`` is what has to catch it (a BUMP crest ranges to
    e ~ 0.165 and is not one footprint wide with free ends).
    """
    a = rgb.astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    red = (r - np.maximum(g, b)) / np.maximum(r, 1.0)
    blue = (b - np.maximum(r, g)) / np.maximum(b, 1.0)
    return red, blue


def alliance_mask(rgb: np.ndarray, alliance: str, chroma_min: float, value_min: int) -> np.ndarray:
    """``alliance_chroma(rgb)[i] > chroma_min`` without the float conversion.

    ``(C - max(others)) / C > t`` is exactly ``max(others) < (1 - t) * C``, so the whole
    classifier is two integer compares on the uint8 frame. That matters: this runs over
    ~0.5 Mpx per camera per frame and the float path was 40% of the detector's cost.
    """
    c = {"red": 0, "blue": 2}[alliance]
    dom = rgb[..., c]
    others = np.maximum(rgb[..., (c + 1) % 3], rgb[..., (c + 2) % 3])
    lim = (dom.astype(np.uint16) * int(round((1.0 - chroma_min) * 256))) >> 8
    return (others < lim) & (dom > value_min)


def _undistort_arrays(
    u: np.ndarray, v: np.ndarray, calib: CameraCalibration, iters: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised Brown-Conrady inversion (``fuel_detect.undistort_point``, batched)."""
    k = calib.K
    x = (u - k[0, 2]) / k[0, 0]
    y = (v - k[1, 2]) / k[1, 1]
    k1, k2, p1, p2, k3 = calib.dist
    x0, y0 = x.copy(), y.copy()
    for _ in range(iters):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        x = (x0 - dx) / radial
        y = (y0 - dy) / radial
    return x, y


# --- configuration + outputs ------------------------------------------------------------


@dataclass(frozen=True)
class RobotDetectorConfig:
    band: BandModel = RULE_BAND
    # Chroma gate. 0.62 sits in the measured gap between a bumper (0.92) and the orange
    # BUMP (0.54); it is a HUE decision with a wide value tolerance so faded or shadowed
    # cloth still passes (docs/robot_detection.md §7.3).
    chroma_min: float = 0.62
    # What is LOOKED AT. Between this and chroma_min a fragment still becomes a
    # detection, with reduced confidence and inflated sigma, so a desaturated bumper
    # degrades instead of vanishing. 0.45 is below the sim's orange BUMP crest (0.54);
    # the gates that reject the BUMP are geometric (shape, width, depth extent), which
    # is the point — a colour threshold should not be the thing holding this up.
    chroma_soft: float = 0.45
    value_min: int = 25
    max_runs: int = 20000  # bound on _group_fragments' work in a scrum
    max_open_frags: int = 256
    col_stride: int = 1
    min_cols: int = 3  # minimum viable evidence: one edge, >=3 columns wide
    min_run_px: int = 3
    row_join_px: float = 6.0  # how far a run's top may jump between adjacent columns
    # Below 0.8 m a 0.9 m robot is in contact, its band overflows the frame, and the
    # row window would have to cover the whole lower half to hold it.
    min_range: float = 0.8
    max_range: float = 8.0  # past this the band is <12 px and 68% of pairs are blind
    min_drop: float = 0.06  # smallest cam_h - z - elevation worth ranging off
    # Elevations a real bumper can sit at. The recovered elevation must snap to one of
    # them; anything else is field trim, a reflection, or a merge of two targets.
    elevations: tuple[float, ...] = (0.0, BUMP_CREST)
    elev_tol: float = 0.05
    # The observed band height, in units of the modelled one, that a fragment must show.
    height_ratio_lo: float = 0.35
    height_ratio_hi: float = 2.20
    max_width_frac: float = 1.15  # of the footprint's diagonal, before it is not a robot
    # Along-range extent a square footprint can show: 2a*max(cos psi, sin psi) <= one
    # full side. 1.15 leaves 15% for the band model's own inset and for shading.
    max_depth_frac: float = 1.15
    # Error budget (docs/robot_detection.md §5). sigma_pitch dominates past ~4 m and is
    # an EXTRINSIC calibration number, not a detector number.
    sigma_v_px: float = 1.0
    sigma_bearing_rad: float = 0.002
    # Two EMPIRICAL floors, fitted to the measured residuals in
    # scripts/perception/robot_detect_eval.py, not derived. They exist because the
    # geometric budget above assumes the visible chroma IS the bumper's silhouette and
    # the footprint IS a square of known size, and neither is true: shading and the
    # target's own structure clip the band's ends and its top edge unevenly, and a real
    # (or CAD) bumper is neither square nor sharply bounded. Without them the detector
    # reports a p50 Mahalanobis of 12.5 against a chi2_2 median of 1.39 — a covariance
    # that is confidently wrong, which is worse for a tracker than an honest wide one.
    sigma_centre_m: float = 0.16  # cross-range: visible chroma vs true silhouette
    sigma_depth_m: float = 0.10  # along-range: square-footprint depth model
    sigma_mount_h: float = 0.005
    sigma_pitch_rad: float = math.radians(0.25)
    pose_sigma: float = 0.05
    merge_gap_frac: float = 1.0  # merge fragments closer than this * footprint
    min_confidence: float = 0.15
    bounds_inset_m: float = 0.30  # how far inside the field wall a centre must lie


@dataclass(frozen=True)
class RobotDetection:
    """One bumper-band fragment resolved to a robot centre, with an honest covariance."""

    body_xy: np.ndarray  # (2,) ego ROBOT frame (x forward, y left); nan without ego_pose
    field_xy: np.ndarray  # (2,) field frame
    cov: np.ndarray  # (2, 2) field-frame position covariance
    alliance: str  # "red" | "blue"
    visible_fraction: float  # visible silhouette width / expected full width, 0..1
    confidence: float  # 0..1, "is this a bumper", NOT a localisation quality
    range_m: float
    bearing_rad: float  # in the camera frame
    elevation: float  # recovered carpet height under the target
    n_cols: int
    estimator: str  # span | edge_top | edge_bot | edge_ambiguous
    sigma_along: float
    sigma_cross: float
    camera: str = ""
    field_bearing_rad: float = 0.0  # line of sight in the FIELD frame; cov's major axis
    # True when a NEARER band sits angularly adjacent to this one, i.e. the near edge
    # this detection anchored on is probably the occluder's, not the target's.
    occluder_adjacent: bool = False
    # Median alliance chroma over the fragment. Below ``chroma_min`` the detection came
    # in on the soft gate and its confidence is scaled by how far short it fell.
    chroma: float = 1.0
    # Set when the field map admits BOTH carpet and BUMP-crest elevations for this ray
    # and the span cannot separate them: two detections are emitted, not one averaged.
    elev_ambiguous: bool = False


@dataclass
class _Fragment:
    cols: np.ndarray
    v_top: np.ndarray
    v_bot: np.ndarray
    top_cut: bool
    bot_cut: bool
    left_cut: bool
    right_cut: bool
    # Per-column edge freedom. The fragment-level flags are medians and decide WHICH
    # edge supplies the range; these decide which columns can carry a SPAN, and a
    # fragment mostly clipped by the row window can still have a minority of columns
    # showing both boundaries. That minority is what applies the shape gate to the
    # partial fragments the old fragment-level test skipped entirely.
    free_t: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    free_b: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    chroma: float = 1.0  # median alliance chroma, mapped back onto the chroma scale


def band_row_window(
    calib: CameraCalibration,
    cam_h: float,
    pitch: float,
    cfg: RobotDetectorConfig,
) -> tuple[int, int]:
    """Rows in which a band at ``r in [min_range, max_range]`` can possibly appear.

    A horizon-anchored constant per camera, not a search: it is a function of mount
    height, pitch and calibration only. 38% of the frame from a front plate, 17% from a
    rear one, and it is where the whole per-frame cost saving lives (§10).
    """
    cp, sp = math.cos(pitch), math.sin(pitch)
    fy, cy = float(calib.K[1, 1]), float(calib.K[1, 2])
    rows: list[float] = []
    for e in cfg.elevations:
        for z in (cfg.band.z_lo, cfg.band.z_hi):
            drop = cam_h - z - e
            # A drop this small cannot be ranged at all (sigma_r ~ 1/drop), so the rows
            # it would open up are not worth the pixels. This is what keeps a rear plate
            # at 0.2527 m from widening its window to 86% of the frame for BUMP targets
            # it is going to reject anyway.
            if drop < cfg.min_drop:
                continue
            # A target off the optical axis is at a shorter FORWARD distance than its
            # horizontal range, which pushes its rows DOWN; 0.6 covers a +-53 deg lens.
            for fwd in (0.6 * cfg.min_range, cfg.max_range):
                a = fwd / drop
                den = a * cp + sp
                if abs(den) < 1e-9:
                    continue
                rows.append(cy + fy * (cp - a * sp) / den)
    if not rows:
        return 0, calib.height
    margin = 8.0 + 0.02 * calib.height  # distortion is applied after this window
    v0 = max(0, int(math.floor(min(rows) - margin)))
    v1 = min(calib.height, int(math.ceil(max(rows) + margin)))
    return v0, max(v1, v0 + 1)


def column_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Maximal vertical runs of ``mask``, per column. Returns (col, v_top, v_bot_incl).

    Column runs, not connected components: occlusion splits a band into an
    unpredictable number of pieces and a labeller's output is a bounding box — the
    rectangle this design exists to avoid. Runs degrade continuously and ``n_cols``
    falls out as the natural precision weight. Also cheaper: no union-find, one pass.
    """
    h, w = mask.shape
    pad = np.zeros((w, h + 2), dtype=bool)  # (W, H) so runs lie along axis 1
    pad[:, 1:-1] = mask.T
    f = pad.ravel()
    # A False between every pair of columns means a run can never straddle two columns,
    # so rising and falling edges alternate and pair up by position — one flatnonzero
    # over the whole window instead of two full-array scans.
    idx = np.flatnonzero(f[1:] != f[:-1])
    starts, ends = idx[0::2] + 1, idx[1::2]
    stride = h + 2
    return starts // stride, starts % stride - 1, ends % stride - 1


def _group_fragments(
    cols: np.ndarray,
    v_top: np.ndarray,
    v_bot: np.ndarray,
    cfg: RobotDetectorConfig,
    win_h: int,
    width: int,
    win: np.ndarray | None = None,
    channel: int = 0,
) -> list[_Fragment]:
    """Chain runs across adjacent columns into fragments, keeping the edge-cut flags."""
    if cols.size == 0:
        return []
    order = np.lexsort((v_top, cols))
    cols, v_top, v_bot = cols[order], v_top[order], v_bot[order]
    # A hard bound on the work, because the cost that matters is the SCRUM: five robots
    # inside 2.5 m puts thousands of runs through this loop and the inner scan over open
    # fragments is what turns 3.7 ms into 9.2 ms. Both caps are far above anything a
    # legal field can produce (12 robots x 2 alliances x a handful of pieces each).
    if cols.size > cfg.max_runs:
        cols, v_top, v_bot = cols[: cfg.max_runs], v_top[: cfg.max_runs], v_bot[: cfg.max_runs]
    open_frags: list[list[list[int]]] = []  # [[cols], [tops], [bots]]
    done: list[list[list[int]]] = []
    last_col: list[int] = []
    for i in range(cols.size):
        c, t, b = int(cols[i]), int(v_top[i]), int(v_bot[i])
        best, best_d = -1, cfg.row_join_px + 1.0
        for k in range(len(open_frags)):
            if c - last_col[k] > cfg.col_stride:
                continue
            dt = abs(open_frags[k][1][-1] - t)
            if dt < best_d:
                best, best_d = k, dt
        if best < 0 and len(open_frags) >= cfg.max_open_frags:
            continue
        if best >= 0:
            open_frags[best][0].append(c)
            open_frags[best][1].append(t)
            open_frags[best][2].append(b)
            last_col[best] = c
        else:
            open_frags.append([[c], [t], [b]])
            last_col.append(c)
        # Retire fragments the scan has passed; keeps the inner loop short.
        for k in range(len(open_frags) - 1, -1, -1):
            if c - last_col[k] > cfg.col_stride:
                done.append(open_frags.pop(k))
                last_col.pop(k)
    done.extend(open_frags)

    out: list[_Fragment] = []
    for cc, tt, bb in done:
        if len(cc) < cfg.min_cols:
            continue
        a_c = np.asarray(cc, dtype=np.float64)
        a_t = np.asarray(tt, dtype=np.float64)
        a_b = np.asarray(bb, dtype=np.float64)
        # Chroma is sampled at each run's midpoint rather than integrated over it: one
        # fancy-index over n_cols pixels instead of a second full-frame mask, and the
        # midpoint is the least edge-contaminated row a run has.
        chroma = 1.0
        if win is not None:
            px = win[((a_t + a_b) * 0.5).astype(np.int64), a_c.astype(np.int64)].astype(
                np.float32
            )
            dom = px[:, channel]
            oth = np.maximum(px[:, (channel + 1) % 3], px[:, (channel + 2) % 3])
            chroma = float(np.median((dom - oth) / np.maximum(dom, 1.0)))
        out.append(
            _Fragment(
                cols=a_c,
                v_top=a_t,
                v_bot=a_b,
                # A run pressed against the row window is not showing a real band edge.
                top_cut=bool(np.median(a_t) <= 1.0),
                bot_cut=bool(np.median(a_b) >= win_h - 2),
                left_cut=bool(a_c.min() <= cfg.col_stride),
                right_cut=bool(a_c.max() >= width - 1 - cfg.col_stride),
                free_t=a_t > 1.0,
                free_b=a_b < win_h - 2,
                chroma=chroma,
            )
        )
    return out


def _bearing(xn: np.ndarray | float, yn: np.ndarray | float, pitch: float):
    cp, sp = math.cos(pitch), math.sin(pitch)
    return np.arctan2(-np.asarray(xn), -np.asarray(yn) * sp + cp)


def detect_robots(
    rgb: np.ndarray,
    calib: CameraCalibration,
    cam_xyz: np.ndarray,
    cam_yaw: float,
    cam_pitch: float = 0.0,
    config: RobotDetectorConfig | None = None,
    ego_pose: tuple[float, float, float] | None = None,
    camera: str = "",
    bumps: list[StaticBox] | None = None,
) -> list[RobotDetection]:
    """Find other robots' bumper bands in one frame, in field coordinates.

    ``cam_xyz`` is the camera's world position (z above CARPET), ``cam_yaw`` its world
    heading, ``cam_pitch`` nose-down. ``ego_pose`` (x, y, yaw) fills ``body_xy``.
    ``bumps`` (from ``field_static_boxes``) turns the recovered elevation into a real
    gate: a target may only be at the BUMP crest if the ray actually crosses a BUMP.
    Camera-pose error lands here as a common-mode shift of every detection in the frame,
    which is why ``pose_sigma`` is an additive floor on the covariance and not a scale.
    """
    cfg = config or RobotDetectorConfig()
    _, w_img, _ = rgb.shape
    cam_h = float(cam_xyz[2])
    v0, v1 = band_row_window(calib, cam_h, cam_pitch, cfg)
    if v1 <= v0:
        return []
    win = rgb[v0:v1]

    bump_boxes = None if bumps is None else [b for b in bumps if b.height < 0.5]

    def bump_state(r: float, bearing: float) -> tuple[bool, bool]:
        """(possibly on a BUMP, unambiguously on a BUMP) for a ground point.

        Without a ``bumps`` map both are False: carpet is assumed and the residual
        doubt is carried in the covariance. Supplying the map is what turns that doubt
        into a decision. The wide margin covers a robot with two wheels on the ramp
        already riding up; the tight one is where carpet elevation is impossible.
        """
        if bump_boxes is None:
            return False, False
        th = cam_yaw + bearing
        x, y = cam_xyz[0] + r * math.cos(th), cam_xyz[1] + r * math.sin(th)
        wide = any(b.contains(x, y, 0.5) for b in bump_boxes)
        tight = any(b.contains(x, y, -0.2) for b in bump_boxes)
        return wide, tight

    out: list[RobotDetection] = []
    for name in ("red", "blue"):
        # Two gates, not one. The SOFT one decides what is looked at; the hard one
        # decides how much a fragment is believed (see _confidence). Both are two
        # integer compares on the uint8 frame.
        mask = alliance_mask(win, name, cfg.chroma_soft, cfg.value_min)
        # Only columns that contain any alliance chroma reach the run extractor; in a
        # match that is a few hundred of 1920, and everything downstream is linear in it.
        active = np.flatnonzero(mask.any(axis=0))
        if active.size < cfg.min_cols:
            continue
        sub = mask[:, active]
        cols, tops, bots = column_runs(sub)
        keep = (bots - tops + 1) >= cfg.min_run_px
        if not keep.any():
            continue
        frags = _group_fragments(
            active[cols[keep]], tops[keep], bots[keep], cfg, mask.shape[0], w_img,
            win, {"red": 0, "blue": 2}[name],
        )
        dets: list[RobotDetection] = []
        for f in frags:
            dets.extend(
                _resolve(f, calib, cam_h, cam_pitch, v0, cfg, name, camera, bump_state)
            )
        out.extend(_merge(dets, cfg))

    world = [
        _to_world(d, cam_xyz, cam_yaw, ego_pose)
        for d in out
        if d.confidence >= cfg.min_confidence
    ]
    # A robot centre cannot be outside the field, and cannot be inside a HUB. Both were
    # previously left to the caller and no caller applied them, so every number was
    # measured on output nobody would ship. reject_static filters on HEIGHT, so a target
    # on a BUMP or in a TRENCH survives it — those are elevations, not exclusions.
    # NEGATIVE margin: a robot's bumper perimeter cannot pass the field wall, so its
    # CENTRE cannot come closer to the wall than half a footprint. 0.30 m leaves slack
    # for bumper compression and ego-pose error and still rejects the wall itself.
    margin = -cfg.bounds_inset_m
    world = [
        d
        for d in world
        if -margin <= d.field_xy[0] <= FIELD_LX + margin
        and -margin <= d.field_xy[1] <= FIELD_LY + margin
    ]
    if bumps is not None:
        world = reject_static(world, bumps)
    return _flag_occluded(world, cfg)


def _resolve(
    frag: _Fragment,
    calib: CameraCalibration,
    cam_h: float,
    pitch: float,
    v_off: int,
    cfg: RobotDetectorConfig,
    alliance: str,
    camera: str,
    bump_state=lambda _r, _b: (False, False),
) -> list[RobotDetection]:
    """One fragment -> one detection per feasible elevation hypothesis. Camera-frame.

    ``bump_state(range, bearing)`` returns (wide, tight): whether the ground point at
    that range and bearing is within a BUMP footprint under a generous margin (a robot
    partly on the ramp is already riding up) and under a tight one (it is unambiguously
    on the crest, so carpet is NOT a feasible elevation there).
    """
    band = cfg.band
    u = frag.cols
    vt = frag.v_top + v_off
    vb = frag.v_bot + v_off + 1.0  # the run's lower boundary, not its last lit row
    xn, yn_t = _undistort_arrays(u, vt, calib)
    _, yn_b = _undistort_arrays(u, vb, calib)
    cp, sp = math.cos(pitch), math.sin(pitch)
    down_t, fwd_t = yn_t * cp + sp, -yn_t * sp + cp
    down_b, fwd_b = yn_b * cp + sp, -yn_b * sp + cp
    ok = (fwd_t > 0) & (np.abs(down_t) > 1e-9) & (np.abs(down_b) > 1e-9)
    if ok.sum() < cfg.min_cols:
        return []
    u, xn, yn_t = u[ok], xn[ok], yn_t[ok]
    a_t = (fwd_t / down_t)[ok]
    a_b = (fwd_b / down_b)[ok]
    scale = np.hypot(fwd_t[ok], xn) / fwd_t[ok]  # forward distance -> horizontal range
    bearings = _bearing(xn, yn_t, pitch)

    # --- SPAN: the shape gate, and the elevation channel when it can carry one --------
    # Both estimators are computed; which one is BELIEVED is decided from the band
    # model's own edge sigmas, not from preference. The span's recovered elevation is
    # the edge heights amplified by r / band.height, so it only discriminates carpet
    # from a BUMP crest while that amplification stays under elev_tol — which is a
    # near-field statement even for a real bumper, and never true for the sim's asset.
    r_span, e_span = np.inf, np.nan
    denom = a_t - a_b
    free_t = frag.free_t[ok] if frag.free_t.size == ok.size else np.ones(ok.sum(), bool)
    free_b = frag.free_b[ok] if frag.free_b.size == ok.size else np.ones(ok.sum(), bool)
    good = (np.abs(denom) > 1e-9) & free_t & free_b
    both_edges = not (frag.top_cut or frag.bot_cut)
    if good.sum() >= cfg.min_cols:
        fwd_span = band.height * a_t[good] * a_b[good] / denom[good]
        e = cam_h - (band.z_hi * a_t[good] - band.z_lo * a_b[good]) / denom[good]
        pos = fwd_span > 0
        if pos.sum() >= cfg.min_cols:
            r_span = float(np.median(fwd_span[pos] * scale[good][pos]))
            e_span = float(np.median(e[pos]))

    # --- EDGE: the number. Whichever boundary the fragment actually shows. ------------
    if frag.top_cut and frag.bot_cut:
        estimator, z_edge, a_use = "edge_ambiguous", 0.5 * (band.z_lo + band.z_hi), a_t
    elif frag.top_cut:
        estimator, z_edge, a_use = "edge_bot", band.z_lo, a_b
    else:
        estimator, z_edge, a_use = ("span" if both_edges else "edge_top"), band.z_hi, a_t

    # --- elevation, decided by SELF-CONSISTENCY against the field map ----------------
    # The span cannot resolve a 0.165 m BUMP past ~1.2 m (sigma_e = r/H_band * edge
    # sigma, 36x at 3 m), so the previous code's "snap when the span agrees" branch
    # never fired in a match: a robot standing on a crest was reported at elev 0 and
    # ranged 0.6-0.7 m long, at full confidence, with no covariance term to cover it.
    # A range is a FIXED POINT of the elevation instead: solving with elevation e puts
    # the target at a ground point, and only an e that actually exists at that point is
    # admissible. When both admit, that is genuine ambiguity — two hypotheses are
    # emitted rather than one biased average, because the bias is one-sided and no
    # symmetric sigma covers it.
    b_med = float(np.median(bearings))
    # Range is linear in the drop, so one median of a_use*scale serves every elevation
    # hypothesis instead of one nanmedian each.
    base = a_use * scale
    base = base[np.isfinite(base) & (base > 0)]
    if base.size < cfg.min_cols:
        return []
    m_base = float(np.median(base))
    r_span_ref = (cam_h - z_edge) * m_base
    g = _Geom(frag, calib, cam_h, cfg, alliance, camera, a_use, scale, bearings,
              z_edge, estimator, r_span, frag.chroma)
    feasible: list[float] = []
    for e_cand in cfg.elevations:
        drop_c = cam_h - z_edge - e_cand
        if drop_c < cfg.min_drop:
            continue
        r_edge_c = drop_c * m_base
        # The centre of a robot showing this band sits ~half a footprint further out.
        wide, tight = bump_state(r_edge_c + 0.5 * band.footprint * SEC_MEAN, b_med)
        if (wide if e_cand > 0.0 else not tight):
            feasible.append(e_cand)
    if not feasible:
        # Neither hypothesis is self-consistent — a ray grazing a BUMP edge. Report
        # carpet and carry the whole BUMP height in sigma_along.
        choices = [(0.0, False, False)]
    elif len(feasible) == 1:
        choices = [(feasible[0], True, False)]
    else:
        sigma_e = (r_span_ref / band.height) * math.hypot(band.z_hi_sigma, band.z_lo_sigma)
        if np.isfinite(e_span) and sigma_e <= cfg.elev_tol:
            k = int(np.argmin([abs(e_span - x) for x in feasible]))
            choices = [(feasible[k], True, False)]
        else:
            choices = [(e, True, True) for e in feasible]
    return [d for c in choices if (d := _finish(g, *c)) is not None]


@dataclass(frozen=True)
class _Geom:
    """Per-column geometry shared by every elevation hypothesis of one fragment."""

    frag: _Fragment
    calib: CameraCalibration
    cam_h: float
    cfg: RobotDetectorConfig
    alliance: str
    camera: str
    a_use: np.ndarray
    scale: np.ndarray
    bearings: np.ndarray
    z_edge: float
    estimator: str
    r_span: float
    chroma: float


def _finish(
    g: _Geom, elev: float, elev_snapped: bool, elev_ambiguous: bool
) -> RobotDetection | None:
    """Range, bearing and covariance for ONE elevation hypothesis of one fragment."""
    cfg, band, frag = g.cfg, g.cfg.band, g.frag
    calib, cam_h, camera, alliance = g.calib, g.cam_h, g.camera, g.alliance
    a_use, scale, bearings = g.a_use, g.scale, g.bearings
    z_edge, estimator, r_span = g.z_edge, g.estimator, g.r_span

    drop = cam_h - z_edge - elev
    if drop < cfg.min_drop:
        # A rear plate looking UP at a bumped robot: the drop changes sign, so the
        # estimate does not merely degrade, it has to be rejected.
        return None
    r_cols = drop * a_use * scale
    valid = np.isfinite(r_cols) & (r_cols > 0)
    if valid.sum() < cfg.min_cols:
        return None
    # Compacted once and sorted once. np.nanpercentile on a 1000-column array, called
    # three times per fragment per elevation hypothesis, was 40% of the detector.
    rv = np.sort(r_cols[valid])
    q5, q10, q50, q95 = (
        float(rv[int(f * (rv.size - 1))]) for f in (0.05, 0.10, 0.50, 0.95)
    )

    # SHAPE GATE. r_span scales as 1/observed-band-height, so r_edge / r_span is the
    # observed band height in units of the modelled one. This is what stops the field's
    # alliance-coloured floor TAPE (redness 0.81, blueness 0.65 — well past the chroma
    # gate) from being ranged as a bumper: a painted strip's apparent height has no
    # relation to a bumper's. Applied whenever ANY column shows both boundaries, not
    # only when the whole fragment does — restricting it to uncut fragments let 41 of
    # the 64 empty-field tape detections through on the estimator=="span" path alone.
    if np.isfinite(r_span) and r_span > 0:
        h_ratio = q50 / r_span
        if not (cfg.height_ratio_lo <= h_ratio <= cfg.height_ratio_hi):
            return None

    # DEPTH-EXTENT GATE — the width gate's along-range twin, and the one that does not
    # need both boundaries. A square footprint of half-side a at LOS-yaw psi spans
    # 2a*max(cos psi, sin psi) in depth: at most one full side, never more, whatever is
    # occluded. A painted line receding across the image spans metres. This is the only
    # gate that fires on a floor stripe whose near edge is off-frame, which is exactly
    # the near-field case where no span exists.
    f_y = float(calib.K[1, 1])
    depth_noise = 3.0 * band_sigma_range(q95, abs(drop), f_y, cfg.sigma_v_px, 1)
    if (q95 - q5) > cfg.max_depth_frac * band.footprint + depth_noise:
        return None

    # --- centre of a square footprint from its silhouette ----------------------------
    # The band ranges to the target's SURFACE. For a square of half-side a at
    # line-of-sight-relative yaw psi, the silhouette is 2a(cos psi + sin psi) wide and
    # the centre sits a/cos psi behind where the centre ray meets the surface — so an
    # untruncated silhouette measures its own depth correction, and a truncated one
    # cannot and pays for it in sigma.
    b_lo, b_hi = float(bearings.min()), float(bearings.max())
    b_mid = 0.5 * (b_lo + b_hi)
    n = int(valid.sum())
    # The NEAREST visible surface point, not the middle one. For any convex footprint
    # the nearest point of the whole body is a vertex at r_c - a*kappa, and that anchor
    # survives losing columns as long as the near corner is among them — whereas the
    # median column's range is whatever part of the target happens to be visible, which
    # is what put a +0.56 m over-range bias on partially occluded detections.
    r_near = q10 - band.silhouette_inset
    if not np.isfinite(r_near) or r_near <= 0:
        return None
    frame_cut = frag.left_cut or frag.right_cut
    half_span = math.tan(0.5 * max(b_hi - b_lo, 1e-9))
    a_half = 0.5 * band.footprint
    r_c, d_corr, sigma_d, both_free = r_near + a_half * KAPPA_MEAN, 0.513, 0.0, False
    for _ in range(4):
        w_app = 2.0 * r_c * half_span
        # A silhouette narrower than the footprint CANNOT be complete — that is a
        # one-sided test, and it is the only cheap one: an occluder's boundary and a
        # real silhouette edge look identical over one pixel.
        both_free = (not frame_cut) and w_app >= 0.92 * band.footprint
        d_corr, sigma_d = depth_correction(w_app if both_free else -1.0, band.footprint)
        # kappa = the half-extent along the line of sight = half the apparent width.
        kappa = (0.5 * w_app / a_half) if both_free else KAPPA_MEAN
        r_c = r_near + a_half * min(max(kappa, 1.0), math.sqrt(2.0))
    w_vis = 2.0 * r_c * half_span
    if not (cfg.min_range < r_c < cfg.max_range):
        return None
    # A square footprint cannot subtend more than its own diagonal. Anything wider is a
    # painted line, a wall, or two same-alliance robots touching — none of which this
    # detector can resolve into one centre, so none of them is reported.
    if w_vis > cfg.max_width_frac * band.footprint * math.sqrt(2.0):
        return None
    w_full = w_vis if both_free else band.footprint * KAPPA_MEAN
    visible_fraction = float(np.clip(w_vis / max(w_full, band.footprint), 0.0, 1.0))

    # A cut end hides part of the silhouette, so the centre is not at the visible
    # midpoint. When the cut is the FRAME edge the direction is known and the shift is
    # applied; when it is an occluder it is not, and the whole hidden width goes into
    # sigma_cross instead. Image u increases to the right, so bearing decreases with u.
    bearing = b_mid
    hidden = 0.0 if both_free else max(band.footprint * KAPPA_MEAN - w_vis, 0.0)
    if hidden > 0 and (frag.left_cut != frag.right_cut):
        shift = 0.5 * hidden / max(r_c, 1e-3)
        bearing = b_mid + (shift if frag.left_cut else -shift)

    # --- covariance ------------------------------------------------------------------
    f = float(calib.K[1, 1])
    s_noise = band_sigma_range(r_c, abs(drop), f, cfg.sigma_v_px, n)
    s_mount = r_c * math.hypot(cfg.sigma_mount_h, band.z_hi_sigma) / abs(drop)
    s_pitch = r_c * r_c * cfg.sigma_pitch_rad / abs(drop)
    # The reference column is the visible midpoint, which is not the target's centre
    # bearing once an end is hidden. Being wrong about WHERE along the silhouette you
    # are costs range in proportion to the surface's slope, so partial occlusion leaks
    # into the along-range axis at E[tan psi] = 0.44 of what it costs cross-range —
    # damaging, but still the minor axis.
    s_ref = SLOPE_MEAN * hidden / math.sqrt(12.0)
    terms = [s_noise, s_mount, s_pitch, sigma_d, s_ref, cfg.sigma_depth_m,
             band.inset_sigma]
    if estimator == "edge_ambiguous":
        terms.append(r_c * 0.5 * band.height / abs(drop))
    if not elev_snapped:
        # No elevation recovered: carpet is assumed, but a target on a BUMP reports
        # ~1.9x its true range from a front plate, so that possibility is carried here.
        terms.append(0.25 * r_c * BUMP_CREST / abs(drop))
    if g.chroma < cfg.chroma_min:
        # Admitted on the soft gate. A desaturated band's boundary rows are where the
        # gradient crosses the threshold rather than where the cloth ends, so the edge
        # row is biased by roughly the run's own softness; carry it, do not drop it.
        terms.append(2.0 * r_c * band.height / abs(drop) * (cfg.chroma_min - g.chroma))
    sigma_along = float(np.sqrt(sum(t * t for t in terms)))
    sigma_cross = math.hypot(
        band_sigma_cross(
            r_c, w_vis, both_free, cfg.sigma_bearing_rad, band.footprint * KAPPA_MEAN
        ),
        cfg.sigma_centre_m,
    )

    conf = _confidence(n, both_free, elev_snapped, estimator, r_c, cfg, g.chroma)
    if elev_ambiguous:
        conf *= 0.5
    return RobotDetection(
        body_xy=np.array([np.nan, np.nan]),
        field_xy=np.array([np.nan, np.nan]),
        cov=band_cov(bearing, sigma_along, sigma_cross, cfg.pose_sigma),
        alliance=alliance,
        visible_fraction=visible_fraction,
        confidence=conf,
        range_m=float(r_c),
        bearing_rad=float(bearing),
        elevation=float(elev),
        n_cols=n,
        estimator=estimator,
        sigma_along=sigma_along,
        sigma_cross=sigma_cross,
        camera=camera,
        chroma=float(g.chroma),
        elev_ambiguous=elev_ambiguous,
    )


def _confidence(
    n_cols: int,
    both_free: bool,
    elev_snapped: bool,
    estimator: str,
    r: float,
    cfg: RobotDetectorConfig,
    chroma: float = 1.0,
) -> float:
    """How much of a BUMPER this is — deliberately not a localisation quality.

    ``BeliefSnapshot.conf`` multiplies existence by localisation quality today, which is
    exactly why the policy cannot tell "probably not there" from "definitely there,
    position unknown" (docs/robot_detection.md §9.4). The covariance carries geometry;
    this number carries evidence.
    """
    c = 1.0
    c *= float(np.clip(n_cols / 24.0, 0.25, 1.0))
    if elev_snapped:
        c *= 1.0
    elif estimator == "edge_ambiguous":
        c *= 0.35
    else:
        c *= 0.65
    if not both_free:
        c *= 0.85
    c *= float(np.clip(1.2 - r / cfg.max_range, 0.3, 1.0))
    # Chroma enters CONTINUOUSLY. A hard threshold is a cliff: measured on the sim's
    # bumper (redness 0.929 against a 0.62 gate), desaturating to 0.45 takes accuracy
    # from 80.8% to 34.6% within 0.5 m and to 0.40 takes it to zero — every loss a
    # non-detection. Real cloth under venue lighting through an AWB'd Bayer sensor has
    # no measured margin at all, so the soft gate admits the band and this factor plus
    # the sigma term above express how far short it fell.
    if chroma < cfg.chroma_min:
        span = max(cfg.chroma_min - cfg.chroma_soft, 1e-6)
        c *= float(np.clip(0.35 + 0.65 * (chroma - cfg.chroma_soft) / span, 0.2, 1.0))
    return float(np.clip(c, 0.0, 1.0))


def _merge(dets: list[RobotDetection], cfg: RobotDetectorConfig) -> list[RobotDetection]:
    """Fuse fragments of the same target split by an occluder in the middle.

    Two fragments at compatible range whose angular gap is under one footprint are one
    robot seen around something. Merging matters: unmerged, each half reports a centre
    half a robot off, and the pair looks like two robots to the tracker.
    """
    if len(dets) < 2:
        return dets
    dets = sorted(dets, key=lambda d: d.bearing_rad)
    merged: list[RobotDetection] = []
    cur = dets[0]
    for nxt in dets[1:]:
        gap = abs(nxt.bearing_rad - cur.bearing_rad) * 0.5 * (cur.range_m + nxt.range_m)
        dr = abs(nxt.range_m - cur.range_m)
        tol = max(0.30, 3.0 * math.hypot(cur.sigma_along, nxt.sigma_along))
        # Compatible range and a small gap are NOT sufficient: two same-alliance robots
        # side by side satisfy both, and merging them fabricates a robot at their
        # midpoint that exists nowhere. The combined silhouette must still fit inside
        # one footprint's diagonal, or these are two targets and both are reported.
        fp = cfg.band.footprint
        w_comb = gap + 0.5 * fp * (cur.visible_fraction + nxt.visible_fraction) * KAPPA_MEAN
        if (
            gap < cfg.merge_gap_frac * fp
            and dr < tol
            and w_comb <= cfg.max_width_frac * fp * math.sqrt(2.0)
        ):
            wa, wb = cur.n_cols, nxt.n_cols
            r = (cur.range_m * wa + nxt.range_m * wb) / (wa + wb)
            b = (cur.bearing_rad * wa + nxt.bearing_rad * wb) / (wa + wb)
            vf = min(1.0, cur.visible_fraction + nxt.visible_fraction)
            s_a = min(cur.sigma_along, nxt.sigma_along)
            s_c = min(cur.sigma_cross, nxt.sigma_cross)
            cur = replace(
                cur,
                range_m=r,
                bearing_rad=b,
                n_cols=wa + wb,
                visible_fraction=vf,
                sigma_along=s_a,
                sigma_cross=s_c,
                confidence=max(cur.confidence, nxt.confidence),
                cov=band_cov(b, s_a, s_c, cfg.pose_sigma),
            )
        else:
            merged.append(cur)
            cur = nxt
    merged.append(cur)
    return merged


def _flag_occluded(dets: list[RobotDetection], cfg: RobotDetectorConfig) -> list[RobotDetection]:
    """Inflate detections whose near edge is another robot's silhouette, not their own.

    Visible width is NOT a reliable occlusion indicator — a robot seen past the edge of
    a nearer one can show a plausible width and a clean top edge, and the centre solve
    then anchors on the occluder's boundary instead of the target's near vertex. What
    IS reliable is the presence of a NEARER band angularly adjacent to this one. The
    anchor is then an arbitrary point on the target's surface rather than its nearest
    vertex, so the along-range error is bounded by the footprint's own depth extent
    (2a*max(cos psi, sin psi), <= one full side) and the cross-range error by the whole
    hidden width. Both go in as additive sigma; the detection is not dropped.
    """
    if len(dets) < 2:
        return dets
    fp = cfg.band.footprint
    out: list[RobotDetection] = []
    for d in dets:
        near = False
        for o in dets:
            if o is d or o.range_m >= d.range_m - 3.0 * d.sigma_along:
                continue
            # Angularly adjacent: the occluder's silhouette touches this one's, within
            # one footprint of arc at the occluder's own range.
            arc = abs(o.bearing_rad - d.bearing_rad) * o.range_m
            if arc < 1.2 * fp:
                near = True
                break
        if not near:
            out.append(d)
            continue
        s_a = math.hypot(d.sigma_along, fp / math.sqrt(12.0))
        s_c = math.hypot(d.sigma_cross, fp * KAPPA_MEAN / math.sqrt(12.0))
        out.append(
            replace(
                d,
                sigma_along=s_a,
                sigma_cross=s_c,
                occluder_adjacent=True,
                confidence=d.confidence * 0.8,
                cov=band_cov(d.field_bearing_rad, s_a, s_c, cfg.pose_sigma),
            )
        )
    return out


def _to_world(
    d: RobotDetection,
    cam_xyz: np.ndarray,
    cam_yaw: float,
    ego_pose: tuple[float, float, float] | None,
) -> RobotDetection:
    theta = cam_yaw + d.bearing_rad
    xy = np.array(
        [cam_xyz[0] + d.range_m * math.cos(theta), cam_xyz[1] + d.range_m * math.sin(theta)]
    )
    body = np.array([np.nan, np.nan])
    if ego_pose is not None:
        dx, dy = xy[0] - ego_pose[0], xy[1] - ego_pose[1]
        c, s = math.cos(-ego_pose[2]), math.sin(-ego_pose[2])
        body = np.array([c * dx - s * dy, s * dx + c * dy])
    # The covariance was built at the camera-frame bearing; rotate it into the field.
    rot = np.array(
        [[math.cos(cam_yaw), -math.sin(cam_yaw)], [math.sin(cam_yaw), math.cos(cam_yaw)]]
    )
    return replace(
        d, field_xy=xy, body_xy=body, cov=rot @ d.cov @ rot.T, field_bearing_rad=theta
    )


# --- negative information ---------------------------------------------------------------


def unobstructed_bearings(
    dets: list[RobotDetection], calib: CameraCalibration, n_bins: int = 32, max_range: float = 8.0
) -> np.ndarray:
    """Per bearing bin, the range inside which NO alliance band was seen.

    The free-space byproduct of the same column scan, and the only information arriving
    about a target during a full-occlusion episode. Read it exactly as stated: it says a
    bumper band was not *observed*, which is weaker than "no robot is there" — a fully
    occluded robot produces the same profile. A belief layer must fold it in through
    ``FrustumReport.p_detect_fn`` with the occlusion prior, not as a hard carve.
    """
    fx, cx = float(calib.K[0, 0]), float(calib.K[0, 2])
    half = math.atan2(max(cx, calib.width - cx), fx)
    edges = np.linspace(-half, half, n_bins + 1)
    prof = np.full(n_bins, float(max_range))
    for d in dets:
        i = int(np.clip(np.searchsorted(edges, d.bearing_rad) - 1, 0, n_bins - 1))
        prof[i] = min(prof[i], d.range_m)
    return prof


# --- tracking + velocity ----------------------------------------------------------------


@dataclass(frozen=True)
class TrackerConfig:
    """Constant-velocity, because rate and a better motion model are both measured NOT
    to be the lever (docs/robot_detection.md §8): a Singer filter matching the truth
    process exactly beats CV by 0.95-1.28x, and velocity rms is flat from T=0.02 s to
    T=0.33 s. Only ``sigma_p`` moves the number."""

    accel_sigma: float = 4.0
    vmax: float = VMAX
    amax: float = AMAX
    gate_chi2: float = 9.21  # 2 dof, 99%
    max_coast_s: float = 8.0  # census p99 blind episode within 6 m is 6.24 s
    init_vel_sigma: float = 2.0
    spawn_confidence: float = 0.30
    field: tuple[float, float] = (FIELD_LX, FIELD_LY)
    # The part of a detection's error that is COMMON to every camera looking at the
    # same target in the same cycle: ego pose, extrinsic calibration, the band model
    # itself. It does not average down with camera count and it does not average down
    # over time, so it is subtracted before fusion and re-added after, and it floors
    # the posterior. Without the floor, 75 repeats of a systematically wrong detection
    # drive sigma_pos to 0.058 m — the mechanism that turned tape lines into three
    # confident stationary "opponents".
    common_sigma_m: float = 0.25
    # Two ROBOT CENTRES cannot be closer than a bumper side (0.87-0.914 m) — squared-up
    # contact is the minimum. So same-alliance detections inside this radius are two
    # views of one target, not two targets, and fusing them is a physical statement
    # rather than a heuristic.
    fuse_radius_m: float = 0.60


@dataclass
class RobotTrack:
    track_id: int
    alliance: str
    x: np.ndarray  # (4,) [x, y, vx, vy]
    P: np.ndarray  # (4, 4)
    t: float
    t_meas: float
    n_updates: int
    P_meas: np.ndarray = field(default_factory=lambda: np.zeros((2, 2)))

    @property
    def pos(self) -> np.ndarray:
        return self.x[:2]

    @property
    def vel(self) -> np.ndarray:
        return self.x[2:]

    @property
    def age(self) -> float:
        return self.t - self.t_meas

    @property
    def sigma_pos(self) -> float:
        return float(np.sqrt(max(np.linalg.eigvalsh(self.P[:2, :2])[-1], 0.0)))

    @property
    def sigma_vel(self) -> float:
        return float(np.sqrt(max(np.linalg.eigvalsh(self.P[2:, 2:])[-1], 0.0)))


class RobotTracker:
    """Multi-target CV tracker whose uncertainty is clipped to what a robot can do.

    An unclipped CV covariance reports a 1-sigma speed above the robot's own ``vmax``
    after 1.10 s of coast and, past ~2.5 s, a position spread larger than the whole
    reachable set — larger than the field itself past 3 s. Growing uncertainty honestly
    means growing it TO the reachable set and stopping there, which is what makes a long
    coast expressible as "I do not know where this robot is" rather than as a number the
    policy will read as a position.
    """

    def __init__(self, config: TrackerConfig | None = None):
        self.cfg = config or TrackerConfig()
        self.tracks: list[RobotTrack] = []
        self._next_id = 0

    def predict(self, t: float) -> None:
        for tr in self.tracks:
            dt = t - tr.t
            if dt <= 0:
                continue
            f = np.eye(4)
            f[0, 2] = f[1, 3] = dt
            q4 = self.cfg.accel_sigma**2 * np.array(
                [[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]]
            )
            q = np.zeros((4, 4))
            for k in (0, 1):
                q[np.ix_([k, k + 2], [k, k + 2])] = q4
            tr.x = f @ tr.x
            tr.P = f @ tr.P @ f.T + q
            tr.t = t
            self._clip(tr)

    def _clip(self, tr: RobotTrack) -> None:
        age = max(tr.age, 0.0)
        v = float(np.linalg.norm(tr.vel))
        reach = min(self.cfg.vmax * age, v * age + 0.5 * self.cfg.amax * age * age)
        for k in (0, 1):
            cap = tr.P_meas[k, k] + reach * reach
            cap = min(cap, self.cfg.field[k] ** 2)
            tr.P[k, k] = min(tr.P[k, k], cap)
            tr.P[k + 2, k + 2] = min(tr.P[k + 2, k + 2], self.cfg.vmax**2)
        # Keep the off-diagonals consistent with the clipped variances.
        for i in range(4):
            for j in range(4):
                if i != j:
                    lim = math.sqrt(max(tr.P[i, i] * tr.P[j, j], 0.0))
                    tr.P[i, j] = float(np.clip(tr.P[i, j], -lim, lim))

    def update(self, dets: list[RobotDetection], t: float) -> list[RobotTrack]:
        """Predict to ``t``, fuse per target, associate one-to-one, update, spawn, prune.

        Fusion FIRST and association ONE-TO-ONE, both for the same reason: the previous
        loop folded every camera's view of one robot as an independent measurement in a
        single cycle (sigma_pos 0.250 -> 0.112 for k=5, on errors that are common-mode)
        and let two detections 0.6 m apart both claim one track, planting it at their
        midpoint. Deterministic: fused measurements are ordered by confidence.
        """
        self.predict(t)
        fused = self._fuse(dets)
        claimed: set[int] = set()
        for d in sorted(fused, key=lambda x: (-x.confidence, x.range_m)):
            tr = self._associate(d, claimed)
            if tr is None:
                if d.confidence >= self.cfg.spawn_confidence:
                    self._spawn(d, t)
                continue
            claimed.add(tr.track_id)
            self._kalman(tr, d, t)
        self.tracks = [tr for tr in self.tracks if tr.age <= self.cfg.max_coast_s]
        return self.tracks

    def _fuse(self, dets: list[RobotDetection]) -> list[RobotDetection]:
        """Collapse same-alliance detections of one target into ONE measurement.

        The independent part of each covariance (R - common) is combined by inverse-
        variance weighting; the common part is added back once. So k cameras seeing the
        same robot sharpen the cross-range axis, which really is independent between
        views, and do NOT sharpen the ego-pose and band-model error, which is not.
        """
        c2 = self.cfg.common_sigma_m**2
        groups: list[list[RobotDetection]] = []
        for d in sorted(dets, key=lambda x: -x.confidence):
            for g in groups:
                if g[0].alliance == d.alliance and float(
                    np.linalg.norm(g[0].field_xy - d.field_xy)
                ) <= self.cfg.fuse_radius_m:
                    g.append(d)
                    break
            else:
                groups.append([d])
        out: list[RobotDetection] = []
        for g in groups:
            if len(g) == 1:
                out.append(g[0])
                continue
            info = np.zeros((2, 2))
            vec = np.zeros(2)
            for d in g:
                r_ind = d.cov - c2 * np.eye(2)
                w, v = np.linalg.eigh(r_ind)
                r_ind = v @ np.diag(np.maximum(w, 1e-4)) @ v.T
                inv = np.linalg.inv(r_ind)
                info += inv
                vec += inv @ d.field_xy
            cov = np.linalg.inv(info) + c2 * np.eye(2)
            out.append(
                replace(
                    g[0],
                    field_xy=np.linalg.solve(info, vec),
                    cov=cov,
                    n_cols=sum(d.n_cols for d in g),
                    confidence=max(d.confidence for d in g),
                    visible_fraction=max(d.visible_fraction for d in g),
                )
            )
        return out

    def _associate(self, d: RobotDetection, claimed: set[int]) -> RobotTrack | None:
        best, best_m = None, self.cfg.gate_chi2
        for tr in self.tracks:
            if tr.alliance != d.alliance or tr.track_id in claimed:
                continue
            s = tr.P[:2, :2] + d.cov
            y = d.field_xy - tr.pos
            try:
                m = float(y @ np.linalg.solve(s, y))
            except np.linalg.LinAlgError:
                continue
            if m < best_m:
                best, best_m = tr, m
        return best

    def _spawn(self, d: RobotDetection, t: float) -> None:
        p = np.zeros((4, 4))
        p[:2, :2] = d.cov
        p[2, 2] = p[3, 3] = self.cfg.init_vel_sigma**2
        self.tracks.append(
            RobotTrack(
                track_id=self._next_id,
                alliance=d.alliance,
                x=np.array([d.field_xy[0], d.field_xy[1], 0.0, 0.0]),
                P=p,
                t=t,
                t_meas=t,
                n_updates=1,
                P_meas=d.cov.copy(),
            )
        )
        self._next_id += 1

    def _kalman(self, tr: RobotTrack, d: RobotDetection, t: float) -> None:
        hm = np.zeros((2, 4))
        hm[0, 0] = hm[1, 1] = 1.0
        s = hm @ tr.P @ hm.T + d.cov
        k = tr.P @ hm.T @ np.linalg.inv(s)
        tr.x = tr.x + k @ (d.field_xy - tr.pos)
        tr.P = (np.eye(4) - k @ hm) @ tr.P
        tr.P = 0.5 * (tr.P + tr.P.T)
        # Posterior floor at the systematic bias. A Kalman filter shrinks P as 1/n on
        # repeated measurements; the detector's error is not white (the along-range
        # residual carries a persistent bias), so without this a static false positive
        # becomes a confident opponent and a real robot's track claims a precision the
        # measurement chain cannot deliver.
        c2 = self.cfg.common_sigma_m**2
        w, v = np.linalg.eigh(tr.P[:2, :2])
        tr.P[:2, :2] = v @ np.diag(np.maximum(w, c2)) @ v.T
        tr.t_meas = t
        tr.t = t
        tr.n_updates += 1
        tr.P_meas = tr.P[:2, :2].copy()


# --- belief handoff ---------------------------------------------------------------------


def robot_detections_to_batch(dets: list[RobotDetection], t_capture: float, camera: int):
    """Pack into a ``belief.DetectionBatch``, covariance included as computed.

    No inflation factor is applied here. The detector's covariance already expresses
    partial occlusion in the axis it actually damages; multiplying it would be adding
    noise to a number that was measured.
    """
    from pwrdrive.belief.types import DetectionBatch, TargetKind

    if not dets:
        return DetectionBatch.empty(t_capture, camera)
    return DetectionBatch(
        t_capture=t_capture,
        camera=camera,
        pos=np.stack([d.field_xy for d in dets]),
        cov=np.stack([d.cov for d in dets]),
        kind=np.full(len(dets), int(TargetKind.ROBOT), dtype=np.int8),
    )


@dataclass(frozen=True)
class StaticBox:
    """An axis-aligned field obstacle a detection must not be reported inside."""

    cx: float
    cy: float
    hx: float
    hy: float
    height: float

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (
            abs(x - self.cx) <= self.hx + margin and abs(y - self.cy) <= self.hy + margin
        )


def field_static_boxes(field_toml: str | None = None) -> list[StaticBox]:
    """Hubs, towers, outposts, bumps and trenches as axis-aligned boxes.

    Anchored to the package, not to the cwd: the on-robot process does not run from the
    repo root, and a silently-missing field map turns the elevation gate off.
    """
    import tomllib
    from pathlib import Path

    if field_toml is None:
        root = Path(__file__).resolve().parents[2]
        field_toml = str(root / "assets" / "field" / "rebuilt_2026_v2.toml")
    with open(field_toml, "rb") as fh:
        d = tomllib.load(fh)
    boxes: list[StaticBox] = []
    for key in ("hubs", "towers", "outposts"):
        for e in d.get(key, []):
            c, hf = e["center"], e["half"]
            boxes.append(StaticBox(c[0], c[1], hf[0], hf[1], hf[2]))
    for e in d.get("bumps", []):
        c = e["center"]
        boxes.append(StaticBox(c[0], c[1], e["depth_x"] / 2.0, e["width_y"] / 2.0, e["height"]))
    for e in d.get("trenches", []):
        c = e["center"]
        boxes.append(
            StaticBox(c[0], c[1], e["depth_x"] / 2.0, e["span_y"] / 2.0, e["structure_height"])
        )
    return boxes


def reject_static(
    dets: list[RobotDetection], boxes: list[StaticBox], margin: float = 0.35
) -> list[RobotDetection]:
    """Drop detections whose centre lands inside a known field footprint.

    Only the HUB / tower / outpost footprints are exclusive — a robot can sit on a BUMP
    or in a trench, and those are exactly the cases the elevation channel exists for, so
    they are filtered on height, not on footprint.
    """
    solid = [b for b in boxes if b.height > 0.5]
    return [
        d
        for d in dets
        if not any(b.contains(d.field_xy[0], d.field_xy[1], margin) for b in solid)
    ]
