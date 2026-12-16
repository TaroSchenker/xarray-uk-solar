"""Deterministic UK solar PV tilt, azimuth, postcode, and monthly climatology functions."""

from __future__ import annotations

import re
from typing import Union

import numpy as np

from .constants import (
    AZIMUTH_CURVE_DEG,
    AZIMUTH_CURVE_FACTOR,
    ORIENTATION_TO_AZIMUTH_DEG,
    PITCH_CURVE_DEG,
    PITCH_CURVE_FACTOR,
    POSTCODE_AREA_TO_REGION,
    UK_BASE_MONTHLY_WEIGHTS,
)

Numeric = Union[float, int, np.ndarray]

_POSTCODE_PREFIX_RE = re.compile(r"^([A-Z]{1,2})")


def normalize_postcode_area(postcode: str) -> str:
    """Extract and validate a UK postcode area (e.g. 'SW1A 1AA' -> 'SW', 'EX1' -> 'EX')."""
    if not isinstance(postcode, str) or not postcode.strip():
        raise ValueError("postcode must be a non-empty string")
    cleaned = postcode.strip().upper().replace(" ", "")
    match = _POSTCODE_PREFIX_RE.match(cleaned)
    if not match:
        raise ValueError(f"Could not extract UK postcode area from {postcode!r}")
    area = match.group(1)
    if area not in POSTCODE_AREA_TO_REGION:
        # Handle single-letter postcode areas when followed by a district letter (rare)
        if len(area) == 2 and area[0] in POSTCODE_AREA_TO_REGION:
            area = area[0]
        else:
            raise KeyError(f"Unknown UK postcode area {area!r} (from {postcode!r})")
    return area


def resolve_azimuth_deg(
    azimuth_deg: Numeric | None = None,
    roof_orientation: str | None = None,
) -> Numeric:
    """Resolve either an azimuth angle (deg clockwise from North, 180=South) or compass name."""
    if azimuth_deg is not None and roof_orientation is not None:
        raise ValueError("Specify either azimuth_deg or roof_orientation, not both")
    if roof_orientation is not None:
        key = roof_orientation.strip().lower().replace("-", "").replace("_", "").replace(" ", "")
        if key not in ORIENTATION_TO_AZIMUTH_DEG:
            valid = ", ".join(sorted(ORIENTATION_TO_AZIMUTH_DEG))
            raise ValueError(f"Unknown roof_orientation {roof_orientation!r}; expected one of: {valid}")
        return ORIENTATION_TO_AZIMUTH_DEG[key]
    if azimuth_deg is None:
        return 180.0
    return azimuth_deg


def pitch_factor(tilt_deg: Numeric) -> np.ndarray | float:
    """Piecewise-linear UK roof tilt/pitch multiplier matching SolarGridCheck's curve.

    Parameters
    ----------
    tilt_deg : float or array-like
        Roof pitch in degrees from horizontal (0 = flat, 35 = optimal UK pitch, 90 = vertical).
    """
    arr = np.asarray(tilt_deg, dtype=np.float64)
    if np.any((arr < 0.0) | (arr > 90.0)) or np.any(~np.isfinite(arr)):
        raise ValueError("tilt_deg must be finite and within [0, 90] degrees")
    result = np.interp(arr, PITCH_CURVE_DEG, PITCH_CURVE_FACTOR)
    return float(result) if np.ndim(tilt_deg) == 0 else result


def azimuth_factor(azimuth_deg: Numeric) -> np.ndarray | float:
    """Piecewise-linear UK roof azimuth multiplier (0/360 = North, 90 = East, 180 = South, 270 = West).

    Exact knots match SolarGridCheck's directional factors:
    - South (180 deg): 1.00
    - South-East / South-West (135 / 225 deg): 0.95
    - East / West (90 / 270 deg): 0.81
    """
    arr = np.asarray(azimuth_deg, dtype=np.float64)
    if np.any(~np.isfinite(arr)):
        raise ValueError("azimuth_deg must be finite")
    wrapped = np.mod(arr, 360.0)
    result = np.interp(wrapped, AZIMUTH_CURVE_DEG, AZIMUTH_CURVE_FACTOR)
    return float(result) if np.ndim(azimuth_deg) == 0 else result


def monthly_weights_for_latitude(latitude_deg: Numeric) -> np.ndarray:
    """Return normalized 12-month UK solar yield weights adjusted for latitude.

    Northern UK latitudes (~57-60 deg N) experience slightly lower winter share and
    higher mid-summer daylight share than southern England (~50-51 deg N), while every
    latitude's 12 monthly weights sum strictly to 1.0.
    """
    lat = np.asarray(latitude_deg, dtype=np.float64)
    base = np.asarray(UK_BASE_MONTHLY_WEIGHTS, dtype=np.float64)
    # Seasonal cosine wave peaking in June/July (+1) and troughing in Dec/Jan (-1)
    months = np.arange(1, 13, dtype=np.float64)
    seasonal_wave = -np.cos(2.0 * np.pi * (months - 0.5) / 12.0)
    # Small bounded latitude tilt: +1.5% seasonal amplitude per degree north of 52.5 deg N
    lat_delta = np.clip((lat - 52.5) * 0.015, -0.10, 0.18)
    raw = base[None, :] * (1.0 + lat_delta[..., None] * seasonal_wave[None, :])
    raw = np.clip(raw, 0.005, None)
    normalized = raw / np.sum(raw, axis=-1, keepdims=True)
    if np.ndim(latitude_deg) == 0:
        return normalized[0]
    return normalized
