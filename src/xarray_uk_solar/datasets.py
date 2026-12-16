"""Bundled zero-network UK postcode-area x month climatological solar Dataset builder."""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import xarray as xr

from .constants import (
    CO2_KG_PER_KWH,
    DATA_AS_OF,
    ESTIMATE_DISCLAIMER,
    MONTH_NAMES,
    OGL_V3_ATTRIBUTION,
    POSTCODE_AREA_CENTROIDS,
    POSTCODE_AREA_TO_REGION,
    REGION_BY_NAME,
    UK_EFFECTIVE_PR,
    YIELD_SOURCE_LABEL,
)
from .physics import monthly_weights_for_latitude, normalize_postcode_area


def uk_solar_sample_dataset(
    postcode_areas: Optional[Iterable[str]] = None,
) -> xr.Dataset:
    """Build a compact offline UK postcode-area x month solar irradiance & yield Dataset.

    Parameters
    ----------
    postcode_areas : iterable of str, optional
        Optional subset of UK postcode areas (e.g. ``["SW", "EX", "EH"]``). Defaults to
        all 121 UK geographic postcode areas.

    Returns
    -------
    xr.Dataset
        Dataset with dimensions ``(postcode_area, month)`` containing:
        - ``monthly_specific_yield_kwh_per_kwp``: conservative optimal-roof monthly
          specific yield (kWh/kWp/month) summing exactly to the SolarGridCheck regional
          annual benchmark yield (790–985 kWh/kWp/yr).
        - ``monthly_ghi_kwh_per_m2``: indicative monthly global horizontal irradiance
          (kWh/m^2/month) consistent with a UK effective performance ratio of 0.80.
        - ``annual_specific_yield_kwh_per_kwp``: annual optimal-roof specific yield
          (kWh/kWp/yr) by postcode area.
    """
    if postcode_areas is None:
        areas = sorted(POSTCODE_AREA_TO_REGION.keys())
    else:
        areas = [normalize_postcode_area(p) for p in postcode_areas]
        # Preserve order while removing duplicates
        areas = list(dict.fromkeys(areas))
        if not areas:
            raise ValueError("postcode_areas must not be empty")

    regions = [POSTCODE_AREA_TO_REGION[a] for a in areas]
    region_slugs = [REGION_BY_NAME[r].slug for r in regions]
    annual_yields = np.array([REGION_BY_NAME[r].base_yield_kwh_per_kwp for r in regions], dtype=np.float64)
    lons = np.array([POSTCODE_AREA_CENTROIDS[a][0] for a in areas], dtype=np.float64)
    lats = np.array([POSTCODE_AREA_CENTROIDS[a][1] for a in areas], dtype=np.float64)

    weights = monthly_weights_for_latitude(lats)  # shape (N, 12)
    monthly_yield = annual_yields[:, None] * weights
    monthly_ghi = monthly_yield / UK_EFFECTIVE_PR

    months = np.arange(1, 13, dtype=np.int32)

    ds = xr.Dataset(
        data_vars={
            "monthly_specific_yield_kwh_per_kwp": xr.DataArray(
                monthly_yield,
                dims=("postcode_area", "month"),
                attrs={
                    "units": "kWh kWp-1 month-1",
                    "long_name": "Monthly conservative UK solar PV specific yield (south, 35 deg tilt)",
                    "standard_name": "photovoltaic_specific_yield",
                },
            ),
            "monthly_ghi_kwh_per_m2": xr.DataArray(
                monthly_ghi,
                dims=("postcode_area", "month"),
                attrs={
                    "units": "kWh m-2 month-1",
                    "long_name": "Indicative monthly global horizontal irradiance",
                    "standard_name": "surface_downwelling_shortwave_energy_in_air",
                    "effective_performance_ratio": UK_EFFECTIVE_PR,
                },
            ),
            "annual_specific_yield_kwh_per_kwp": xr.DataArray(
                annual_yields,
                dims=("postcode_area",),
                attrs={
                    "units": "kWh kWp-1 yr-1",
                    "long_name": "Annual conservative UK solar PV specific yield (south, 35 deg tilt)",
                },
            ),
        },
        coords={
            "postcode_area": ("postcode_area", areas, {"long_name": "UK postcode area"}),
            "month": ("month", months, {"long_name": "Calendar month (1=Jan .. 12=Dec)"}),
            "month_name": ("month", list(MONTH_NAMES), {"long_name": "Calendar month label"}),
            "region": ("postcode_area", regions, {"long_name": "UK region name"}),
            "region_slug": ("postcode_area", region_slugs, {"long_name": "SolarGridCheck UK region slug"}),
            "latitude": (
                "postcode_area",
                lats,
                {"units": "degrees_north", "standard_name": "latitude", "note": "Representative area centroid"},
            ),
            "longitude": (
                "postcode_area",
                lons,
                {"units": "degrees_east", "standard_name": "longitude", "note": "Representative area centroid"},
            ),
        },
        attrs={
            "title": "UK Postcode-Area Climatological Solar PV Specific Yield Grid",
            "source": YIELD_SOURCE_LABEL,
            "homepage": "https://solargridcheck.co.uk/developers",
            "co2_kg_per_kwh": CO2_KG_PER_KWH,
            "ogl_attribution": OGL_V3_ATTRIBUTION,
            "data_as_of_regional_yields": DATA_AS_OF["regionalYields"],
            "data_as_of_carbon_factor": DATA_AS_OF["carbonFactor"],
            "disclaimer": ESTIMATE_DISCLAIMER,
        },
    )
    return ds
