"""xarray-uk-solar: Xarray Dataset and DataArray accessor for UK solar PV grids."""

from .accessor import UkSolarDataArrayAccessor, UkSolarDatasetAccessor
from .constants import (
    CO2_KG_PER_KWH,
    DATA_AS_OF,
    ESTIMATE_DISCLAIMER,
    OGL_V3_ATTRIBUTION,
    POSTCODE_AREA_CENTROIDS,
    POSTCODE_AREA_TO_REGION,
    UK_SOLAR_REGIONS,
)
from .datasets import uk_solar_sample_dataset
from .physics import (
    azimuth_factor,
    monthly_weights_for_latitude,
    normalize_postcode_area,
    pitch_factor,
    resolve_azimuth_deg,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "CO2_KG_PER_KWH",
    "DATA_AS_OF",
    "ESTIMATE_DISCLAIMER",
    "OGL_V3_ATTRIBUTION",
    "POSTCODE_AREA_CENTROIDS",
    "POSTCODE_AREA_TO_REGION",
    "UK_SOLAR_REGIONS",
    "UkSolarDataArrayAccessor",
    "UkSolarDatasetAccessor",
    "azimuth_factor",
    "monthly_weights_for_latitude",
    "normalize_postcode_area",
    "pitch_factor",
    "resolve_azimuth_deg",
    "uk_solar_sample_dataset",
]
