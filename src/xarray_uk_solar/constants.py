"""Verified first-party UK solar PV benchmark constants and UK OGL v3.0 factors.

Mirrors SolarGridCheck's conservative UK regional benchmark model
(https://solargridcheck.co.uk/developers). Contains zero Distribution Network
Operator (DNO) substation datasets and zero Ordnance Survey PAF address records.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

YIELD_SOURCE_LABEL: str = (
    "SolarGridCheck conservative UK regional benchmark yields "
    "(approx. 6-10% below PVGIS 5.3 city values)"
)

ESTIMATE_DISCLAIMER: str = (
    "Indicative estimate only, not a formal quote, live grid capacity check, "
    "connection offer, valuation, or financial, tax, or legal advice. Battery "
    "savings are indicative and do not model seasonal summer surplus curtailment."
)

OGL_V3_ATTRIBUTION: str = (
    "Contains public sector information licensed under the Open Government Licence v3.0. "
    "Source: Department for Energy Security and Net Zero (DESNZ), UK Government GHG "
    "Conversion Factors for Company Reporting 2026 (0.131 kg CO2e/kWh, published June 2026)."
)

DATA_AS_OF: Dict[str, str] = {
    "importTariff": "Ofgem price cap Oct-Dec 2026: 26.32p/kWh, 0% VAT (valid to 31 Dec 2026)",
    "segExport": "SEG export 12p/kWh typical: March 2026",
    "commercialImport": "Commercial retail benchmark 25p/kWh",
    "commercialExport": "Commercial export benchmark 5p/kWh",
    "carbonFactor": "DESNZ GHG conversion factors 2026: 0.131 kg CO2e/kWh (published June 2026, UK OGL v3.0)",
    "regionalYields": "SolarGridCheck regional benchmark yields, compared with PVGIS 5.3 on 11 December 2026",
}

# DESNZ 2026 UK grid electricity factor (kg CO2e per kWh, UK OGL v3.0)
CO2_KG_PER_KWH: float = 0.131

# Domestic (< 15 kWp) & commercial (>= 15 kWp) tariff and self-consumption assumptions
DOMESTIC_IMPORT_RATE_GBP: float = 0.2632
DOMESTIC_EXPORT_RATE_GBP: float = 0.12
DOMESTIC_SELF_USE_SHARE: float = 0.35
DOMESTIC_COST_PER_KWP_LOW_GBP: float = 1250.0
DOMESTIC_COST_PER_KWP_HIGH_GBP: float = 1650.0

COMMERCIAL_THRESHOLD_KWP: float = 15.0
COMMERCIAL_IMPORT_RATE_GBP: float = 0.25
COMMERCIAL_EXPORT_RATE_GBP: float = 0.05
COMMERCIAL_SELF_USE_SHARE: float = 0.75
COMMERCIAL_COST_PER_KWP_LOW_GBP: float = 850.0
COMMERCIAL_COST_PER_KWP_HIGH_GBP: float = 1100.0

# Home battery throughput model (matches SolarGridCheck /api/mcp v1.0.1)
BATTERY_ROUND_TRIP_EFFICIENCY: float = 0.90
BATTERY_EFFECTIVE_CYCLES_PER_YEAR: float = 330.0

# Typical UK performance ratio used to derive indicative horizontal irradiance from
# conservative specific yield (annual GHI kWh/m^2 ~= specific_yield / UK_EFFECTIVE_PR)
UK_EFFECTIVE_PR: float = 0.80

# Exact roof tilt/pitch interpolation knots (degrees -> multiplier)
PITCH_CURVE_DEG: Tuple[float, ...] = (
    0.0, 10.0, 20.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0, 75.0, 90.0
)
PITCH_CURVE_FACTOR: Tuple[float, ...] = (
    0.86, 0.92, 0.97, 1.00, 1.00, 1.00, 0.99, 0.97, 0.93, 0.82, 0.68
)

# Exact roof azimuth interpolation knots (degrees clockwise from North: 180 = due South)
# Matches SolarGridCheck knots at E (90)=0.81, SE (135)=0.95, S (180)=1.00, SW (225)=0.95, W (270)=0.81
AZIMUTH_CURVE_DEG: Tuple[float, ...] = (
    0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0, 360.0
)
AZIMUTH_CURVE_FACTOR: Tuple[float, ...] = (
    0.55, 0.66, 0.81, 0.95, 1.00, 0.95, 0.81, 0.66, 0.55
)

ORIENTATION_TO_AZIMUTH_DEG: Dict[str, float] = {
    "north": 0.0,
    "n": 0.0,
    "northeast": 45.0,
    "ne": 45.0,
    "east": 90.0,
    "e": 90.0,
    "southeast": 135.0,
    "se": 135.0,
    "south": 180.0,
    "s": 180.0,
    "southwest": 225.0,
    "sw": 225.0,
    "west": 270.0,
    "w": 270.0,
    "northwest": 315.0,
    "nw": 315.0,
}

# Canonical UK monthly solar generation fractions (reference latitude 52.5 deg N; sum = 1.0)
UK_BASE_MONTHLY_WEIGHTS: Tuple[float, ...] = (
    0.024,  # Jan
    0.043,  # Feb
    0.078,  # Mar
    0.111,  # Apr
    0.139,  # May
    0.145,  # Jun
    0.141,  # Jul
    0.123,  # Aug
    0.091,  # Sep
    0.056,  # Oct
    0.029,  # Nov
    0.020,  # Dec
)

MONTH_NAMES: Tuple[str, ...] = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)


@dataclass(frozen=True)
class UkSolarRegion:
    slug: str
    name: str
    base_yield_kwh_per_kwp: float
    centroid_lon: float
    centroid_lat: float


UK_SOLAR_REGIONS: Tuple[UkSolarRegion, ...] = (
    UkSolarRegion("south-west", "South West", 985.0, -3.53, 50.72),
    UkSolarRegion("south-east", "South East", 965.0, -0.78, 51.24),
    UkSolarRegion("london", "London", 950.0, -0.13, 51.51),
    UkSolarRegion("east-of-england", "East of England", 940.0, 0.47, 52.24),
    UkSolarRegion("wales", "Wales", 905.0, -3.77, 52.13),
    UkSolarRegion("west-midlands", "West Midlands", 900.0, -2.04, 52.48),
    UkSolarRegion("east-midlands", "East Midlands", 900.0, -1.15, 52.83),
    UkSolarRegion("yorkshire", "Yorkshire", 865.0, -1.35, 53.80),
    UkSolarRegion("north-west", "North West", 850.0, -2.60, 53.76),
    UkSolarRegion("north-east", "North East", 845.0, -1.61, 54.97),
    UkSolarRegion("northern-ireland", "Northern Ireland", 830.0, -6.49, 54.60),
    UkSolarRegion("scotland", "Scotland", 790.0, -4.20, 56.49),
)

REGION_BY_NAME: Dict[str, UkSolarRegion] = {r.name: r for r in UK_SOLAR_REGIONS}
REGION_BY_SLUG: Dict[str, UkSolarRegion] = {r.slug: r for r in UK_SOLAR_REGIONS}

# All 121 UK geographic postcode areas -> canonical region name
POSTCODE_AREA_TO_REGION: Dict[str, str] = {
    "AB": "Scotland", "DD": "Scotland", "DG": "Scotland", "EH": "Scotland", "FK": "Scotland",
    "G": "Scotland", "HS": "Scotland", "IV": "Scotland", "KA": "Scotland", "KW": "Scotland",
    "KY": "Scotland", "ML": "Scotland", "PA": "Scotland", "PH": "Scotland", "TD": "Scotland",
    "ZE": "Scotland",
    "BT": "Northern Ireland",
    "CF": "Wales", "LD": "Wales", "LL": "Wales", "NP": "Wales", "SA": "Wales",
    "DH": "North East", "DL": "North East", "NE": "North East", "SR": "North East", "TS": "North East",
    "BB": "North West", "BL": "North West", "CA": "North West", "CH": "North West", "CW": "North West",
    "FY": "North West", "L": "North West", "LA": "North West", "M": "North West", "OL": "North West",
    "PR": "North West", "SK": "North West", "WA": "North West", "WN": "North West",
    "BD": "Yorkshire", "DN": "Yorkshire", "HD": "Yorkshire", "HG": "Yorkshire", "HU": "Yorkshire",
    "HX": "Yorkshire", "LS": "Yorkshire", "S": "Yorkshire", "WF": "Yorkshire", "YO": "Yorkshire",
    "DE": "East Midlands", "LE": "East Midlands", "LN": "East Midlands", "NG": "East Midlands",
    "NN": "East Midlands",
    "B": "West Midlands", "CV": "West Midlands", "DY": "West Midlands", "HR": "West Midlands",
    "ST": "West Midlands", "SY": "West Midlands", "TF": "West Midlands", "WR": "West Midlands",
    "WS": "West Midlands", "WV": "West Midlands",
    "AL": "East of England", "CB": "East of England", "CM": "East of England", "CO": "East of England",
    "HP": "East of England", "IP": "East of England", "LU": "East of England", "NR": "East of England",
    "PE": "East of England", "SG": "East of England", "SS": "East of England", "WD": "East of England",
    "BR": "London", "CR": "London", "E": "London", "EC": "London", "EN": "London", "HA": "London",
    "IG": "London", "N": "London", "NW": "London", "RM": "London", "SE": "London", "SM": "London",
    "SW": "London", "TW": "London", "UB": "London", "W": "London", "WC": "London",
    "BN": "South East", "CT": "South East", "DA": "South East", "GU": "South East", "KT": "South East",
    "ME": "South East", "MK": "South East", "OX": "South East", "PO": "South East", "RG": "South East",
    "RH": "South East", "SL": "South East", "SO": "South East", "TN": "South East",
    "BA": "South West", "BH": "South West", "BS": "South West", "DT": "South West", "EX": "South West",
    "GL": "South West", "PL": "South West", "SN": "South West", "SP": "South West", "TA": "South West",
    "TQ": "South West", "TR": "South West",
}

# Approximate representative WGS84 (lon, lat) centroids for all 121 UK postcode areas.
# Area-level reference coordinates only; zero OS PAF address records.
POSTCODE_AREA_CENTROIDS: Dict[str, Tuple[float, float]] = {
    "AB": (-2.10, 57.15), "DD": (-2.97, 56.46), "DG": (-3.61, 55.07), "EH": (-3.19, 55.95),
    "FK": (-3.78, 56.00), "G": (-4.25, 55.86), "HS": (-6.39, 58.21), "IV": (-4.22, 57.48),
    "KA": (-4.63, 55.46), "KW": (-3.09, 58.44), "KY": (-3.16, 56.11), "ML": (-3.99, 55.79),
    "PA": (-4.42, 55.84), "PH": (-3.43, 56.40), "TD": (-2.79, 55.62), "ZE": (-1.15, 60.15),
    "BT": (-5.93, 54.60),
    "CF": (-3.18, 51.48), "LD": (-3.38, 52.24), "LL": (-3.83, 53.22), "NP": (-3.00, 51.59),
    "SA": (-3.94, 51.62),
    "DH": (-1.58, 54.78), "DL": (-1.55, 54.52), "NE": (-1.62, 54.98), "SR": (-1.38, 54.91),
    "TS": (-1.23, 54.57),
    "BB": (-2.48, 53.75), "BL": (-2.43, 53.58), "CA": (-2.94, 54.89), "CH": (-2.89, 53.19),
    "CW": (-2.44, 53.10), "FY": (-3.05, 53.82), "L": (-2.99, 53.41), "LA": (-2.80, 54.05),
    "M": (-2.24, 53.48), "OL": (-2.11, 53.54), "PR": (-2.70, 53.76), "SK": (-2.16, 53.41),
    "WA": (-2.59, 53.39), "WN": (-2.63, 53.55),
    "BD": (-1.75, 53.79), "DN": (-1.13, 53.52), "HD": (-1.78, 53.65), "HG": (-1.54, 53.99),
    "HU": (-0.34, 53.74), "HX": (-1.86, 53.72), "LS": (-1.55, 53.80), "S": (-1.47, 53.38),
    "WF": (-1.50, 53.68), "YO": (-1.08, 53.96),
    "DE": (-1.47, 52.92), "LE": (-1.13, 52.64), "LN": (-0.54, 53.23), "NG": (-1.15, 52.95),
    "NN": (-0.89, 52.24),
    "B": (-1.90, 52.49), "CV": (-1.51, 52.41), "DY": (-2.08, 52.51), "HR": (-2.72, 52.06),
    "ST": (-2.18, 53.00), "SY": (-2.75, 52.71), "TF": (-2.45, 52.68), "WR": (-2.22, 52.19),
    "WS": (-1.98, 52.59), "WV": (-2.13, 52.59),
    "AL": (-0.34, 51.75), "CB": (0.12, 52.21), "CM": (0.47, 51.74), "CO": (0.90, 51.89),
    "HP": (-0.47, 51.75), "IP": (1.15, 52.06), "LU": (-0.42, 51.88), "NR": (1.30, 52.63),
    "PE": (-0.24, 52.57), "SG": (-0.20, 51.90), "SS": (0.71, 51.54), "WD": (-0.40, 51.66),
    "BR": (0.01, 51.40), "CR": (-0.10, 51.37), "E": (-0.02, 51.54), "EC": (-0.09, 51.52),
    "EN": (-0.08, 51.65), "HA": (-0.34, 51.58), "IG": (0.08, 51.56), "N": (-0.11, 51.57),
    "NW": (-0.19, 51.55), "RM": (0.18, 51.58), "SE": (-0.05, 51.47), "SM": (-0.19, 51.36),
    "SW": (-0.17, 51.47), "TW": (-0.34, 51.45), "UB": (-0.42, 51.52), "W": (-0.22, 51.51),
    "WC": (-0.12, 51.52),
    "BN": (-0.14, 50.83), "CT": (1.08, 51.28), "DA": (0.21, 51.44), "GU": (-0.57, 51.24),
    "KT": (-0.30, 51.41), "ME": (0.52, 51.38), "MK": (-0.76, 52.04), "OX": (-1.26, 51.75),
    "PO": (-1.09, 50.82), "RG": (-0.97, 51.45), "RH": (-0.20, 51.23), "SL": (-0.60, 51.51),
    "SO": (-1.40, 50.91), "TN": (0.26, 51.13),
    "BA": (-2.36, 51.38), "BH": (-1.88, 50.72), "BS": (-2.59, 51.45), "DT": (-2.44, 50.71),
    "EX": (-3.53, 50.72), "GL": (-2.24, 51.86), "PL": (-4.14, 50.38), "SN": (-1.78, 51.56),
    "SP": (-1.79, 51.07), "TA": (-3.10, 51.01), "TQ": (-3.53, 50.46), "TR": (-5.05, 50.26),
}
