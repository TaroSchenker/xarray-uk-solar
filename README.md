# xarray-uk-solar

Pure-Python [Xarray](https://docs.xarray.dev/) `Dataset` and `DataArray` accessor (`.uk_solar`) for UK postcode-area × month × roof tilt/azimuth solar irradiance, photovoltaic yield, financial benefit, and DESNZ 2026 carbon-savings calculations.

Maintained by [SolarGridCheck](https://solargridcheck.co.uk/developers) ([solargridcheck.co.uk](https://solargridcheck.co.uk/)).

## Features

- Registers idiomatic `@xr.register_dataset_accessor("uk_solar")` and `@xr.register_dataarray_accessor("uk_solar")` extensions on import.
- Bundles `uk_solar_sample_dataset()` — an offline, zero-network UK climatological `xr.Dataset` covering all **121 UK geographic postcode areas × 12 calendar months** across all **12 UK regions** (`790–985 kWh/kWp/yr`).
- Vectorised roof pitch (`0°–90°`) and azimuth (`0°–360°` or compass names `south`, `southeast`, `southwest`, `east`, `west`) response curves with multi-dimensional sensitivity sweeps (`tilt_azimuth_grid`).
- UK grid carbon savings using the **DESNZ 2026** conversion factor (`0.131 kg CO2e/kWh`, UK Open Government Licence v3.0).
- Domestic (`< 15 kWp`) and commercial (`>= 15 kWp`) bill-savings and Smart Export Guarantee (SEG) benefit breakdowns aligned with SolarGridCheck's reference model.

## Installation

```bash
pip install xarray-uk-solar
```

Or install directly from source:

```bash
pip install .
```

## Quick Start

```python
import xarray_uk_solar

# Build the bundled 121 postcode-area x 12-month UK solar grid (zero network calls)
ds = xarray_uk_solar.uk_solar_sample_dataset()

# 1. Annual yield (kWh) across all 121 UK postcode areas for a 4 kWp South 35° roof
annual = ds.uk_solar.annual_yield_kwh(kwp=4.0, tilt_deg=35, azimuth_deg=180)
print("London (SW) annual yield:", round(float(annual.sel(postcode_area="SW")), 1), "kWh")

# 2. Monthly generation profile for a specific UK postcode
exeter = ds.uk_solar.select_postcode("EX1 1AA")
monthly = exeter.uk_solar.monthly_yield_kwh(kwp=6.0, tilt_deg=30, roof_orientation="southwest")
print("Exeter (EX) June yield:", round(float(monthly.sel(month=6)), 1), "kWh")

# 3. DESNZ 2026 carbon savings (0.131 kg CO2e/kWh, UK OGL v3.0)
co2_kg = ds.uk_solar.carbon_savings_kg(kwp=4.0, tilt_deg=35, azimuth_deg=180)
print("London (SW) annual CO2e saved:", round(float(co2_kg.sel(postcode_area="SW"))), "kg")

# 4. Domestic bill savings + SEG export + battery uplift
finance = ds.uk_solar.financial_benefit_gbp(
    kwp=6.0,
    tilt_deg=30,
    roof_orientation="southwest",
    battery_kwh=10.37,
)
print("Exeter total annual benefit: £", round(float(finance["total_annual_benefit_gbp"].sel(postcode_area="EX"))))

# 5. Multi-dimensional roof tilt x azimuth sensitivity sweep
sweep = ds.uk_solar.select_postcode("SW1A").uk_solar.tilt_azimuth_grid(
    kwp=4.0,
    tilts_deg=[0, 15, 30, 35, 45, 60],
    azimuths_deg=[90, 135, 180, 225, 270],
)
print(sweep)
```

### Using `.uk_solar` on Your Own `xr.DataArray`

Any `xr.DataArray` of specific solar yield (`kWh/kWp`, monthly with a `month` dimension or annual without one) supports the `.uk_solar` accessor directly:

```python
import numpy as np
import xarray as xr
import xarray_uk_solar  # registers the accessor

custom_grid = xr.DataArray(
    np.array([985.0, 950.0, 790.0]),
    dims=("site",),
    coords={"site": ["Exeter", "London", "Edinburgh"]},
    attrs={"units": "kWh kWp-1 yr-1"},
)
print(custom_grid.uk_solar.annual_yield_kwh(kwp=4.0, tilt_deg=35, azimuth_deg=180))
print(custom_grid.uk_solar.carbon_savings_kg(kwp=4.0, tilt_deg=35, azimuth_deg=180))
```

## Methodology, `dataAsOf` & Licences

- **Regional yields:** SolarGridCheck conservative UK regional benchmark yields (approx. 6–10% below PVGIS 5.3 city values), compared with PVGIS 5.3 on 11 December 2026.
- **Import tariff:** the Ofgem price cap for the date, Great Britain Direct Debit average, 0% VAT (Oct–Dec 2026 `26.32p/kWh`, Jan–Mar 2027 `32.69p/kWh`; from 1 April 2027 this version gives no domestic money figures until a release adds the next period). Pass `now=` to `financial_benefit_gbp` to price at another date. Commercial import `25p/kWh` is SolarGridCheck's own assumption.
- **Export tariff:** Ofgem's average SEG payment (`13p/kWh`: 13.2p for solar up to 4 kW, April 2025 to March 2026, calculated from the SEG annual report and rounded down). Commercial export `5p/kWh` is SolarGridCheck's own assumption.
- **Northern Ireland:** money variables are `NaN` where the `region`, `region_slug` or `postcode_area` coordinate says Northern Ireland, because the price cap and the SEG cover Great Britain. Yield and CO2e stay. Data without such a coordinate is taken to be in Great Britain.
- **Carbon factor:** DESNZ UK Government GHG Conversion Factors 2026 (`0.131 kg CO2e/kWh`, published June 2026).
- **Data scope:** Representative WGS84 area centroids and regional benchmarks only. Contains **zero** Ordnance Survey PAF address records and **zero** DNO substation datasets.
- **Code licence:** MIT (`LICENSE`).
- **Open Government attribution:** *Contains public sector information licensed under the Open Government Licence v3.0* (see `NOTICE`). Contains Ofgem information © Crown copyright, licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).

## Disclaimer

Indicative estimate only, not a formal quote, live grid capacity check, connection offer, valuation, or financial, tax, or legal advice. Battery savings are indicative and do not model seasonal summer surplus curtailment (in summer a battery fills early and the rest is still exported). SolarGridCheck ([solargridcheck.co.uk](https://solargridcheck.co.uk/)) provides an independent online preliminary screen and reference data — it is not a solar developer, installer, land agent, or regulated adviser.
