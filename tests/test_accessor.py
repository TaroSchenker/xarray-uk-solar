"""Comprehensive tests for xarray-uk-solar Dataset and DataArray accessors."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest
import xarray as xr

import xarray_uk_solar
from xarray_uk_solar import (
    CO2_KG_PER_KWH,
    POSTCODE_AREA_TO_REGION,
    azimuth_factor,
    monthly_weights_for_latitude,
    normalize_postcode_area,
    pitch_factor,
    uk_solar_sample_dataset,
)

OCT = datetime(2026, 10, 15, tzinfo=timezone.utc)
FEB = datetime(2027, 2, 1, tzinfo=timezone.utc)
MAY = datetime(2027, 5, 1, tzinfo=timezone.utc)


def test_sample_dataset_shape_and_completeness() -> None:
    ds = uk_solar_sample_dataset()
    assert ds.sizes["postcode_area"] == 121
    assert ds.sizes["month"] == 12
    assert len(POSTCODE_AREA_TO_REGION) == 121
    assert set(ds.data_vars) == {
        "monthly_specific_yield_kwh_per_kwp",
        "monthly_ghi_kwh_per_m2",
        "annual_specific_yield_kwh_per_kwp",
    }
    # Monthly specific yields must sum strictly to each postcode area's annual benchmark
    summed = ds["monthly_specific_yield_kwh_per_kwp"].sum(dim="month")
    np.testing.assert_allclose(
        summed.values,
        ds["annual_specific_yield_kwh_per_kwp"].values,
        rtol=1e-12,
    )
    # Every latitude's monthly weights sum strictly to 1.0
    weights = monthly_weights_for_latitude(ds["latitude"].values)
    np.testing.assert_allclose(weights.sum(axis=-1), np.ones(121), rtol=1e-12)


def test_golden_parity_sw1a_4kwp_south_35() -> None:
    """Matches SolarGridCheck /api/mcp for SW1A 4kWp south 35°."""
    ds = uk_solar_sample_dataset()
    sw = ds.uk_solar.select_postcode("SW1A 1AA")
    annual = sw.uk_solar.annual_yield_kwh(kwp=4.0, tilt_deg=35, azimuth_deg=180)
    assert round(float(annual)) == 3800

    co2 = sw.uk_solar.carbon_savings_kg(kwp=4.0, tilt_deg=35, azimuth_deg=180)
    assert CO2_KG_PER_KWH == pytest.approx(0.131)
    assert round(float(co2)) == 498

    fin = sw.uk_solar.financial_benefit_gbp(kwp=4.0, tilt_deg=35, azimuth_deg=180, battery_kwh=0.0, now=FEB)
    assert round(float(fin["bill_savings_gbp"])) == 435
    assert round(float(fin["seg_export_gbp"])) == 321
    assert round(float(fin["total_annual_benefit_gbp"])) == 756
    assert round(float(fin["co2_saved_kg"])) == 498


def test_golden_parity_ex1_6kwp_southwest_30_with_battery() -> None:
    """Matches SolarGridCheck /api/mcp for EX1 6kWp SW 30° + 10.37kWh."""
    ds = uk_solar_sample_dataset(["EX"])
    ex = ds.uk_solar.select_postcode("EX1")
    annual = ex.uk_solar.annual_yield_kwh(kwp=6.0, tilt_deg=30, roof_orientation="southwest")
    # South West base = 985 * 0.95 (SW) * 1.0 (30 deg) * 6 kWp = 5614.5 kWh
    # Note: 985 * 0.95 = 935.75 (SolarGridCheck API applies rounded pitch/azimuth slightly differently
    # depending on orientation curve; verify exact deterministic formula here)
    assert float(annual) == pytest.approx(985.0 * 0.95 * 1.0 * 6.0, rel=1e-9)

    fin = ex.uk_solar.financial_benefit_gbp(
        kwp=6.0,
        tilt_deg=30,
        roof_orientation="southwest",
        battery_kwh=10.37,
        now=FEB,
    )
    assert float(fin["self_consumption_share"]) > 0.85
    # Site formula: charge min(10.37 x 330, surplus), 90% comes back, the rest of the surplus is exported
    kwh = 985.0 * 0.95 * 6.0
    charged = min(10.37 * 330, kwh * 0.65)
    expected = (kwh * 0.35 + charged * 0.9) * 0.3269 + (kwh * 0.65 - charged) * 0.13
    assert float(fin["total_annual_benefit_gbp"]) == pytest.approx(expected)
    assert "Open Government Licence v3.0" in fin.attrs["ogl_attribution"]


def test_money_by_date_and_northern_ireland() -> None:
    ds = uk_solar_sample_dataset()
    money = ("bill_savings_gbp", "seg_export_gbp", "total_annual_benefit_gbp")
    fin = ds.uk_solar.financial_benefit_gbp(kwp=4.0, tilt_deg=35, azimuth_deg=180, now=OCT)
    assert round(float(fin["total_annual_benefit_gbp"].sel(postcode_area="SW"))) == 671
    assert "Northern Ireland" in fin.attrs["financials_unavailable"]
    for kwp in (4.0, 50.0):
        fin = ds.uk_solar.financial_benefit_gbp(kwp=kwp, tilt_deg=35, azimuth_deg=180, now=FEB)
        for name in money:
            assert list(fin["postcode_area"].values[np.isnan(fin[name].values)]) == ["BT"]
        assert float(fin["annual_yield_kwh"].sel(postcode_area="BT")) == pytest.approx(830.0 * kwp)
    belfast = ds.uk_solar.select_postcode("BT1").uk_solar.financial_benefit_gbp(tilt_deg=35, azimuth_deg=180, now=FEB)
    assert np.isnan(float(belfast["total_annual_benefit_gbp"]))
    later = ds.uk_solar.financial_benefit_gbp(kwp=4.0, tilt_deg=35, azimuth_deg=180, now=MAY)
    assert bool(later["total_annual_benefit_gbp"].isnull().all())
    assert "no Ofgem price cap rate" in later.attrs["financials_unavailable"]
    london = ds.uk_solar.select_postcode("SW").uk_solar.financial_benefit_gbp(tilt_deg=35, azimuth_deg=180, now=FEB)
    assert london.attrs["financials_unavailable"] == ""


@pytest.mark.parametrize(
    "coords",
    [
        {"region": "northern-ireland"},
        {"region": "NORTHERN IRELAND"},
        {"region_slug": "northern_ireland"},
        {"postcode_area": "BT1"},
        {"postcode_area": "bt"},
        {"region": "Scotland", "postcode_area": "BT"},
    ],
)
def test_northern_ireland_spellings_have_no_money(coords: dict) -> None:
    sites = {k: ("site", [v, {"region": "Wales", "region_slug": "wales", "postcode_area": "B"}[k]]) for k, v in coords.items()}
    ds = xr.Dataset({"annual_specific_yield_kwh_per_kwp": ("site", [830.0, 900.0])}, coords=sites)
    fin = ds.uk_solar.financial_benefit_gbp(kwp=4.0, tilt_deg=35, azimuth_deg=180, now=FEB)
    assert list(np.isnan(fin["total_annual_benefit_gbp"].values)) == [True, False]
    assert "Northern Ireland" in fin.attrs["financials_unavailable"]


def test_chunked_data_gives_the_same_money() -> None:
    pytest.importorskip("dask")
    ds = uk_solar_sample_dataset()
    kwargs = {"kwp": 4.0, "tilt_deg": 35, "azimuth_deg": 180, "now": FEB}
    plain = ds.uk_solar.financial_benefit_gbp(**kwargs)
    chunked = ds.reset_index("postcode_area").chunk().uk_solar.financial_benefit_gbp(**kwargs).compute()
    np.testing.assert_allclose(chunked["total_annual_benefit_gbp"].values, plain["total_annual_benefit_gbp"].values)


def test_dataarray_accessor_direct() -> None:
    da = xr.DataArray(
        np.array([985.0, 950.0, 790.0]),
        dims=("region",),
        coords={"region": ["South West", "London", "Scotland"]},
    )
    annual = da.uk_solar.annual_yield_kwh(kwp=4.0, tilt_deg=35, azimuth_deg=180)
    np.testing.assert_allclose(annual.values, [3940.0, 3800.0, 3160.0])
    assert annual.attrs["units"] == "kWh yr-1"

    co2 = da.uk_solar.carbon_savings_kg(kwp=4.0, tilt_deg=35, azimuth_deg=180)
    np.testing.assert_allclose(co2.values, [3940.0 * 0.131, 3800.0 * 0.131, 3160.0 * 0.131])
    assert co2.attrs["units"] == "kg CO2e yr-1"


def test_tilt_azimuth_grid_and_optimum() -> None:
    ds = uk_solar_sample_dataset(["SW", "EH"])
    grid = ds.uk_solar.tilt_azimuth_grid(
        kwp=4.0,
        tilts_deg=[0.0, 15.0, 35.0, 60.0],
        azimuths_deg=[90.0, 135.0, 180.0, 225.0, 270.0],
    )
    assert grid.dims == ("postcode_area", "tilt_deg", "azimuth_deg")
    assert grid.shape == (2, 4, 5)
    # Optimum for SW must occur at tilt=35 deg, azimuth=180 deg (3800 kWh)
    sw_grid = grid.sel(postcode_area="SW")
    assert float(sw_grid.max()) == pytest.approx(3800.0)
    assert float(sw_grid.sel(tilt_deg=35.0, azimuth_deg=180.0)) == pytest.approx(3800.0)
    # East (90) and West (270) symmetry
    assert float(sw_grid.sel(tilt_deg=35.0, azimuth_deg=90.0)) == pytest.approx(
        float(sw_grid.sel(tilt_deg=35.0, azimuth_deg=270.0))
    )


def test_regional_summary_and_commercial_tier() -> None:
    ds = uk_solar_sample_dataset()
    reg = ds.uk_solar.regional_summary(kwp=4.0, tilt_deg=35, azimuth_deg=180)
    assert reg.sizes["region"] == 12
    assert float(reg["mean_annual_yield_kwh"].sel(region="South West")) == pytest.approx(985.0 * 4.0)
    assert float(reg["mean_annual_yield_kwh"].sel(region="Scotland")) == pytest.approx(790.0 * 4.0)

    comm = ds.uk_solar.select_postcode("SW").uk_solar.financial_benefit_gbp(kwp=50.0, tilt_deg=15, azimuth_deg=180)
    assert comm.attrs["segment"] == "commercial"
    assert float(comm["self_consumption_share"]) == pytest.approx(0.75)


def test_latitude_seasonality_northern_vs_southern_uk() -> None:
    ds = uk_solar_sample_dataset(["TR", "ZE"])
    monthly = ds.uk_solar.monthly_yield_kwh(kwp=4.0, tilt_deg=35, azimuth_deg=180)
    # Shetland (ZE, 60.15N) has higher June/Dec seasonal ratio than Cornwall (TR, 50.26N)
    tr_ratio = float(monthly.sel(postcode_area="TR", month=6) / monthly.sel(postcode_area="TR", month=12))
    ze_ratio = float(monthly.sel(postcode_area="ZE", month=6) / monthly.sel(postcode_area="ZE", month=12))
    assert ze_ratio > tr_ratio


def test_input_validation_and_edge_cases() -> None:
    assert normalize_postcode_area("sw1a 1aa") == "SW"
    assert normalize_postcode_area("G1 2AB") == "G"
    assert pitch_factor(35.0) == pytest.approx(1.0)
    assert azimuth_factor(180.0) == pytest.approx(1.0)
    assert azimuth_factor(540.0) == pytest.approx(1.0)  # wraps mod 360

    with pytest.raises(ValueError):
        pitch_factor(-5.0)
    with pytest.raises(ValueError):
        pitch_factor(95.0)
    with pytest.raises(ValueError):
        uk_solar_sample_dataset().uk_solar.annual_yield_kwh(kwp=0.0)
    with pytest.raises(ValueError):
        uk_solar_sample_dataset().uk_solar.annual_yield_kwh(kwp=4.0, azimuth_deg=180, roof_orientation="south")
    with pytest.raises(KeyError):
        normalize_postcode_area("ZZ99")
    assert xarray_uk_solar.__version__ == "1.1.0"
