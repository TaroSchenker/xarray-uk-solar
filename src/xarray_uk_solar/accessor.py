"""Xarray Dataset and DataArray accessors (`.uk_solar`) for UK solar PV analysis."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import xarray as xr

from .constants import (
    BATTERY_EFFECTIVE_CYCLES_PER_YEAR,
    BATTERY_ROUND_TRIP_EFFICIENCY,
    CO2_KG_PER_KWH,
    COMMERCIAL_EXPORT_RATE_GBP,
    COMMERCIAL_IMPORT_RATE_GBP,
    COMMERCIAL_SELF_USE_SHARE,
    COMMERCIAL_THRESHOLD_KWP,
    DATA_AS_OF,
    DOMESTIC_EXPORT_RATE_GBP,
    DOMESTIC_IMPORT_RATE_GBP,
    DOMESTIC_SELF_USE_SHARE,
    ESTIMATE_DISCLAIMER,
    OGL_V3_ATTRIBUTION,
)
from .physics import (
    azimuth_factor,
    normalize_postcode_area,
    pitch_factor,
    resolve_azimuth_deg,
)


def _validate_positive(name: str, value: float, allow_zero: bool = False) -> float:
    val = float(value)
    if not np.isfinite(val):
        raise ValueError(f"{name} must be finite")
    if allow_zero:
        if val < 0.0:
            raise ValueError(f"{name} must be >= 0")
    else:
        if val <= 0.0:
            raise ValueError(f"{name} must be > 0")
    return val


def _validate_system_loss(system_loss: float) -> float:
    loss = float(system_loss)
    if not np.isfinite(loss) or loss < 0.0 or loss >= 1.0:
        raise ValueError("system_loss must be in [0.0, 1.0)")
    return loss


def _compute_geometry_multiplier(
    tilt_deg: float,
    azimuth_deg: Optional[float],
    roof_orientation: Optional[str],
    system_loss: float,
) -> tuple[float, float]:
    resolved_az = float(resolve_azimuth_deg(azimuth_deg=azimuth_deg, roof_orientation=roof_orientation))
    pf = float(pitch_factor(tilt_deg))
    af = float(azimuth_factor(resolved_az))
    loss_mult = 1.0 - _validate_system_loss(system_loss)
    return pf * af * loss_mult, resolved_az


def _financial_benefit_from_annual(
    annual_kwh: xr.DataArray,
    kwp: float,
    battery_kwh: float = 0.0,
    co2_kg_per_kwh: float = CO2_KG_PER_KWH,
) -> xr.Dataset:
    kwp_val = _validate_positive("kwp", kwp)
    bat_val = _validate_positive("battery_kwh", battery_kwh, allow_zero=True)
    co2_val = _validate_positive("co2_kg_per_kwh", co2_kg_per_kwh, allow_zero=True)

    is_commercial = kwp_val >= COMMERCIAL_THRESHOLD_KWP
    import_rate = COMMERCIAL_IMPORT_RATE_GBP if is_commercial else DOMESTIC_IMPORT_RATE_GBP
    export_rate = COMMERCIAL_EXPORT_RATE_GBP if is_commercial else DOMESTIC_EXPORT_RATE_GBP
    base_self_use = COMMERCIAL_SELF_USE_SHARE if is_commercial else DOMESTIC_SELF_USE_SHARE

    if bat_val > 0.0 and not is_commercial:
        # Matches SolarGridCheck /api/mcp v1.0.1 battery self-consumption uplift
        usable_throughput = bat_val * BATTERY_ROUND_TRIP_EFFICIENCY * BATTERY_EFFECTIVE_CYCLES_PER_YEAR
        base_self_kwh = annual_kwh * base_self_use
        surplus_kwh = xr.where(annual_kwh > base_self_kwh, annual_kwh - base_self_kwh, 0.0)
        battery_shifted = xr.where(surplus_kwh < usable_throughput, surplus_kwh, usable_throughput)
        self_consumed_kwh = base_self_kwh + battery_shifted
        self_share = xr.where(annual_kwh > 0.0, self_consumed_kwh / annual_kwh, base_self_use)
    else:
        self_share = xr.full_like(annual_kwh, base_self_use, dtype=np.float64)
        self_consumed_kwh = annual_kwh * self_share

    exported_kwh = annual_kwh - self_consumed_kwh
    bill_savings = self_consumed_kwh * import_rate
    seg_export = exported_kwh * export_rate
    total_benefit = bill_savings + seg_export
    co2_saved = annual_kwh * co2_val

    return xr.Dataset(
        data_vars={
            "annual_yield_kwh": annual_kwh.assign_attrs(
                units="kWh yr-1",
                long_name="Estimated annual solar PV generation",
            ),
            "self_consumption_share": self_share.assign_attrs(
                units="1",
                long_name="Estimated share of generation self-consumed on site",
            ),
            "bill_savings_gbp": bill_savings.assign_attrs(
                units="GBP yr-1",
                long_name="Estimated annual import bill reduction",
                import_tariff_gbp_per_kwh=import_rate,
            ),
            "seg_export_gbp": seg_export.assign_attrs(
                units="GBP yr-1",
                long_name="Estimated annual SEG / export tariff income",
                export_tariff_gbp_per_kwh=export_rate,
            ),
            "total_annual_benefit_gbp": total_benefit.assign_attrs(
                units="GBP yr-1",
                long_name="Estimated combined annual bill savings and export income",
            ),
            "co2_saved_kg": co2_saved.assign_attrs(
                units="kg CO2e yr-1",
                long_name="Estimated annual UK grid carbon savings (DESNZ 2026)",
                co2_kg_per_kwh=co2_val,
            ),
        },
        attrs={
            "segment": "commercial" if is_commercial else "domestic",
            "system_kwp": kwp_val,
            "battery_kwh": bat_val,
            "data_as_of_import": DATA_AS_OF["commercialImport" if is_commercial else "importTariff"],
            "data_as_of_export": DATA_AS_OF["commercialExport" if is_commercial else "segExport"],
            "data_as_of_carbon": DATA_AS_OF["carbonFactor"],
            "ogl_attribution": OGL_V3_ATTRIBUTION,
            "disclaimer": ESTIMATE_DISCLAIMER,
        },
    )


@xr.register_dataarray_accessor("uk_solar")
class UkSolarDataArrayAccessor:
    """Xarray DataArray accessor (`.uk_solar`) for UK solar yield and carbon calculations.

    Expects a DataArray of specific solar PV yield in ``kWh/kWp`` (either monthly with a
    ``month`` dimension, or annual without a ``month`` dimension).
    """

    def __init__(self, xarray_obj: xr.DataArray) -> None:
        self._obj = xarray_obj

    def monthly_yield_kwh(
        self,
        kwp: float = 4.0,
        tilt_deg: float = 35.0,
        azimuth_deg: Optional[float] = None,
        roof_orientation: Optional[str] = None,
        system_loss: float = 0.0,
    ) -> xr.DataArray:
        """Compute monthly PV electricity generation in kWh."""
        kwp_val = _validate_positive("kwp", kwp)
        mult, resolved_az = _compute_geometry_multiplier(
            tilt_deg=tilt_deg,
            azimuth_deg=azimuth_deg,
            roof_orientation=roof_orientation,
            system_loss=system_loss,
        )
        out = self._obj * (kwp_val * mult)
        out.name = "monthly_yield_kwh"
        out.attrs = {
            **self._obj.attrs,
            "units": "kWh month-1",
            "long_name": "Estimated monthly UK solar PV generation",
            "system_kwp": kwp_val,
            "tilt_deg": float(tilt_deg),
            "azimuth_deg": resolved_az,
            "system_loss": float(system_loss),
            "disclaimer": ESTIMATE_DISCLAIMER,
        }
        return out

    def annual_yield_kwh(
        self,
        kwp: float = 4.0,
        tilt_deg: float = 35.0,
        azimuth_deg: Optional[float] = None,
        roof_orientation: Optional[str] = None,
        system_loss: float = 0.0,
        month_dim: str = "month",
    ) -> xr.DataArray:
        """Compute annual PV electricity generation in kWh.

        If ``month_dim`` is present on the DataArray, sums monthly output across the year;
        otherwise scales the annual specific-yield DataArray directly.
        """
        scaled = self.monthly_yield_kwh(
            kwp=kwp,
            tilt_deg=tilt_deg,
            azimuth_deg=azimuth_deg,
            roof_orientation=roof_orientation,
            system_loss=system_loss,
        )
        annual = scaled.sum(dim=month_dim, keep_attrs=True) if month_dim in scaled.dims else scaled
        annual.name = "annual_yield_kwh"
        annual.attrs = {
            **scaled.attrs,
            "units": "kWh yr-1",
            "long_name": "Estimated annual UK solar PV generation",
        }
        return annual

    def carbon_savings_kg(
        self,
        kwp: float = 4.0,
        tilt_deg: float = 35.0,
        azimuth_deg: Optional[float] = None,
        roof_orientation: Optional[str] = None,
        system_loss: float = 0.0,
        co2_kg_per_kwh: float = CO2_KG_PER_KWH,
        month_dim: str = "month",
    ) -> xr.DataArray:
        """Compute annual CO2e savings (kg) using the DESNZ 2026 UK grid factor (0.131 kg CO2e/kWh)."""
        co2_val = _validate_positive("co2_kg_per_kwh", co2_kg_per_kwh, allow_zero=True)
        annual = self.annual_yield_kwh(
            kwp=kwp,
            tilt_deg=tilt_deg,
            azimuth_deg=azimuth_deg,
            roof_orientation=roof_orientation,
            system_loss=system_loss,
            month_dim=month_dim,
        )
        co2 = annual * co2_val
        co2.name = "co2_saved_kg"
        co2.attrs = {
            **annual.attrs,
            "units": "kg CO2e yr-1",
            "long_name": "Estimated annual UK grid carbon savings",
            "co2_kg_per_kwh": co2_val,
            "co2_factor_source": DATA_AS_OF["carbonFactor"],
            "ogl_attribution": OGL_V3_ATTRIBUTION,
        }
        return co2

    def tilt_azimuth_grid(
        self,
        kwp: float = 4.0,
        tilts_deg: Sequence[float] = (0.0, 15.0, 30.0, 35.0, 45.0, 60.0),
        azimuths_deg: Sequence[float] = (90.0, 135.0, 180.0, 225.0, 270.0),
        system_loss: float = 0.0,
        month_dim: str = "month",
    ) -> xr.DataArray:
        """Evaluate annual PV yield across a 2D (tilt_deg x azimuth_deg) roof geometry grid."""
        kwp_val = _validate_positive("kwp", kwp)
        loss_mult = 1.0 - _validate_system_loss(system_loss)
        tilts = np.asarray(tilts_deg, dtype=np.float64)
        azimuths = np.asarray(azimuths_deg, dtype=np.float64)
        if tilts.ndim != 1 or tilts.size == 0:
            raise ValueError("tilts_deg must be a non-empty 1D sequence")
        if azimuths.ndim != 1 or azimuths.size == 0:
            raise ValueError("azimuths_deg must be a non-empty 1D sequence")

        base_annual = self._obj.sum(dim=month_dim, keep_attrs=True) if month_dim in self._obj.dims else self._obj
        pf = xr.DataArray(
            pitch_factor(tilts),
            dims=("tilt_deg",),
            coords={"tilt_deg": ("tilt_deg", tilts, {"units": "degrees"})},
        )
        af = xr.DataArray(
            azimuth_factor(azimuths),
            dims=("azimuth_deg",),
            coords={"azimuth_deg": ("azimuth_deg", azimuths, {"units": "degrees"})},
        )
        grid = base_annual * (kwp_val * loss_mult) * pf * af
        grid.name = "annual_yield_kwh"
        grid.attrs = {
            "units": "kWh yr-1",
            "long_name": "Annual UK solar PV yield sensitivity grid across roof tilt and azimuth",
            "system_kwp": kwp_val,
            "system_loss": float(system_loss),
            "disclaimer": ESTIMATE_DISCLAIMER,
        }
        return grid

    def select_postcode(self, postcode: str, dim: str = "postcode_area") -> xr.DataArray:
        """Select a UK postcode area slice from any full or partial UK postcode."""
        area = normalize_postcode_area(postcode)
        if dim not in self._obj.dims:
            raise KeyError(f"Dimension {dim!r} not found in DataArray dims {self._obj.dims}")
        return self._obj.sel({dim: area})


@xr.register_dataset_accessor("uk_solar")
class UkSolarDatasetAccessor:
    """Xarray Dataset accessor (`.uk_solar`) for UK solar PV yield, finance, and carbon grids."""

    def __init__(self, xarray_obj: xr.Dataset) -> None:
        self._obj = xarray_obj

    def _resolve_specific_yield(self, var: Optional[str] = None, prefer_monthly: bool = True) -> xr.DataArray:
        if var is not None:
            if var not in self._obj.data_vars:
                raise KeyError(f"Variable {var!r} not found in Dataset")
            return self._obj[var]
        candidates = (
            ("monthly_specific_yield_kwh_per_kwp", "annual_specific_yield_kwh_per_kwp")
            if prefer_monthly
            else ("annual_specific_yield_kwh_per_kwp", "monthly_specific_yield_kwh_per_kwp")
        )
        for name in candidates:
            if name in self._obj.data_vars:
                return self._obj[name]
        raise KeyError(
            "Dataset must contain 'monthly_specific_yield_kwh_per_kwp' or "
            "'annual_specific_yield_kwh_per_kwp', or pass var=<name> explicitly."
        )

    def monthly_yield_kwh(
        self,
        kwp: float = 4.0,
        tilt_deg: float = 35.0,
        azimuth_deg: Optional[float] = None,
        roof_orientation: Optional[str] = None,
        system_loss: float = 0.0,
        var: Optional[str] = None,
    ) -> xr.DataArray:
        """Compute monthly PV electricity generation (kWh) from the Dataset's specific yield."""
        da = self._resolve_specific_yield(var=var, prefer_monthly=True)
        return da.uk_solar.monthly_yield_kwh(
            kwp=kwp,
            tilt_deg=tilt_deg,
            azimuth_deg=azimuth_deg,
            roof_orientation=roof_orientation,
            system_loss=system_loss,
        )

    def annual_yield_kwh(
        self,
        kwp: float = 4.0,
        tilt_deg: float = 35.0,
        azimuth_deg: Optional[float] = None,
        roof_orientation: Optional[str] = None,
        system_loss: float = 0.0,
        var: Optional[str] = None,
        month_dim: str = "month",
    ) -> xr.DataArray:
        """Compute annual PV electricity generation (kWh) across the Dataset."""
        da = self._resolve_specific_yield(var=var, prefer_monthly=True)
        return da.uk_solar.annual_yield_kwh(
            kwp=kwp,
            tilt_deg=tilt_deg,
            azimuth_deg=azimuth_deg,
            roof_orientation=roof_orientation,
            system_loss=system_loss,
            month_dim=month_dim,
        )

    def carbon_savings_kg(
        self,
        kwp: float = 4.0,
        tilt_deg: float = 35.0,
        azimuth_deg: Optional[float] = None,
        roof_orientation: Optional[str] = None,
        system_loss: float = 0.0,
        co2_kg_per_kwh: float = CO2_KG_PER_KWH,
        var: Optional[str] = None,
        month_dim: str = "month",
    ) -> xr.DataArray:
        """Compute annual UK grid carbon savings (kg CO2e) using DESNZ 2026 (0.131 kg CO2e/kWh)."""
        da = self._resolve_specific_yield(var=var, prefer_monthly=True)
        return da.uk_solar.carbon_savings_kg(
            kwp=kwp,
            tilt_deg=tilt_deg,
            azimuth_deg=azimuth_deg,
            roof_orientation=roof_orientation,
            system_loss=system_loss,
            co2_kg_per_kwh=co2_kg_per_kwh,
            month_dim=month_dim,
        )

    def financial_benefit_gbp(
        self,
        kwp: float = 4.0,
        tilt_deg: float = 35.0,
        azimuth_deg: Optional[float] = None,
        roof_orientation: Optional[str] = None,
        battery_kwh: float = 0.0,
        system_loss: float = 0.0,
        co2_kg_per_kwh: float = CO2_KG_PER_KWH,
        var: Optional[str] = None,
        month_dim: str = "month",
    ) -> xr.Dataset:
        """Compute annual bill savings, SEG export income, total benefit (GBP), and CO2e saved."""
        annual = self.annual_yield_kwh(
            kwp=kwp,
            tilt_deg=tilt_deg,
            azimuth_deg=azimuth_deg,
            roof_orientation=roof_orientation,
            system_loss=system_loss,
            var=var,
            month_dim=month_dim,
        )
        return _financial_benefit_from_annual(
            annual_kwh=annual,
            kwp=kwp,
            battery_kwh=battery_kwh,
            co2_kg_per_kwh=co2_kg_per_kwh,
        )

    def tilt_azimuth_grid(
        self,
        kwp: float = 4.0,
        tilts_deg: Sequence[float] = (0.0, 15.0, 30.0, 35.0, 45.0, 60.0),
        azimuths_deg: Sequence[float] = (90.0, 135.0, 180.0, 225.0, 270.0),
        system_loss: float = 0.0,
        var: Optional[str] = None,
        month_dim: str = "month",
    ) -> xr.DataArray:
        """Compute multi-dimensional annual PV yield across roof tilt and azimuth combinations."""
        da = self._resolve_specific_yield(var=var, prefer_monthly=True)
        return da.uk_solar.tilt_azimuth_grid(
            kwp=kwp,
            tilts_deg=tilts_deg,
            azimuths_deg=azimuths_deg,
            system_loss=system_loss,
            month_dim=month_dim,
        )

    def select_postcode(self, postcode: str, dim: str = "postcode_area") -> xr.Dataset:
        """Select a single UK postcode area slice from any full or partial UK postcode."""
        area = normalize_postcode_area(postcode)
        if dim not in self._obj.dims:
            raise KeyError(f"Dimension {dim!r} not found in Dataset dims {self._obj.dims}")
        return self._obj.sel({dim: area})

    def regional_summary(
        self,
        kwp: float = 4.0,
        tilt_deg: float = 35.0,
        azimuth_deg: Optional[float] = None,
        roof_orientation: Optional[str] = None,
        region_coord: str = "region",
    ) -> xr.Dataset:
        """Aggregate mean annual yield and DESNZ 2026 carbon savings by UK region."""
        if region_coord not in self._obj.coords:
            raise KeyError(f"Coordinate {region_coord!r} not found in Dataset coords")
        annual = self.annual_yield_kwh(
            kwp=kwp,
            tilt_deg=tilt_deg,
            azimuth_deg=azimuth_deg,
            roof_orientation=roof_orientation,
        )
        co2 = annual * CO2_KG_PER_KWH
        out = xr.Dataset(
            {
                "mean_annual_yield_kwh": annual.groupby(region_coord).mean(),
                "mean_co2_saved_kg": co2.groupby(region_coord).mean(),
            },
            attrs={
                "system_kwp": float(kwp),
                "tilt_deg": float(tilt_deg),
                "co2_kg_per_kwh": CO2_KG_PER_KWH,
                "ogl_attribution": OGL_V3_ATTRIBUTION,
                "disclaimer": ESTIMATE_DISCLAIMER,
            },
        )
        return out
