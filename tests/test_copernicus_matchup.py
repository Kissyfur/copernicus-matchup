"""Tests for copernicus_matchup.

Carried over from the project this package was extracted from, with imports repointed.
The bodies are unchanged: these are the regressions that justified the current behaviour,
including the clipped-window concat failure and the degenerate-axis broadcast.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from copernicus_matchup.config import (
    DataConfig,
    MatchupConfig,
    PreprocessConfig,
    ProductSpec,
    RegridConfig,
    TargetConfig,
)
from copernicus_matchup.features.astronomy import photoperiod_hours
from copernicus_matchup.layout import RunLayout
from copernicus_matchup.stages import build_dataset, create_matchups, download_products
from copernicus_matchup.features.regrid import resample_group_to_reference
from copernicus_matchup.matchups import match_observations
from copernicus_matchup.preprocessing import (
    TargetTransform,
    _as_dataarray,
    _prepare_product_array,
    _select_time,
    preprocess_matchups,
    transform_target,
)
from copernicus_matchup.targets import (
    load_target_table,
    metadata_to_dataarray,
    target_to_dataarray,
)


def _write_target_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def _per_sample_grid(ids, offsets) -> tuple[np.ndarray, np.ndarray]:
    # Mirrors _match_one's real per-sample absolute-degree window: each Id gets its own
    # base location (10 degrees apart) plus the same relative pixel offsets.
    coord = np.array([[10.0 * id_ + offset for offset in offsets] for id_ in ids])
    return coord, coord


def _per_sample_array(ids, offsets, var_names, value_fn, n_time=1) -> xr.DataArray:
    lat_coord, lon_coord = _per_sample_grid(ids, offsets)
    n, n_pix = len(ids), len(offsets)
    data = np.zeros((n, n_pix, n_pix, n_time, len(var_names)), dtype=np.float64)
    for i in range(n):
        for li, lat in enumerate(lat_coord[i]):
            for lo, lon in enumerate(lon_coord[i]):
                data[i, li, lo, :, :] = value_fn(lat, lon)
    return xr.DataArray(
        data,
        dims=("Id", "lat", "lon", "time", "variable"),
        coords={
            "Id": list(ids),
            "lat": (("Id", "lat"), lat_coord),
            "lon": (("Id", "lon"), lon_coord),
            "time": np.arange(n_time),
            "variable": list(var_names),
        },
    )


def test_target_config_parses_and_validates_vector_targets():
    single = TargetConfig.from_dict({"path": "t.csv", "target_column": "ps_counts"})
    assert not single.is_multi_output
    assert single.target_columns == ["ps_counts"]
    # A single target keeps the historical in-pipeline name, so target.nc and
    # processed/targets.csv built by earlier runs stay readable.
    assert single.target_names == ["target"]

    vector = TargetConfig.from_dict({"path": "t.csv", "target_column": ["ps_counts", "perc"]})
    assert vector.is_multi_output
    assert vector.target_columns == vector.target_names == ["ps_counts", "perc"]

    # An explicit one-element list is still the vector case: it names its output.
    one = TargetConfig.from_dict({"path": "t.csv", "target_column": ["ps_counts"]})
    assert one.is_multi_output and one.target_names == ["ps_counts"]

    with pytest.raises(ValueError, match="duplicate entries"):
        TargetConfig.from_dict({"path": "t.csv", "target_column": ["a", "a"]})
    with pytest.raises(ValueError, match="at least one column"):
        TargetConfig.from_dict({"path": "t.csv", "target_column": []})


def test_regrid_config_parses_and_validates_method():
    default = RegridConfig.from_dict(None)
    assert default.enabled is False
    assert default.reference_group == ""
    assert default.method == "linear"

    custom = RegridConfig.from_dict({"enabled": True, "reference_group": "optics", "method": "nearest"})
    assert custom.enabled is True
    assert custom.reference_group == "optics"
    assert custom.method == "nearest"

    with pytest.raises(ValueError, match="linear.*nearest"):
        RegridConfig.from_dict({"method": "cubic"})


def test_target_table_to_dataarray_keeps_configured_output_order(tmp_path):
    from copernicus_matchup.targets import load_target_table, target_to_dataarray

    path = tmp_path / "targets.csv"
    pd.DataFrame(
        {
            "Id": [1, 2, 3],
            "lat": [40.0, 41.0, 42.0],
            "lon": [2.0, 3.0, 4.0],
            "time": ["2020-01-01", "2020-01-02", "2020-01-03"],
            "counts": [10.0, 20.0, 30.0],
            "perc": [0.1, 0.2, 0.3],
        }
    ).to_csv(path, index=False)

    # Deliberately the reverse of the CSV's own column order: the variable axis must
    # follow the config, because every downstream artifact is positional.
    config = TargetConfig.from_dict({"path": str(path), "target_column": ["perc", "counts"]})
    array = target_to_dataarray(load_target_table(config), target_names=config.target_names)

    assert list(array["variable"].values) == ["perc", "counts"]
    assert array.shape == (3, 2)
    np.testing.assert_allclose(array.sel(variable="counts").values, [10.0, 20.0, 30.0])
    np.testing.assert_allclose(array.sel(variable="perc").values, [0.1, 0.2, 0.3])

    missing = TargetConfig.from_dict({"path": str(path), "target_column": ["counts", "nope"]})
    with pytest.raises(ValueError, match="missing configured target column"):
        load_target_table(missing)


def test_metadata_preserves_missing_values_and_adds_cyclic_day():
    data = pd.DataFrame(
        {
            "Id": [1, 2],
            "time": pd.to_datetime(["2024-01-01", "2024-07-01"]),
            "tem": [15.0, np.nan],
            "sal": [37.0, 38.0],
        }
    )

    meta = metadata_to_dataarray(
        data,
        metadata_columns=["tem", "sal"],
        include_spatial_metadata=False,
        include_day_metadata=False,
        include_cyclic_day_metadata=True,
    )

    assert list(meta.coords["variable"].values) == ["x_day", "y_day", "tem", "sal"]
    assert np.isnan(meta.sel(Id=2, variable="tem").item())


def test_metadata_can_be_empty_for_environment_only_runs():
    data = pd.DataFrame(
        {
            "Id": [1, 2],
            "time": pd.to_datetime(["2024-01-01", "2024-07-01"]),
            "lat": [41.0, 42.0],
            "lon": [2.0, 3.0],
        }
    )

    meta = metadata_to_dataarray(
        data,
        metadata_columns=[],
        include_spatial_metadata=False,
        include_day_metadata=False,
        include_cyclic_day_metadata=False,
    )

    assert meta.dims == ("Id", "variable")
    assert meta.shape == (2, 0)
    assert meta["Id"].values.tolist() == [1, 2]
    assert meta["variable"].values.tolist() == []


def test_log_target_transform_supports_offset():
    target = xr.DataArray([0.0, 900.0], dims="Id", coords={"Id": [1, 2]})
    transformed = transform_target(target, "log", offset=100.0)

    assert np.allclose(transformed.values, np.log([100.0, 1000.0]))


def test_log_target_transform_supports_positive_quantile_floor():
    target = xr.DataArray([0.0, 1.0, 9.0, np.nan], dims="Id", coords={"Id": [1, 2, 3, 4]})
    transformed = transform_target(
        target,
        "log",
        floor_config={"method": "positive_quantile", "q": 0.0},
    )

    assert np.allclose(transformed.values[:3], np.log([1.0, 1.0, 9.0]))
    assert np.isnan(transformed.values[3])
    assert transformed.attrs["target_floor_method"] == "positive_quantile"
    assert transformed.attrs["target_floor_q"] == 0.0
    assert transformed.attrs["target_floor_value_after_offset"] == 1.0


def test_target_floor_is_computed_per_output():
    """A shared floor would be set by whichever output has the largest magnitude."""
    from copernicus_matchup.preprocessing import transform_target

    # counts ~1e4, perc ~1e-3: a pooled quantile would floor perc far above its own range.
    data = xr.DataArray(
        np.array([[1e4, 1e-3], [2e4, 2e-3], [3e4, 3e-3], [0.0, 0.0]]),
        dims=("Id", "variable"),
        coords={"Id": [1, 2, 3, 4], "variable": ["counts", "perc"]},
    )
    result = transform_target(data, "log", floor_config={"method": "positive_quantile", "q": 0.01})

    floors = dict(
        zip(
            result.attrs["target_floor_variables"].split(","),
            result.attrs["target_floor_value_after_offset"],
        )
    )
    assert floors["counts"] == pytest.approx(1e4, rel=0.05)
    assert floors["perc"] == pytest.approx(1e-3, rel=0.05)
    # The zero row is floored to each output's own floor, not to a shared one.
    np.testing.assert_allclose(
        np.exp(result.sel(Id=4).values), [floors["counts"], floors["perc"]], rtol=0.05
    )


def test_time_selection_can_use_days_before_matchup_center():
    data = xr.DataArray(
        np.arange(29),
        dims=("time",),
        coords={"time": pd.date_range("2024-01-01", periods=29)},
    )

    selected = _select_time(data, limit=8, selection="past_to_center")

    assert selected.values.tolist() == list(range(7, 15))
    assert selected.time.values[-1] == data.time.values[14]


def test_time_selection_can_use_symmetric_days_around_matchup_center():
    data = xr.DataArray(
        np.arange(29),
        dims=("time",),
        coords={"time": pd.date_range("2024-01-01", periods=29)},
    )

    selected = _select_time(data, limit=29, selection="centered")

    assert selected.values.tolist() == list(range(29))
    assert selected.time.values[14] == data.time.values[14]


def test_photoperiod_hours_matches_known_reference_values():
    # Equator: ~12h year-round.
    assert photoperiod_hours(0.0, 1) == pytest.approx(12.0, abs=0.01)
    assert photoperiod_hours(0.0, 266) == pytest.approx(12.0, abs=0.01)
    # High-latitude solstices clamp to the polar day/night bounds.
    assert photoperiod_hours(70.0, 172) == pytest.approx(24.0)
    assert photoperiod_hours(70.0, 355) == pytest.approx(0.0)
    # Southern hemisphere is antisymmetric: their winter solstice is the north's summer.
    assert photoperiod_hours(-70.0, 172) == pytest.approx(0.0)
    # Vectorized over arrays.
    result = photoperiod_hours(np.array([0.0, 70.0]), np.array([172, 172]))
    assert result[0] == pytest.approx(12.0, abs=0.5)
    assert result[1] == pytest.approx(24.0)


def test_resample_group_to_reference_matches_shape_and_interpolates():
    ids = [1, 2]
    # source ("coarse"): 2x2 pixels per sample, spanning [base, base+1] in both lat/lon.
    source = _per_sample_array(ids, [0.0, 1.0], ["v"], lambda lat, lon: 100 * lat + lon)
    # reference ("fine"): 3x3 pixels per sample, strictly within the source's span, so
    # linear interpolation never needs to extrapolate.
    reference = _per_sample_array(ids, [0.2, 0.5, 0.8], ["v"], lambda lat, lon: 0.0)

    result = resample_group_to_reference(source, reference, method="linear")

    assert result.sizes["lat"] == 3
    assert result.sizes["lon"] == 3
    assert result.sizes["Id"] == 2
    # Bilinear interpolation of an exactly linear/bilinear field (100*lat + lon) recovers
    # the analytically exact value at every target point -- a correctness check, not just
    # a shape check.
    ref_lat, ref_lon = _per_sample_grid(ids, [0.2, 0.5, 0.8])
    for i in range(2):
        for li in range(3):
            for lo in range(3):
                expected = 100 * ref_lat[i, li] + ref_lon[i, lo]
                actual = float(result.isel(Id=i, lat=li, lon=lo, time=0).sel(variable="v").values)
                assert actual == pytest.approx(expected)


def test_resample_group_to_reference_drops_ids_missing_from_either_group():
    source = _per_sample_array([1, 2, 3], [0.0, 1.0], ["v"], lambda lat, lon: lat + lon)
    reference = _per_sample_array([2, 3, 4], [0.2, 0.8], ["v"], lambda lat, lon: 0.0)

    result = resample_group_to_reference(source, reference, method="linear")

    assert sorted(result["Id"].values.tolist()) == [2, 3]


def test_regrid_broadcasts_a_product_coarser_than_the_matchup_window():
    """A 0.25-degree global product against a 0.06-degree window yields ONE cell per
    sample. Interpolating from a single point is undefined -- linear divided by a zero
    coordinate span and returned all-NaN, silently emptying every environment channel.
    """
    ids = [1]
    # one source cell, as a coarse global model gives; three reference cells, as 4km optics gives
    source = xr.DataArray(
        np.full((1, 1, 1, 2, 1), 5.0),
        dims=("Id", "lat", "lon", "time", "variable"),
        coords={
            "Id": ids,
            "lat": xr.DataArray([[40.0]], dims=["Id", "lat"]),
            "lon": xr.DataArray([[10.0]], dims=["Id", "lon"]),
            "time": [0, 1],
            "variable": ["thetao"],
        },
    )
    reference = xr.DataArray(
        np.zeros((1, 3, 3, 2, 1)),
        dims=("Id", "lat", "lon", "time", "variable"),
        coords={
            "Id": ids,
            "lat": xr.DataArray([[39.96, 40.0, 40.04]], dims=["Id", "lat"]),
            "lon": xr.DataArray([[9.96, 10.0, 10.04]], dims=["Id", "lon"]),
            "time": [0, 1],
            "variable": ["412"],
        },
    )

    resampled = resample_group_to_reference(source, reference, method="linear")

    assert resampled.sizes["lat"] == 3 and resampled.sizes["lon"] == 3
    assert not np.isnan(resampled.values).any(), "a coarse product must broadcast, not vanish"
    np.testing.assert_allclose(resampled.values, 5.0)


def test_regrid_still_interpolates_an_axis_that_has_real_structure():
    """Only the degenerate axis is broadcast; a resolved axis is interpolated as before."""
    ids = [1]
    source = xr.DataArray(
        np.array([5.0, 7.0]).reshape(1, 2, 1, 1, 1),
        dims=("Id", "lat", "lon", "time", "variable"),
        coords={
            "Id": ids,
            "lat": xr.DataArray([[39.9, 40.1]], dims=["Id", "lat"]),
            "lon": xr.DataArray([[10.0]], dims=["Id", "lon"]),  # single point -> broadcast
            "time": [0],
            "variable": ["thetao"],
        },
    )
    reference = xr.DataArray(
        np.zeros((1, 3, 3, 1, 1)),
        dims=("Id", "lat", "lon", "time", "variable"),
        coords={
            "Id": ids,
            "lat": xr.DataArray([[39.9, 40.0, 40.1]], dims=["Id", "lat"]),
            "lon": xr.DataArray([[9.96, 10.0, 10.04]], dims=["Id", "lon"]),
            "time": [0],
            "variable": ["412"],
        },
    )

    resampled = resample_group_to_reference(source, reference, method="linear")

    assert not np.isnan(resampled.values).any()
    # lat was interpolated (5 -> 6 -> 7), lon was broadcast (identical across lon)
    lat_profile = resampled.isel(Id=0, lon=0, time=0, variable=0).values
    np.testing.assert_allclose(lat_profile, [5.0, 6.0, 7.0])
    for lon_index in range(3):
        np.testing.assert_allclose(
            resampled.isel(Id=0, lon=lon_index, time=0, variable=0).values, lat_profile
        )


def test_nearest_regrid_replicates_blocks_and_leaves_no_gap():
    """A coarse grid whose cell centres stop short of the finer window on one side, as a
    4.2 km model's do against a 1 km window: nearest must still fill every target cell,
    each with the value of the source cell whose centre is nearest, and keep a 0/1 mask
    0/1 -- block replication, not interpolation."""
    coarse_lat, coarse_lon = np.array([41.958, 42.0, 42.042]), np.array([2.958, 3.0, 3.042])
    fine_lat = np.round(np.arange(41.95, 42.071, 0.0104), 4)
    fine_lon = np.round(np.arange(2.95, 3.061, 0.0104), 4)

    def cube(lat, lon, values):
        return xr.DataArray(
            values.reshape(1, len(lat), len(lon), 1, values.shape[-1]),
            dims=("Id", "lat", "lon", "time", "variable"),
            coords={"Id": [1], "lat": (("Id", "lat"), lat[None]), "lon": (("Id", "lon"), lon[None]),
                    "time": [0], "variable": ["value", "land_mask"][: values.shape[-1]]},
        )

    values = np.stack([np.arange(9.0).reshape(3, 3), np.array([[0, 0, 1], [0, 1, 1], [0, 0, 1.0]])], axis=-1)
    source = cube(coarse_lat, coarse_lon, values)
    reference = cube(fine_lat, fine_lon, np.zeros((len(fine_lat), len(fine_lon), 1)))

    out = resample_group_to_reference(source, reference, method="nearest")

    assert out.sizes["lat"] == len(fine_lat) and out.sizes["lon"] == len(fine_lon)
    assert not np.isnan(out.values).any()
    nearest_lat = np.abs(fine_lat[:, None] - coarse_lat[None]).argmin(axis=1)
    nearest_lon = np.abs(fine_lon[:, None] - coarse_lon[None]).argmin(axis=1)
    expected = values[nearest_lat][:, nearest_lon]
    np.testing.assert_array_equal(out.values[0, :, :, 0, :], expected)
    assert set(np.unique(out.sel(variable="land_mask").values)) <= {0.0, 1.0}


def test_matchups_drop_windows_clipped_by_the_product_domain():
    """An observation outside the product's domain snaps to an edge cell and gets a
    smaller window, which xarray cannot concatenate with the rest -- it used to raise
    "cannot reindex or align along dimension 'lat'". Those observations belong in the
    unmatched list: a clipped window means the product does not cover that sample.
    """
    from copernicus_matchup.config import MatchupConfig
    from copernicus_matchup.matchups import match_observations

    lats = np.round(np.arange(40.0, 40.5, 0.0417), 4)
    lons = np.round(np.arange(10.0, 10.5, 0.0417), 4)
    times = pd.date_range("2020-01-01", periods=3)
    region = xr.Dataset(
        {"v": (("time", "lat", "lon"), np.ones((len(times), len(lats), len(lons))))},
        coords={"time": times, "lat": lats, "lon": lons},
    )

    observations = pd.DataFrame(
        {
            "Id": [1, 2, 3],
            # two comfortably inside the domain, one past its northern edge
            "lat": [40.2, 40.25, float(lats[-1]) + 0.02],
            "lon": [10.2, 10.2, 10.2],
            "time": [times[1], times[1], times[1]],
        }
    )
    config = MatchupConfig(
        lat_window=0.06, lon_window=0.06, time_window_days=1,
        lat_threshold=10, lon_threshold=10, time_threshold_days=1,
    )

    matched, unmatched = match_observations(observations, region, config)

    # The edge observation is reported as unmatched rather than crashing the concat.
    assert list(unmatched["Id"]) == [3]
    assert matched is not None
    assert list(matched["Id"].values) == [1, 2]
    # And the surviving window is the full, uniform one.
    assert matched.sizes["lat"] == 3


def _daily_region(days: int) -> xr.Dataset:
    lats = np.round(np.arange(40.0, 40.5, 0.0417), 4)
    lons = np.round(np.arange(10.0, 10.5, 0.0417), 4)
    times = pd.date_range("2020-01-01", periods=days)
    values = np.broadcast_to(np.arange(days, dtype=float)[:, None, None], (days, len(lats), len(lons)))
    return xr.Dataset(
        {"v": (("time", "lat", "lon"), values.copy())},
        coords={"time": times, "lat": lats, "lon": lons},
    )


def test_matchup_window_can_end_on_the_observation_day():
    """time_window_days_before/after cut a window that is not centred on the observation:
    here its day and the 30 before it. With require_full_time_window, an observation on
    the product's last day still matches, since nothing after it is asked for, and one
    with fewer than 30 days of product before it does not."""
    region = _daily_region(60)
    times = region["time"].values
    observations = pd.DataFrame(
        {"Id": [1, 2, 3], "lat": [40.2] * 3, "lon": [10.2] * 3, "time": [times[40], times[59], times[10]]}
    )
    config = MatchupConfig(
        time_window_days=14, lat_threshold=10, lon_threshold=10, require_full_time_window=True,
        time_window_days_before=30, time_window_days_after=0,
    )

    matched, unmatched = match_observations(observations, region, config)

    assert list(matched["Id"].values) == [1, 2]
    assert list(unmatched["Id"]) == [3]
    assert matched.sizes["time"] == 31
    # the window's last step is the observation's own day, its first the day 30 before
    assert matched["v"].isel(Id=0, lat=0, lon=0).values.tolist() == list(range(10, 41))
    assert matched["v"].isel(Id=1, lat=0, lon=0).values.tolist() == list(range(29, 60))


def test_a_sample_matches_its_own_calendar_day_whatever_its_hour():
    """A daily product is stamped at midnight. Nearest-in-time alone gave a sample taken
    from noon on the next day's stamp, centring its window a day late."""
    region = _daily_region(30)
    day = pd.Timestamp(region["time"].values[10])
    hours = [0, 9, 12, 15, 23]
    observations = pd.DataFrame({
        "Id": list(range(len(hours))),
        "lat": [40.2] * len(hours),
        "lon": [10.2] * len(hours),
        "time": [day + pd.Timedelta(hours=hour) for hour in hours],
    })
    config = MatchupConfig(time_window_days=2, lat_threshold=10, lon_threshold=10, require_full_time_window=True)

    matched, unmatched = match_observations(observations, region, config)

    assert unmatched.empty
    # the region's value is its day's index, so each window is days 8 to 12
    for index in range(len(hours)):
        assert matched["v"].isel(Id=index, lat=0, lon=0).values.tolist() == [8, 9, 10, 11, 12]


def _layered_region(levels: list[float]) -> xr.Dataset:
    """A daily 3D region whose value is the depth itself, temperature as is and salinity
    plus 30, so an interpolated level reads back its own depth."""
    region = _daily_region(10)
    depth = xr.DataArray(levels, dims="depth", coords={"depth": levels})
    return xr.Dataset({"thetao": region["v"] * 0 + depth, "so": region["v"] * 0 + depth + 30})


def test_matchup_depths_read_a_3d_product_at_each_depth():
    """matchup.depths keeps a depth dimension: linear between the product's levels, the
    top level for a depth above it, missing below its deepest. Without it only the top
    level is kept, as before."""
    region = _layered_region([0.5, 3.0, 8.0, 15.0, 30.0])
    day = region["time"].values[5]
    observations = pd.DataFrame({"Id": [1], "lat": [40.2], "lon": [10.2], "time": [day]})

    config = MatchupConfig(lat_threshold=10, lon_threshold=10, depths=[0.0, 5.0, 10.0, 50.0])
    matched, unmatched = match_observations(observations, region, config)

    assert unmatched.empty
    assert matched["depth"].values.tolist() == [0.0, 5.0, 10.0, 50.0]
    values = matched["thetao"].isel(Id=0, time=0, lat=0, lon=0).values
    np.testing.assert_allclose(values[:3], [0.5, 5.0, 10.0])
    assert np.isnan(values[3])

    top = match_observations(observations, region, MatchupConfig(lat_threshold=10, lon_threshold=10))[0]
    assert "depth" not in top.dims
    assert float(top["thetao"].isel(Id=0, time=0, lat=0, lon=0)) == 0.5


def test_a_depth_dimension_becomes_one_channel_per_variable_and_depth():
    region = _layered_region([0.5, 3.0, 8.0])
    day = region["time"].values[5]
    observations = pd.DataFrame({"Id": [1, 2], "lat": [40.2, 40.3], "lon": [10.2, 10.3], "time": [day, day]})
    config = MatchupConfig(lat_threshold=10, lon_threshold=10, depths=[0.0, 5.0])
    matched, _ = match_observations(observations, region, config)

    data = _as_dataarray(matched, ProductSpec(name="phy", dataset_ids=["d"], variables=["thetao", "so"]))

    assert data.dims[0] == "variable"
    assert [str(v) for v in data["variable"].values] == ["thetao_0", "thetao_5", "so_0", "so_5"]
    first = data.isel(Id=0, time=0, lat=0, lon=0).values
    np.testing.assert_allclose(first, [0.5, 5.0, 30.5, 35.0])


def test_matchup_depths_must_be_increasing_and_not_negative():
    assert MatchupConfig.from_dict({"depths": [0, 5, 10]}).depths == [0.0, 5.0, 10.0]
    assert MatchupConfig.from_dict({}).depths is None
    # a product's matchup section can ask for depths the top level does not
    assert MatchupConfig().with_overrides({"depths": [0, 50]}).depths == [0.0, 50.0]
    for bad in ([10, 5], [0, 0], [-1, 5], []):
        with pytest.raises(ValueError, match="matchup.depths"):
            MatchupConfig.from_dict({"depths": bad})


def test_matchup_window_sides_follow_time_window_days_unless_named():
    assert (MatchupConfig.from_dict({"time_window_days": 14}).days_before, MatchupConfig.from_dict({"time_window_days": 14}).days_after) == (14, 14)
    one_sided = MatchupConfig.from_dict({"time_window_days": 14, "time_window_days_after": 0})
    assert (one_sided.days_before, one_sided.days_after) == (14, 0)
    with pytest.raises(ValueError, match="time_window_days_before"):
        MatchupConfig.from_dict({"time_window_days_before": -1})

    default = MatchupConfig.from_dict({"time_window_days_before": 30, "time_window_days_after": 0})
    # a product that only changes the space window keeps the top level's days
    kept = default.with_overrides({"lat_window": 0.12})
    assert (kept.days_before, kept.days_after, kept.lat_window) == (30, 0, 0.12)
    # one that sets time_window_days redefines its window, and keeps only the sides it names
    redefined = default.with_overrides({"time_window_days": 2})
    assert (redefined.days_before, redefined.days_after) == (2, 2)
    one_side = default.with_overrides({"time_window_days": 2, "time_window_days_after": 0})
    assert (one_side.days_before, one_side.days_after) == (2, 0)


def _config_with(matchup: dict, preprocess: dict, product_preprocess: dict | None = None) -> dict:
    return {
        "target": {"path": "obs.csv", "target_column": "y"},
        "products": [{"name": "p", "dataset_ids": ["d"], "preprocess": product_preprocess or {}}],
        "matchup": matchup,
        "preprocess": preprocess,
    }


def test_a_centred_time_selection_on_an_uneven_window_is_refused():
    """`centered` and `past_to_center` count from the middle of the window, which is the
    observation's day only on a symmetric window."""
    uneven = {"time_window_days_before": 30, "time_window_days_after": 0}
    for selection in ("centered", "past_to_center"):
        with pytest.raises(ValueError, match="middle of the matchup window"):
            DataConfig.from_dict(_config_with(uneven, {"time_limit": 15, "time_selection": selection}))
        with pytest.raises(ValueError, match="middle of the matchup window"):
            DataConfig.from_dict(
                _config_with(uneven, {}, {"time_limit": 15, "time_selection": selection})
            )
    # no time_limit keeps the whole window, and first/last do not depend on its middle
    DataConfig.from_dict(_config_with(uneven, {"time_selection": "centered"}))
    DataConfig.from_dict(_config_with(uneven, {"time_limit": 15, "time_selection": "last"}))
    # a symmetric window keeps its centred selections
    DataConfig.from_dict(_config_with({"time_window_days": 14}, {"time_limit": 15, "time_selection": "centered"}))


def test_load_target_table_filters_to_configured_values(tmp_path):
    path = tmp_path / "targets.csv"
    _write_target_csv(
        path,
        [
            {"ID": "a", "lat": 1.0, "lon": 1.0, "time": "2020-01-01", "y": 1.0, "SF": "0.2-3 µm"},
            {"ID": "b", "lat": 2.0, "lon": 2.0, "time": "2020-01-02", "y": 2.0, "SF": "3-20 µm"},
            {"ID": "c", "lat": 3.0, "lon": 3.0, "time": "2020-01-03", "y": 3.0, "SF": "0.2-3 µm"},
        ],
    )
    config = TargetConfig(
        path=str(path),
        target_column="y",
        id_column="ID",
        filter_column="SF",
        filter_values=["0.2-3 µm"],
    )

    data = load_target_table(config)

    assert sorted(data["Id"]) == ["a", "c"]


def test_load_target_table_missing_filter_column_raises(tmp_path):
    path = tmp_path / "targets.csv"
    _write_target_csv(
        path,
        [{"ID": "a", "lat": 1.0, "lon": 1.0, "time": "2020-01-01", "y": 1.0}],
    )
    config = TargetConfig(
        path=str(path),
        target_column="y",
        id_column="ID",
        filter_column="SF",
        filter_values=["0.2-3 µm"],
    )

    with pytest.raises(ValueError, match="SF"):
        load_target_table(config)


def test_load_target_table_without_filter_keeps_all_rows(tmp_path):
    path = tmp_path / "targets.csv"
    _write_target_csv(
        path,
        [
            {"ID": "a", "lat": 1.0, "lon": 1.0, "time": "2020-01-01", "y": 1.0, "SF": "0.2-3 µm"},
            {"ID": "b", "lat": 2.0, "lon": 2.0, "time": "2020-01-02", "y": 2.0, "SF": "3-20 µm"},
        ],
    )
    config = TargetConfig(path=str(path), target_column="y", id_column="ID")

    data = load_target_table(config)

    assert sorted(data["Id"]) == ["a", "b"]


def test_load_target_table_can_keep_rows_without_a_target(tmp_path):
    """A prediction table lists places and dates with an empty target column."""
    path = tmp_path / "stations.csv"
    path.write_text(
        "Id,lat,lon,time,target\n"
        "BBMO_20200101,41.665,2.805,2020-01-01,\n"
        "BBMO_20200102,41.665,2.805,2020-01-02,\n"
        "BBMO_20200103,,2.805,2020-01-03,\n",
        encoding="utf-8",
    )

    # by default a row without a target is dropped, as for training
    assert load_target_table(TargetConfig(path=str(path), target_column="target")).empty

    kept = load_target_table(
        TargetConfig(path=str(path), target_column="target", keep_missing_targets=True)
    )
    # coordinates and time are still required
    assert list(kept["Id"]) == ["BBMO_20200101", "BBMO_20200102"]
    assert kept["target"].isna().all()
    assert TargetConfig.from_dict(
        {"path": "t.csv", "target_column": "y", "keep_missing_targets": True}
    ).keep_missing_targets


def test_load_target_table_reads_the_first_excel_sheet_by_default(tmp_path):
    """Regression: with no sheet_name, pandas returned every sheet as a dict and the load
    failed with "'dict' object has no attribute 'columns'"."""
    pytest.importorskip("openpyxl")
    path = tmp_path / "targets.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame(
            {"ID": ["a", "b"], "lat": [1.0, 2.0], "lon": [1.0, 2.0],
             "time": ["2020-01-01", "2020-01-02"], "y": [1.0, 2.0]}
        ).to_excel(writer, sheet_name="observations", index=False)
        pd.DataFrame({"note": ["not the data"]}).to_excel(writer, sheet_name="readme", index=False)

    data = load_target_table(TargetConfig(path=str(path), target_column="y", id_column="ID"))
    assert sorted(data["Id"]) == ["a", "b"]

    by_name = load_target_table(
        TargetConfig(path=str(path), target_column="y", id_column="ID", sheet_name="observations")
    )
    assert sorted(by_name["Id"]) == ["a", "b"]


def test_preprocess_matchups_builds_cubes_from_a_data_config_alone(tmp_path):
    """The whole point of the split: cubes are built with no modelling config in sight.

    Exercises the full chain -- regrid onto the reference group, per-product transforms,
    the target transform with its quantile floor -- driven only by a `DataConfig`.
    """
    run_root = tmp_path / "run"
    matchups_dir = run_root / "processed" / "matchups"
    matchups_dir.mkdir(parents=True)

    ids = list(range(1, 9))
    _per_sample_array(ids, [0.0, 1.0], ["nh4", "no3"], lambda la, lo: la + lo, n_time=3).to_dataset(
        dim="variable"
    ).to_netcdf(matchups_dir / "nutrients.nc")
    _per_sample_array(ids, [0.2, 0.5, 0.8], ["refl"], lambda la, lo: 2.0 + 0.01 * la, n_time=3).to_dataset(
        dim="variable"
    ).to_netcdf(matchups_dir / "reflectance.nc")

    pd.DataFrame(
        {
            "Id": ids,
            "lat": [10.0 * i for i in ids],
            "lon": [10.0 * i for i in ids],
            "time": pd.date_range("2020-01-01", periods=len(ids)),
            "target": [0.001 * i for i in ids],
        }
    ).to_csv(run_root / "processed" / "targets.csv", index=False)

    config = DataConfig(
        target=TargetConfig(path=str(run_root / "unused.csv"), target_column="target"),
        products=[
            ProductSpec(
                name="nutrients",
                dataset_ids=["d"],
                variables=["nh4", "no3"],
                feature_group="nut",
                preprocess={"log1p": True, "interpolate_dims": ["lat", "lon", "time"]},
            ),
            ProductSpec(
                name="reflectance",
                dataset_ids=["d"],
                variables=["refl"],
                feature_group="optics",
                preprocess={
                    "log": True,
                    "interpolate_dims": ["lat", "lon", "time"],
                    "add_cloud_land_masks": True,
                },
            ),
        ],
        preprocess=PreprocessConfig(
            time_limit=2, time_selection="centered", fillna=0.0,
            # masks are derived from the ocean-colour product only, which is how the
            # real configs use them: off globally, enabled on the reflectance product
            add_cloud_land_masks=False,
        ),
        regrid=RegridConfig(enabled=True, reference_group="optics", method="linear"),
    )

    artifacts = preprocess_matchups(
        config,
        run_root,
        target_transform=TargetTransform(
            transform="log", floor={"method": "positive_quantile", "q": 0.01}
        ),
    )

    assert set(artifacts) == {"target", "meta", "nut", "optics"}
    nut = xr.load_dataarray(artifacts["nut"])
    optics = xr.load_dataarray(artifacts["optics"])
    # the coarse group is resampled onto the reference group's grid
    assert (nut.sizes["lat"], nut.sizes["lon"]) == (optics.sizes["lat"], optics.sizes["lon"]) == (3, 3)
    assert nut.sizes["time"] == optics.sizes["time"] == 2
    assert [str(v) for v in nut["variable"].values] == ["nh4", "no3"]
    # the mask channels are appended after the data channels, on the product that asked
    assert [str(v) for v in optics["variable"].values] == ["refl", "cloud_mask", "land_mask"]

    target = xr.load_dataarray(artifacts["target"])
    assert target.attrs["target_floor_method"] == "positive_quantile"
    assert np.isfinite(target.values).all()


def test_data_config_round_trips_through_yaml(tmp_path):
    """A standalone acquisition config loads from disk with no modelling sections."""
    config_path = tmp_path / "data.yaml"
    config_path.write_text(
        "target:\n"
        "  path: obs.csv\n"
        "  target_column: y\n"
        "products:\n"
        "  - name: reflectance\n"
        "    dataset_ids: [some-dataset]\n"
        "    variables: [RRS412]\n"
        "    feature_group: optics\n"
        "matchup:\n"
        "  lat_window: 0.06\n"
        "preprocess:\n"
        "  time_limit: 15\n"
        "  time_selection: centered\n",
        encoding="utf-8",
    )

    from copernicus_matchup import load_data_config

    config = load_data_config(config_path)

    assert config.target.target_column == "y"
    assert [p.name for p in config.products] == ["reflectance"]
    assert config.matchup.lat_window == 0.06
    assert config.preprocess.time_limit == 15
    assert config.preprocess.time_selection == "centered"


def test_data_config_also_accepts_a_wrapping_data_block(tmp_path):
    """The grouped form, as written by a project that adds its own sections alongside."""
    config_path = tmp_path / "grouped.yaml"
    config_path.write_text(
        "data:\n"
        "  target:\n"
        "    path: obs.csv\n"
        "    target_column: y\n"
        "  products:\n"
        "    - name: reflectance\n"
        "      dataset_ids: [some-dataset]\n"
        "      variables: [RRS412]\n"
        "  preprocess:\n"
        "    time_limit: 9\n"
        "modeling:\n"
        "  model:\n"
        "    family: random_forest\n",
        encoding="utf-8",
    )

    from copernicus_matchup import load_data_config

    config = load_data_config(config_path)

    assert config.preprocess.time_limit == 9
    assert [p.name for p in config.products] == ["reflectance"]


def test_run_layout_names_match_the_documented_contract(tmp_path):
    layout = RunLayout(tmp_path / "run")

    assert layout.raw == tmp_path / "run" / "raw"
    assert layout.processed == tmp_path / "run" / "processed"
    assert layout.targets == tmp_path / "run" / "processed" / "targets.csv"
    assert layout.matchups == tmp_path / "run" / "processed" / "matchups"
    assert layout.datasets == tmp_path / "run" / "datasets"
    assert layout.product_matchup("optics") == layout.matchups / "optics.nc"
    assert layout.product_unmatched("optics") == layout.matchups / "optics_unmatched.csv"
    assert layout.remote_marker("optics") == layout.raw / "optics.remote.json"

    layout.mkdirs("raw", "matchups")
    assert layout.raw.is_dir() and layout.matchups.is_dir()
    # a string root is accepted and normalized
    assert RunLayout(str(tmp_path)).root == tmp_path


def test_download_writes_a_marker_for_remote_products_without_materializing(tmp_path):
    """A whole Copernicus dataset dwarfs the windows a run needs, so the download stage
    records how to open a remote product and leaves the slicing to the matchup stage."""
    config = DataConfig(
        target=TargetConfig(path=str(tmp_path / "obs.csv"), target_column="y"),
        products=[
            ProductSpec(
                name="reflectance",
                dataset_ids=["some-dataset"],
                variables=["RRS412"],
                feature_group="optics",
            )
        ],
    )

    artifacts = download_products(config, tmp_path / "run")

    marker = artifacts["reflectance"]
    assert marker.name == "reflectance.remote.json"
    recorded = json.loads(marker.read_text(encoding="utf-8"))
    assert recorded["dataset_ids"] == ["some-dataset"]
    assert recorded["variables"] == ["RRS412"]
    # nothing else was written: no NetCDF for the full product
    assert list((tmp_path / "run" / "raw").glob("*.nc")) == []


def test_download_and_matchup_run_from_a_config_file_for_a_local_product(tmp_path):
    """The shape a CLI wants: hand it a config path, get artifacts, no modelling config.

    Uses a local NetCDF product so the Copernicus client is not needed.
    """
    lats = np.round(np.arange(40.0, 40.4, 0.05), 4)
    lons = np.round(np.arange(10.0, 10.4, 0.05), 4)
    times = pd.date_range("2020-01-01", periods=5)
    xr.Dataset(
        {"RRS412": (("time", "latitude", "longitude"),
                    np.random.default_rng(0).random((len(times), len(lats), len(lons))) + 0.1)},
        coords={"time": times, "latitude": lats, "longitude": lons},
    ).to_netcdf(tmp_path / "product.nc")

    obs = tmp_path / "obs.csv"
    pd.DataFrame(
        {
            "Id": [1, 2, 3],
            "lat": [40.1, 40.15, 40.2],
            "lon": [10.1, 10.15, 10.2],
            "time": [times[2]] * 3,
            "y": [0.002, 0.004, 0.008],
        }
    ).to_csv(obs, index=False)

    config_path = tmp_path / "data.yaml"
    config_path.write_text(
        f"target:\n"
        f"  path: {obs.as_posix()}\n"
        f"  target_column: y\n"
        f"products:\n"
        f"  - name: reflectance\n"
        f"    source: local\n"
        f"    source_path: {(tmp_path / 'product.nc').as_posix()}\n"
        f"    dataset_ids: []\n"
        f"    variables: [RRS412]\n"
        f"    feature_group: optics\n"
        f"    preprocess:\n"
        f"      interpolate_dims: [lat, lon, time]\n"
        f"matchup:\n"
        f"  lat_window: 0.06\n"
        f"  lon_window: 0.06\n"
        f"  time_window_days: 1\n"
        f"  time_threshold_days: 1\n"
        f"preprocess:\n"
        f"  time_limit: 2\n"
        f"  time_selection: centered\n"
        f"  add_cloud_land_masks: false\n"
        f"  fillna: 0.0\n",
        encoding="utf-8",
    )

    from copernicus_matchup import build_dataset, load_data_config

    config = load_data_config(config_path)
    artifacts = build_dataset(config, tmp_path / "run")

    layout = RunLayout(tmp_path / "run")
    assert layout.raw_product("reflectance").exists()
    assert layout.product_matchup("reflectance").exists()
    assert layout.targets.exists()

    assert set(artifacts) == {"target", "meta", "optics"}
    optics = xr.load_dataarray(artifacts["optics"])
    assert optics.sizes["Id"] == 3
    assert optics.sizes["time"] == 2
    assert [str(v) for v in optics["variable"].values] == ["RRS412"]


def _local_case(root: Path, processed_path: Path | None = None):
    """A local product, three observations it covers and one it does not, as a config."""
    root.mkdir(parents=True, exist_ok=True)
    lats = np.round(np.arange(40.0, 40.4, 0.05), 4)
    lons = np.round(np.arange(10.0, 10.4, 0.05), 4)
    times = pd.date_range("2020-01-01", periods=5)
    xr.Dataset(
        {"RRS412": (("time", "latitude", "longitude"),
                    np.random.default_rng(0).random((len(times), len(lats), len(lons))) + 0.1)},
        coords={"time": times, "latitude": lats, "longitude": lons},
    ).to_netcdf(root / "product.nc")
    pd.DataFrame(
        {
            "Id": [1, 2, 3, 4],
            "lat": [40.1, 40.15, 40.2, 0.0],
            "lon": [10.1, 10.15, 10.2, 0.0],
            "time": [times[2]] * 4,
            "y": [0.002, 0.004, 0.008, 0.016],
            "note": ["a", "b", "c", "d"],
        }
    ).to_csv(root / "obs.csv", index=False)
    kept = "" if processed_path is None else f"  processed_path: {processed_path.as_posix()}\n"
    (root / "data.yaml").write_text(
        f"target:\n"
        f"  path: {(root / 'obs.csv').as_posix()}\n"
        f"  target_column: y\n"
        f"{kept}"
        f"products:\n"
        f"  - name: reflectance\n"
        f"    source: local\n"
        f"    source_path: {(root / 'product.nc').as_posix()}\n"
        f"    dataset_ids: []\n"
        f"    variables: [RRS412]\n"
        f"    feature_group: optics\n"
        f"    preprocess:\n"
        f"      interpolate_dims: [lat, lon, time]\n"
        f"matchup:\n"
        f"  time_window_days: 1\n"
        f"preprocess:\n"
        f"  time_limit: 2\n"
        f"  add_cloud_land_masks: false\n"
        f"  fillna: 0.0\n",
        encoding="utf-8",
    )
    from copernicus_matchup import load_data_config

    return load_data_config(root / "data.yaml")


def test_a_processed_path_keeps_the_observations_once_and_out_of_the_run(tmp_path):
    from copernicus_matchup import TargetTransform, build_dataset, load_target

    kept = tmp_path / "data" / "processed" / "obs.csv"
    config = _local_case(tmp_path / "shared", processed_path=kept)
    log = TargetTransform(transform="log")
    artifacts = build_dataset(config, tmp_path / "run", target_transform=log)

    layout = RunLayout(tmp_path / "run")
    assert kept.exists()
    assert not layout.targets.exists()
    assert not (layout.datasets / "target.nc").exists()
    assert set(artifacts) == {"meta", "optics"}
    # The one observation no window covers is named by its Id and nothing else.
    unmatched = pd.read_csv(layout.product_unmatched("reflectance"))
    assert list(unmatched.columns) == ["Id"] and unmatched["Id"].tolist() == [4]

    # Rebuilt by Id, the target is the one the earlier layout wrote into every run.
    legacy_config = _local_case(tmp_path / "legacy")
    build_dataset(legacy_config, tmp_path / "legacy_run", target_transform=log)
    written = xr.load_dataarray(tmp_path / "legacy_run" / "datasets" / "target.nc")
    xr.testing.assert_allclose(load_target(config, tmp_path / "run", log), written)
    xr.testing.assert_allclose(load_target(legacy_config, tmp_path / "legacy_run"), written)


def test_a_processed_path_drops_the_copies_an_earlier_layout_left_in_the_run(tmp_path):
    from copernicus_matchup import build_dataset, preprocess_matchups

    legacy = _local_case(tmp_path / "case")
    build_dataset(legacy, tmp_path / "run")
    layout = RunLayout(tmp_path / "run")
    assert layout.targets.exists() and (layout.datasets / "target.nc").exists()

    legacy.target.processed_path = str(tmp_path / "data" / "processed" / "obs.csv")
    preprocess_matchups(legacy, tmp_path / "run")
    assert not layout.targets.exists()
    assert not (layout.datasets / "target.nc").exists()
    # built once, from the original file, since the run's matchups were already there
    assert Path(legacy.target.processed_path).exists()


def test_cli_builds_cubes_from_a_config_path(tmp_path, capsys):
    """The CLI is the whole package from a shell: config file in, cubes out.

    A local NetCDF product keeps the Copernicus client out of the test.
    """
    lats = np.round(np.arange(40.0, 40.4, 0.05), 4)
    lons = np.round(np.arange(10.0, 10.4, 0.05), 4)
    times = pd.date_range("2020-01-01", periods=5)
    xr.Dataset(
        {"RRS412": (("time", "latitude", "longitude"),
                    np.random.default_rng(1).random((len(times), len(lats), len(lons))) + 0.1)},
        coords={"time": times, "latitude": lats, "longitude": lons},
    ).to_netcdf(tmp_path / "product.nc")

    obs = tmp_path / "obs.csv"
    pd.DataFrame(
        {
            "Id": [1, 2, 3],
            "lat": [40.1, 40.15, 40.2],
            "lon": [10.1, 10.15, 10.2],
            "time": [times[2]] * 3,
            "y": [0.0, 0.004, 0.008],   # a zero, so the floor is exercised
        }
    ).to_csv(obs, index=False)

    config_path = tmp_path / "data.yaml"
    config_path.write_text(
        f"target:\n"
        f"  path: {obs.as_posix()}\n"
        f"  target_column: y\n"
        f"products:\n"
        f"  - name: reflectance\n"
        f"    source: local\n"
        f"    source_path: {(tmp_path / 'product.nc').as_posix()}\n"
        f"    dataset_ids: []\n"
        f"    variables: [RRS412]\n"
        f"    feature_group: optics\n"
        f"    preprocess:\n"
        f"      interpolate_dims: [lat, lon, time]\n"
        f"matchup:\n"
        f"  lat_window: 0.06\n"
        f"  lon_window: 0.06\n"
        f"  time_window_days: 1\n"
        f"  time_threshold_days: 1\n"
        f"preprocess:\n"
        f"  time_limit: 2\n"
        f"  time_selection: centered\n"
        f"  add_cloud_land_masks: false\n"
        f"  fillna: 0.0\n",
        encoding="utf-8",
    )

    from copernicus_matchup.cli import main

    run_root = tmp_path / "run"
    exit_code = main([
        "--config", str(config_path),
        "--run-root", str(run_root),
        "--target-transform", "log",
        "--target-floor-quantile", "0.01",
        "--quiet",
    ])

    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["stages"] == ["download", "matchup", "preprocess"]
    assert set(summary["datasets"]) == {"target", "meta", "optics"}

    optics = xr.load_dataarray(summary["datasets"]["optics"])
    assert optics.sizes["Id"] == 3
    # the zero target was floored, so the log is finite everywhere
    target = xr.load_dataarray(summary["datasets"]["target"])
    assert np.isfinite(target.values).all()
    assert target.attrs["target_floor_method"] == "positive_quantile"


def test_cli_can_run_a_single_stage(tmp_path, capsys):
    """--stage is what makes re-matchup-without-re-download possible."""
    obs = tmp_path / "obs.csv"
    pd.DataFrame({"Id": [1], "lat": [40.1], "lon": [10.1],
                  "time": ["2020-01-03"], "y": [0.5]}).to_csv(obs, index=False)
    config_path = tmp_path / "data.yaml"
    config_path.write_text(
        f"target:\n"
        f"  path: {obs.as_posix()}\n"
        f"  target_column: y\n"
        f"products:\n"
        f"  - name: reflectance\n"
        f"    dataset_ids: [remote-dataset]\n"
        f"    variables: [RRS412]\n",
        encoding="utf-8",
    )

    from copernicus_matchup.cli import main

    run_root = tmp_path / "run"
    assert main(["--config", str(config_path), "--run-root", str(run_root),
                 "--stage", "download", "--quiet"]) == 0

    summary = json.loads(capsys.readouterr().out)
    assert summary["stages"] == ["download"]
    assert summary["datasets"] == {}          # preprocess did not run
    assert RunLayout(run_root).remote_marker("reflectance").exists()
    assert not RunLayout(run_root).datasets.exists()


def test_artifacts_are_written_as_netcdf4_and_an_empty_meta_reads_back(tmp_path):
    """Regression: a metadata-free run used to write a meta.nc that could not be reopened.

    With no metadata columns requested the metadata array has a zero-length `variable`
    dimension. NetCDF3 allows only one unlimited dimension and only at index 0, so such
    an array written as NetCDF3 -- which is what xarray produces when it falls back to
    the scipy engine -- came back as "NetCDF: NC_UNLIMITED in the wrong index" on read.
    Fixing the format explicitly is what makes it round-trip.
    """
    run_root = tmp_path / "run"
    matchups_dir = run_root / "processed" / "matchups"
    matchups_dir.mkdir(parents=True)

    ids = list(range(1, 5))
    _per_sample_array(ids, [0.0, 1.0], ["nh4"], lambda la, lo: la + lo, n_time=2).to_dataset(
        dim="variable"
    ).to_netcdf(matchups_dir / "nutrients.nc")

    pd.DataFrame(
        {
            "Id": ids,
            "lat": [10.0 * i for i in ids],
            "lon": [10.0 * i for i in ids],
            "time": pd.date_range("2020-01-01", periods=len(ids)),
            "target": [0.5 * i for i in ids],
        }
    ).to_csv(run_root / "processed" / "targets.csv", index=False)

    config = DataConfig(
        target=TargetConfig(
            path=str(run_root / "unused.csv"),
            target_column="target",
            # the metadata-free shape the mtag configs use
            include_spatial_metadata=False,
            include_day_metadata=False,
            include_cyclic_day_metadata=False,
        ),
        products=[
            ProductSpec(
                name="nutrients", dataset_ids=["d"], variables=["nh4"], feature_group="nut",
                preprocess={"interpolate_dims": ["lat", "lon", "time"]},
            )
        ],
        preprocess=PreprocessConfig(time_limit=2, add_cloud_land_masks=False, fillna=0.0),
        regrid=RegridConfig(enabled=False),
    )

    artifacts = preprocess_matchups(config, run_root)

    # no metadata was requested, so the variable axis is empty
    meta = xr.load_dataarray(artifacts["meta"])
    assert meta.sizes["variable"] == 0
    assert meta.sizes["Id"] == len(ids)

    # every artifact is HDF5-based NETCDF4, not NetCDF3
    for name, path in artifacts.items():
        head = Path(path).read_bytes()[:4]
        assert head == b"\x89HDF", f"{name} was not written as NETCDF4 (magic {head!r})"


def test_land_from_an_l4_source_is_static_where_an_l3_source_tracks_the_weather():
    """Why the two masks must come from different product levels.

    Both arrays below describe the SAME geography: one cell of land, observed twice. The
    L3 array additionally has a water cell that happened to be clouded for every timestep
    of the second sample. Inferring land from persistence cannot tell that cell from land,
    so the L3 land mask changes between samples; the L4 array, being gap-free over water,
    gives the same land either way.

    Measured on the real archive this is the difference between 3 distinct land patterns
    across 517 single-station matchups and 302 of them.
    """
    from copernicus_matchup.features.masks import (
        get_cloud_and_land_masks, missing_mask, static_missing_mask,
    )

    def cube(values):
        return xr.DataArray(
            np.array(values, dtype=float)[:, :, :, None],
            dims=("Id", "time", "lat", "variable"),
            coords={"Id": [1, 2], "time": [0, 1], "lat": [0, 1, 2], "variable": ["v"]},
        )

    nan = np.nan
    # cell 0 is land (never seen); cell 2 is water, clouded throughout sample 2 only
    l3 = cube([[[nan, 1.0, 2.0], [nan, 1.0, 2.0]],
               [[nan, 1.0, nan], [nan, 1.0, nan]]])
    # the L4 product sees the same geography and never has a cloud gap
    l4 = cube([[[nan, 5.0, 6.0], [nan, 5.0, 6.0]],
               [[nan, 5.0, 6.0], [nan, 5.0, 6.0]]])

    _, l3_land = get_cloud_and_land_masks(l3)
    l3_land = l3_land.transpose("Id", "time", "lat", "variable").values[:, 0, :, 0]
    # the persistence heuristic calls the fully-clouded water cell land in sample 2 only
    assert l3_land[0].tolist() == [1.0, 0.0, 0.0]
    assert l3_land[1].tolist() == [1.0, 0.0, 1.0]
    assert not np.array_equal(l3_land[0], l3_land[1])

    l4_land = static_missing_mask(l4).transpose("Id", "time", "lat", "variable").values[:, 0, :, 0]
    assert l4_land[0].tolist() == [1.0, 0.0, 0.0]
    np.testing.assert_array_equal(l4_land[0], l4_land[1])     # same geography, both samples

    # and the L3 cloud mask marks every cell without a retrieval, land included, because
    # land is now somebody else's job
    cloud = missing_mask(l3).transpose("Id", "time", "lat", "variable").values[:, 0, :, 0]
    assert cloud[0].tolist() == [1.0, 0.0, 0.0]
    assert cloud[1].tolist() == [1.0, 0.0, 1.0]


def _one_row_window(cells_by_variable: dict[str, list[list[float]]]) -> xr.Dataset:
    """One sample's window, one cell high, from each variable's [cell][day] values."""
    names = list(cells_by_variable)
    values = np.stack([np.asarray(cells_by_variable[name], dtype=float) for name in names], axis=-1)
    width, days = values.shape[:2]
    return xr.DataArray(
        values[None, None],
        dims=("Id", "lat", "lon", "time", "variable"),
        coords={
            "Id": [1],
            "lat": (("Id", "lat"), [[40.0]]),
            "lon": (("Id", "lon"), [np.round(1.0 + 0.01 * np.arange(width), 2)]),
            "time": np.arange(days),
            "variable": names,
        },
    ).to_dataset(dim="variable")


def _averaging_config(product: ProductSpec) -> DataConfig:
    return DataConfig(
        target=TargetConfig(path="unused.csv", target_column="target"),
        products=[product],
        preprocess=PreprocessConfig(
            spatial_mean=True, positive_quantile=None, log_products=False, fillna=None,
            add_cloud_land_masks=False,
        ),
    )


def test_a_spatial_mean_comes_after_each_cell_is_filled_over_time():
    """Each cell is filled from its own days first, so every day is averaged over the same
    cells. A day stays missing only where no cell could be filled, and the cloud mask, taken
    before the filling, is the share of the window without a retrieval."""
    nan = np.nan
    # two cells, four days: the first cell misses day 2, and nothing is retrieved on day 4
    window = _one_row_window({"refl": [[1.0, nan, 3.0, nan], [5.0, 5.0, 5.0, nan]]})
    masks = {"add_cloud_land_masks": True, "mask_kinds": ["cloud_mask"]}
    filled = ProductSpec(name="reflectance", dataset_ids=["d"], variables=["refl"],
                         preprocess={"interpolate_dims": ["time"], **masks})
    unfilled = ProductSpec(name="reflectance", dataset_ids=["d"], variables=["refl"], preprocess=masks)

    cube = _prepare_product_array(window, filled, _averaging_config(filled))

    assert (cube.sizes["lat"], cube.sizes["lon"]) == (1, 1)
    refl = cube.sel(variable="refl").values.ravel()
    # day 2 averages the first cell's interpolated 2 with the second cell's 5
    assert refl[:3].tolist() == [3.0, 3.5, 4.0]
    # a trailing gap cannot be interpolated, so day 4 stays missing
    assert np.isnan(refl[3])
    assert cube.sel(variable="cloud_mask").values.ravel().tolist() == [0.0, 0.5, 0.0, 1.0]

    # without filling, day 2 is the mean of the one cell measured
    refl = _prepare_product_array(window, unfilled, _averaging_config(unfilled)).sel(variable="refl")
    assert refl.values.ravel()[1] == 5.0


def test_a_spatial_mean_takes_derived_channels_per_cell_and_comes_before_the_log():
    """A current's speed is the mean of the cells' speeds, not the speed of the mean
    current, and a logged channel is the log of the mean, not the mean of the logs."""
    window = _one_row_window({
        "uo": [[1.0], [-1.0]],
        "vo": [[0.0], [0.0]],
        "chl": [[1.0], [np.e ** 2]],
    })
    product = ProductSpec(
        name="p", dataset_ids=["d"], variables=["uo", "vo", "chl"],
        preprocess={
            "derived_variables": [{"name": "speed", "expression": "(uo ** 2 + vo ** 2) ** 0.5"}],
            "log": True, "exclude_from_log": ["uo", "vo", "speed"],
        },
    )

    cube = _prepare_product_array(window, product, _averaging_config(product))

    values = {name: float(cube.sel(variable=name).values.ravel()[0]) for name in ("uo", "speed", "chl")}
    assert values["uo"] == 0.0
    assert values["speed"] == 1.0
    assert np.isclose(values["chl"], np.log((1.0 + np.e ** 2) / 2))


def test_coverage_is_the_same_on_a_window_averaged_over_space():
    """So the coverage filter keeps the same samples whether or not the windows are
    averaged. Land is zero, as it is wherever the cloud mask comes from an L3 product."""
    from copernicus_matchup.features.masks import valid_water_coverage

    cloud = xr.DataArray(
        np.random.default_rng(0).integers(0, 2, (3, 4, 4, 5)).astype(np.float32),
        dims=("Id", "lat", "lon", "time"),
    )
    land = xr.zeros_like(cloud)
    averaged = [mask.mean(["lat", "lon"]).expand_dims(lat=1, lon=1) for mask in (cloud, land)]

    np.testing.assert_allclose(valid_water_coverage(*averaged), valid_water_coverage(cloud, land), rtol=1e-6)


def test_a_spatial_mean_is_set_for_every_product_and_refuses_a_regrid(tmp_path):
    target = TargetConfig(path="unused.csv", target_column="target")
    product = ProductSpec(name="p", dataset_ids=["d"], variables=["v"])

    regridded = DataConfig(
        target=target, products=[product], preprocess=PreprocessConfig(spatial_mean=True),
        regrid=RegridConfig(enabled=True, reference_group="p"),
    )
    with pytest.raises(ValueError, match="regrid.enabled: false"):
        preprocess_matchups(regridded, tmp_path)

    per_product = ProductSpec(name="p", dataset_ids=["d"], variables=["v"], preprocess={"spatial_mean": True})
    with pytest.raises(ValueError, match="top-level preprocess block"):
        preprocess_matchups(DataConfig(target=target, products=[per_product]), tmp_path)
