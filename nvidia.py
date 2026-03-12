"""
StormCast Weather Forecasting Workflows
=======================================

This module provides workflows for running high-resolution regional weather forecasts
using NVIDIA's StormCast model, optionally conditioned on FourCastNet 3 (FCN3) global
forecasts.

Workflows:
    - stormcast_fcn3_workflow: Full pipeline with FCN3 global model + StormCast regional
    - stormcast_fcn3_ensemble_workflow: Multiple FCN3 ensemble members + StormCast on each
    - stormcast_gfs_workflow: StormCast using GFS data for conditioning (default)
    - stormcast_file_workflow: StormCast using pre-computed conditioning from file

Models:
    - FCN3: FourCastNet 3 global weather model (0.25� resolution, 6h timesteps)
          FCN3 is stochastic - different seeds produce different ensemble members
    - InterpModAFNO: Temporal interpolation model (6h -> 1h)
    - StormCast: High-resolution regional model for CONUS (3km resolution)

Requirements:
    - CUDA-capable GPU with sufficient memory
    - earth2studio package
    - Access to GFS/HRRR data sources
"""

import os

# Must be set BEFORE importing earth2studio
os.environ["EARTHSTUDIO_CACHE"] = "/workspace/"

from collections import OrderedDict
from datetime import datetime
from typing import Literal, Optional

import numpy as np
import torch
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

from earth2studio.data import GFS, HRRR, InferenceOutputSource
from earth2studio.io import NetCDF4Backend, XarrayBackend, ZarrBackend
from earth2studio.models.px import DiagnosticWrapper, FCN3, InterpModAFNO, StormCast
from earth2studio.models.dx import DerivedSurfacePressure
from earth2studio import run
from datetime import timedelta


def stormcast_fcn3_workflow(
        start_time: datetime,
        num_hours: int,
        output_file: str,
        fcn3_result_storage: Literal["memory", "file"] = "memory",
        device: str | torch.device = 'cuda'
) -> None:
    """
    Run StormCast regional forecast conditioned on FCN3 global forecast.

    This workflow chains FourCastNet 3 (global) -> InterpModAFNO (temporal interpolation)
    -> StormCast (regional) to produce high-resolution CONUS forecasts.

    Args:
        start_time: Forecast initialization datetime (must align with GFS/HRRR availability)
        num_hours: Forecast lead time in hours
        output_file: Path to save StormCast output (.nc for NetCDF, .zarr for Zarr)
        fcn3_result_storage: Where to store intermediate FCN3 results:
            - "memory": Keep in RAM (faster, requires more memory)
            - "file": Write to /tmp/fcn3_output.nc (slower, lower memory)
        device: PyTorch device for inference ('cuda' or 'cpu')

    Returns:
        None. Results are written to output_file.

    Example:
        >>> stormcast_fcn3_workflow(
        ...     start_time=datetime(2025, 12, 17, 0, 0),
        ...     num_hours=24,
        ...     #output_file="/workspace/forecast.nc"
                output_file="./outputs"
        ... )
    """
    # models
    ## FourCastNet 3
    fcn3_package = FCN3.load_default_package()
    print("package loaded")
    fcn3 = FCN3.load_model(fcn3_package)
    print("FCN3 model loaded")
    ## Surface pressure interpolation (needed by downstream models)
    orography_fn = fcn3_package.resolve("orography.nc")
    with xr.open_dataset(orography_fn) as ds:
        z_surface = torch.as_tensor(ds["Z"][0].values)
    z_surf_coords = OrderedDict({
        d: fcn3.input_coords()[d] for d in ["lat", "lon"]
    })
    sp_model = DerivedSurfacePressure(
        p_levels=[50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000],
        surface_geopotential=z_surface,
        surface_geopotential_coords=z_surf_coords
    )

    ## Bundle surface pressure to FCN3
    fcn3_sp = DiagnosticWrapper(px_model=fcn3, dx_model=sp_model)

    ## Temporal interpolation to 1h resolution
    fcn3_interp = InterpModAFNO.from_pretrained()
    fcn3_interp.px_model = fcn3_sp
    fcn3_interp.to(device=device)

    ## Pretrained StormCast model
    stormcast = StormCast.from_pretrained()

    # initial conditions
    gfs_ic = GFS()
    hrrr_ic = HRRR()

    # output backends
    if fcn3_result_storage == "memory":
        fcn3_results = XarrayBackend()
    else:
        fcn3_results = NetCDF4Backend("/tmp/fcn3_output.nc") # when using temporary file
    stormcast_results = NetCDF4Backend(output_file) if output_file.endswith(".nc") else ZarrBackend(output_file)

    # run interpolated FCN3
    run.deterministic([start_time], num_hours, fcn3_interp, gfs_ic, fcn3_results, device=device)

    # set StormCast to use FCN3 output
    if fcn3_result_storage == "memory":
        source = InferenceOutputSource(fcn3_results.root)
    else:
        source = InferenceOutputSource("/tmp/fcn3_output.nc") # when using temporary file
    stormcast.conditioning_data_source = source

    # run StormCast
    run.deterministic([start_time], num_hours, stormcast, hrrr_ic, stormcast_results, device=device)


def stormcast_gfs_workflow(
        start_time: datetime,
        num_hours: int,
        output_file: str,
        device: str = 'cuda'
) -> None:
    """
    Run StormCast regional forecast using default GFS conditioning.

    This simplified workflow uses StormCast's built-in GFS data source for
    large-scale conditioning, without running a separate global model.

    Args:
        start_time: Forecast initialization datetime
        num_hours: Forecast lead time in hours
        output_file: Path to save output NetCDF file
        device: PyTorch device for inference ('cuda' or 'cpu')

    Returns:
        None. Results are written to output_file.
    """
    # models
    stormcast = StormCast.from_pretrained()

    # initial conditions
    hrrr_ic = HRRR()

    # output backends
    stormcast_results = NetCDF4Backend(output_file)

    # run StormCast
    run.deterministic([start_time], num_hours, stormcast, hrrr_ic, stormcast_results, device=device)


def stormcast_file_workflow(
        start_time: datetime,
        num_hours: int,
        output_file: str,
        condition_file: str,
        device: str = 'cuda'
) -> None:
    """
    Run StormCast regional forecast using pre-computed conditioning data.

    Use this workflow when you have already generated global model output
    (e.g., from a previous FCN3 run) and want to reuse it for multiple
    StormCast experiments.

    Args:
        start_time: Forecast initialization datetime
        num_hours: Forecast lead time in hours
        output_file: Path to save output NetCDF file
        condition_file: Path to pre-computed conditioning data (NetCDF/Zarr)
        device: PyTorch device for inference ('cuda' or 'cpu')

    Returns:
        None. Results are written to output_file.
    """
    # models
    stormcast = StormCast.from_pretrained()
    source = InferenceOutputSource(condition_file)
    stormcast.conditioning_data_source = source

    # initial conditions
    hrrr_ic = HRRR()

    # output backends
    stormcast_results = NetCDF4Backend(output_file)

    # run StormCast
    run.deterministic([start_time], num_hours, stormcast, hrrr_ic, stormcast_results, device=device)


def stormcast_fcn3_ensemble_workflow(
        start_time: datetime,
        num_hours: int,
        output_dir: str,
        n_ensemble: int = 4,
        seeds: Optional[list[int]] = None,
        device: str | torch.device = 'cuda'
) -> list[str]:
    """
    Run StormCast regional forecasts conditioned on multiple FCN3 ensemble members.

    This workflow generates ensemble forecasts by:
    1. Running FCN3 multiple times with different random seeds (FCN3 is stochastic)
    2. Running StormCast conditioned on each FCN3 member's output

    Each FCN3 seed produces a different global forecast trajectory, which then
    conditions a corresponding StormCast regional forecast.

    Args:
        start_time: Forecast initialization datetime (must align with GFS/HRRR availability)
        num_hours: Forecast lead time in hours
        output_dir: Directory to save ensemble outputs. Creates files:
            - {output_dir}/fcn3_member_{i}.nc - FCN3 outputs for each member
            - {output_dir}/stormcast_member_{i}.nc - StormCast outputs for each member
        n_ensemble: Number of ensemble members to generate
        seeds: List of random seeds for FCN3. If None, uses [0, 1, 2, ..., n_ensemble-1]
        device: PyTorch device for inference ('cuda' or 'cpu')

    Returns:
        List of paths to StormCast output files.

    Example:
        >>> output_files = stormcast_fcn3_ensemble_workflow(
        ...     start_time=datetime(2025, 12, 17, 0, 0),
        ...     num_hours=24,
        # ...     output_dir="/workspace/ensemble",
                output_file="./outputs"
        ...     n_ensemble=4
        ... )
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    # Default seeds if not provided
    if seeds is None:
        seeds = list(range(n_ensemble))
    elif len(seeds) != n_ensemble:
        raise ValueError(f"Length of seeds ({len(seeds)}) must match n_ensemble ({n_ensemble})")

    # Load FCN3 model and setup (do this once)
    print("Loading FCN3 model...")
    fcn3_package = FCN3.load_default_package()
    fcn3 = FCN3.load_model(fcn3_package)

    # Surface pressure interpolation (needed by downstream models)
    orography_fn = fcn3_package.resolve("orography.nc")
    with xr.open_dataset(orography_fn) as ds:
        z_surface = torch.as_tensor(ds["Z"][0].values)
    z_surf_coords = OrderedDict({
        d: fcn3.input_coords()[d] for d in ["lat", "lon"]
    })
    sp_model = DerivedSurfacePressure(
        p_levels=[50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000],
        surface_geopotential=z_surface,
        surface_geopotential_coords=z_surf_coords
    )

    # Bundle surface pressure to FCN3
    fcn3_sp = DiagnosticWrapper(px_model=fcn3, dx_model=sp_model)

    # Temporal interpolation to 1h resolution
    fcn3_interp = InterpModAFNO.from_pretrained()
    fcn3_interp.px_model = fcn3_sp
    fcn3_interp.to(device=device)

    # Load StormCast model (do this once)
    print("Loading StormCast model...")
    stormcast = StormCast.from_pretrained()

    # Data sources
    gfs_ic = GFS()
    hrrr_ic = HRRR()

    stormcast_output_files = []

    for i, seed in enumerate(seeds):
        print(f"\n{'='*60}")
        print(f"Processing ensemble member {i+1}/{n_ensemble} (seed={seed})")
        print(f"{'='*60}")

        # Set FCN3 seed for this ensemble member
        fcn3.set_rng(seed=seed, reset=True)

        # Output paths for this member
        fcn3_output = os.path.join(output_dir, f"fcn3_member_{i}.zarr")
        stormcast_output = os.path.join(output_dir, f"stormcast_member_{i}.zarr")

        # Run FCN3 for this member
        print(f"Running FCN3 (seed={seed})...")
        fcn3_results = ZarrBackend(fcn3_output, backend_kwargs={"overwrite": True})
        run.deterministic([start_time], num_hours, fcn3_interp, gfs_ic, fcn3_results, device=device)

        # Set StormCast to use this FCN3 member's output
        source = InferenceOutputSource(fcn3_output)
        stormcast.conditioning_data_source = source

        # Run StormCast conditioned on this FCN3 member
        print(f"Running StormCast conditioned on FCN3 member {i}...")
        stormcast_results = ZarrBackend(stormcast_output, backend_kwargs={"overwrite": True})
        run.deterministic([start_time], num_hours, stormcast, hrrr_ic, stormcast_results, device=device)

        stormcast_output_files.append(stormcast_output)
        print(f"Saved StormCast output to {stormcast_output}")

    print(f"\n{'='*60}")
    print(f"Ensemble complete! Generated {n_ensemble} members.")
    print(f"StormCast outputs: {stormcast_output_files}")
    print(f"{'='*60}")

    return stormcast_output_files


def plot_wind_multi(
        data_file: str,
        time_indices: list[int],
        u_var: str = "u10m",
        v_var: str = "v10m",
        output_file: Optional[str] = None,
        extent: Optional[tuple] = None,
        quiver_density: int = 25,
        cmap: str = "viridis",
        ncols: int = 2,
        figsize_per_panel: tuple = (7, 5)
) -> plt.Figure:
    """
    Plot wind field for multiple timestamps in a single figure.

    Args:
        data_file: Path to NetCDF or Zarr file containing wind components
        time_indices: List of time indices to plot
        u_var: Variable name for U (eastward) wind component
        v_var: Variable name for V (northward) wind component
        output_file: If provided, save figure to this path
        extent: Map extent as (lon_min, lon_max, lat_min, lat_max)
        quiver_density: Subsample factor for quiver arrows
        cmap: Matplotlib colormap for wind speed
        ncols: Number of columns in subplot grid
        figsize_per_panel: Size of each panel in inches (width, height)

    Returns:
        matplotlib Figure object
    """
    # Load data with xarray (supports both NetCDF and Zarr)
    ds = xr.open_dataset(data_file)

    # Get coordinates
    if "hrrr_x" in ds.coords and "hrrr_y" in ds.coords:
        hrrr_x = ds.coords["hrrr_x"].values
        hrrr_y = ds.coords["hrrr_y"].values
        full_lat, full_lon = HRRR.grid()
        x_start = np.argmin(np.abs(HRRR.HRRR_X - hrrr_x[0]))
        x_end = np.argmin(np.abs(HRRR.HRRR_X - hrrr_x[-1])) + 1
        y_start = np.argmin(np.abs(HRRR.HRRR_Y - hrrr_y[0]))
        y_end = np.argmin(np.abs(HRRR.HRRR_Y - hrrr_y[-1])) + 1
        lat = full_lat[y_start:y_end, x_start:x_end]
        lon = full_lon[y_start:y_end, x_start:x_end]
    elif "lat" in ds.coords:
        lat = ds.coords["lat"].values
        lon = ds.coords["lon"].values
    else:
        raise KeyError("Could not find coordinate variables")

    if lat.ndim == 1:
        lon_grid, lat_grid = np.meshgrid(lon, lat)
    else:
        lat_grid, lon_grid = lat, lon

    # Get time info for titles
    if "time" in ds.coords:
        init_time = ds.coords["time"].values[0]
        # Convert numpy datetime64 to datetime
        if isinstance(init_time, np.datetime64):
            init_time = init_time.astype('datetime64[us]').astype(datetime)
    else:
        init_time = None

    # City markers
    cities = {
        'Denver': (-104.9903, 39.7392),
        'Santa Fe': (-105.9378, 35.6870),
        'Oklahoma City': (-97.5164, 35.4676),
        'Topeka': (-95.6890, 39.0489),
    }

    # Calculate grid layout
    n_panels = len(time_indices)
    nrows = (n_panels + ncols - 1) // ncols
    figsize = (figsize_per_panel[0] * ncols, figsize_per_panel[1] * nrows)

    # Create figure
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=figsize,
        subplot_kw={'projection': ccrs.PlateCarree()}
    )
    axes = np.atleast_2d(axes).flatten()

    # Get wind data for all times to compute consistent color scale
    u_all = ds[u_var].values
    v_all = ds[v_var].values
    wind_speed_all = np.sqrt(u_all**2 + v_all**2)
    vmax = np.nanpercentile(wind_speed_all, 99)
    levels = np.linspace(0, vmax, 21)

    for idx, (ax, time_idx) in enumerate(zip(axes, time_indices)):
        # Extract wind at this time
        u = u_all[0, time_idx] if u_all.ndim > 3 else u_all[time_idx]
        v = v_all[0, time_idx] if v_all.ndim > 3 else v_all[time_idx]
        wind_speed = np.sqrt(u**2 + v**2)

        # Set extent
        if extent is not None:
            ax.set_extent(extent, crs=ccrs.PlateCarree())
        else:
            ax.set_extent([lon.min(), lon.max(), lat.min(), lat.max()], crs=ccrs.PlateCarree())

        # Add map features
        ax.add_feature(cfeature.LAND, facecolor='#f0f0f0', alpha=0.3)
        ax.add_feature(cfeature.OCEAN, facecolor='#e6f3ff', alpha=0.3)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.6, edgecolor='#333333')
        ax.add_feature(cfeature.BORDERS, linewidth=0.4, linestyle='--', edgecolor='#666666')
        ax.add_feature(cfeature.STATES, linewidth=0.2, edgecolor='#999999')

        # Plot wind speed
        cf = ax.contourf(
            lon_grid, lat_grid, wind_speed,
            levels=levels, cmap=cmap,
            transform=ccrs.PlateCarree(), extend='max'
        )

        # Plot wind vectors
        skip = quiver_density
        ax.quiver(
            lon_grid[::skip, ::skip], lat_grid[::skip, ::skip],
            u[::skip, ::skip], v[::skip, ::skip],
            transform=ccrs.PlateCarree(),
            scale=300, width=0.002, color='black', alpha=0.6
        )

        # Add city markers
        for city, (city_lon, city_lat) in cities.items():
            ax.plot(city_lon, city_lat, 'ro', markersize=4, transform=ccrs.PlateCarree(), zorder=10)
            ax.text(city_lon + 0.2, city_lat + 0.2, city, fontsize=7, fontweight='bold',
                    transform=ccrs.PlateCarree(), zorder=10,
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.7, edgecolor='none'))

        # Set panel title
        if init_time is not None:
            valid_time = init_time + timedelta(hours=time_idx)
            panel_title = f"T+{time_idx}h: {valid_time.strftime('%Y-%m-%d %H:%M UTC')}"
        else:
            panel_title = f"T+{time_idx}h"
        ax.set_title(panel_title, fontsize=11, fontweight='bold')

    # Hide unused axes
    for ax in axes[n_panels:]:
        ax.set_visible(False)

    # Add colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(cf, cax=cbar_ax)
    cbar.set_label('Wind Speed (m/s)', fontsize=11)

    # Add main title
    if init_time is not None:
        fig.suptitle(f"StormCast 10m Wind Forecast - Init: {init_time.strftime('%Y-%m-%d %H:%M UTC')}",
                     fontsize=14, fontweight='bold', y=0.98)

    plt.subplots_adjust(left=0.05, right=0.9, top=0.92, bottom=0.05, wspace=0.1, hspace=0.15)

    # Save if output path provided
    if output_file is not None:
        fig.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Saved multi-panel plot to {output_file}")

    ds.close()
    return fig


if __name__ == "__main__":
    start_time = datetime(2025, 12, 17, 0, 0)
    num_hours = 24
    fcn3_result_storage = "memory"
    device = "cuda"
    seeds = [0, 1, 2, 3]
    n_ensemble = 4
    # output_dir = "/workspace/output"
    output_dir="./outputs"
    stormcast_output_files = stormcast_fcn3_ensemble_workflow(start_time, num_hours, output_dir, n_ensemble, device=device, seeds=seeds)

    # Multi-panel plot with multiple timestamps
    for i in range(n_ensemble):
        fig = plot_wind_multi(
            data_file=os.path.join(output_dir, f"stormcast_member_{i}.zarr"),
            time_indices=[0, 1, 6, 12, 18, 24],
            output_file=os.path.join(output_dir, f"wind_forecast_member_{i}.png"),
            ncols=3
        )