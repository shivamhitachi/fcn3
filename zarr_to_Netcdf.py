# import xarray as xr
#
# zarr_path = "outputs_new/stormcast_member_0.zarr"
#
#
# try:
#     ds = xr.open_zarr(zarr_path, consolidated=True)
# except Exception:
#     ds = xr.open_zarr(zarr_path, consolidated=False)
#
#
# rename_map = {}
# for src, dst in [("latitude","lat"), ("longitude","lon"), ("step","lead_time")]:
#     if src in ds.coords and dst not in ds.coords:
#         rename_map[src] = dst
# if rename_map:
#     ds = ds.rename(rename_map)
#
#
# if "lead_time" in ds.coords and "timedelta64" in str(ds["lead_time"].dtype):
#     import numpy as np
#     ds = ds.assign_coords(lead_time=(ds["lead_time"] / np.timedelta64(1, 'h')).astype("float32"))
#
#
# vars_to_keep = [v for v in ["t2m"] if v in ds.variables]
# ds_out = ds[vars_to_keep]
#
#
# for c in ["time", "lead_time", "lat", "lon"]:
#     if c not in ds.coords:
#         raise ValueError(f"Missing required coordinate '{c}' in dataset. Found: {list(ds.coords)}")
#
# #
# out_nc = "output_from_zarr.nc"
# ds_out.to_netcdf(out_nc)
# print(f"Saved NetCDF: {out_nc}")




import xarray as xr
import numpy as np

zarr_path = "outputs_new/stormcast_member_0.zarr"

try:
    ds = xr.open_zarr(zarr_path, consolidated=True)
except Exception:
    ds = xr.open_zarr(zarr_path, consolidated=False)

# Rename known standard coordinate names
rename_map = {}
for src, dst in [("latitude","lat"), ("longitude","lon"), ("step","lead_time")]:
    if src in ds.coords and dst not in ds.coords:
        rename_map[src] = dst
if rename_map:
    ds = ds.rename(rename_map)

# Convert timedelta to float hours
if "lead_time" in ds.coords and "timedelta64" in str(ds["lead_time"].dtype):
    ds = ds.assign_coords(lead_time=(ds["lead_time"] / np.timedelta64(1, 'h')).astype("float32"))

vars_to_keep = [v for v in ["t2m"] if v in ds.variables]
ds_out = ds[vars_to_keep]

# --- MODIFIED COORDINATE CHECK ---
# Check for time coords first
expected_coords = ["time", "lead_time"]

# Check which spatial coordinates exist
if "lat" in ds.coords and "lon" in ds.coords:
    expected_coords.extend(["lat", "lon"])
elif "hrrr_y" in ds.coords and "hrrr_x" in ds.coords:
    expected_coords.extend(["hrrr_y", "hrrr_x"])
else:
    print("Warning: Neither standard lat/lon nor hrrr_y/hrrr_x coordinates were found.")

for c in expected_coords:
    if c not in ds.coords:
        raise ValueError(f"Missing required coordinate '{c}' in dataset. Found: {list(ds.coords)}")

out_nc = "output_from_zarr.nc"
ds_out.to_netcdf(out_nc)
print(f"Saved NetCDF: {out_nc}")