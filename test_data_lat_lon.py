import xarray as xr


ds = xr.open_dataset("./outputs/fcn3_member_0.zarr/", engine="zarr", consolidated=False)


# print("Raw Latitudes:", ds["lat"].values[:10])
# print("Raw Longitudes:", ds["lon"].values[:10])
print(ds.values)