import xarray as xr
import matplotlib.pyplot as plt
import sys

if len(sys.argv) < 2:
    print("Usage: python read_zarr.py /path/to/data.zarr")
    sys.exit(1)

path = sys.argv[1]

try:
    ds = xr.open_zarr(path, consolidated=True)
except Exception:
    ds = xr.open_zarr(path, consolidated=False)

print(ds)

var_name = "q50" if "q50" in ds else list(ds.data_vars)[0]
da = ds[var_name]

if "lead_time" in da.dims:
    da = da.isel(lead_time=0)

da.plot()
plt.title(f"{var_name} (lead_time=0 if exists)")
plt.savefig("quicklook.png", dpi=150)
print("Saved: quicklook.png")



