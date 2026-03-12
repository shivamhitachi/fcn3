# # import xarray as xr
# # import numpy as np
# # import pandas as pd
# # import os
# # import zarr
# # import shutil
# #
# # # --- CONFIGURATION ---
# # INPUT_PATH = "./outputs/fcn3_member_0.zarr"
# # OUTPUT_PATH = "./outputs/fcn3_v2_fixed.zarr"
# #
# # def convert_zarr():
# #     print(f"Reading from: {INPUT_PATH}")
# #
# #     datasets = []
# #     # Standard FCN/Earth-2 variables
# #     variables = ['u10m', 'v10m', 't2m', 'sp', 'msl']
# #
# #     def get_subpath(var):
# #         p = os.path.join(INPUT_PATH, var)
# #         return p if os.path.exists(p) else None
# #
# #     # 1. LOAD VARIABLES
# #     for var in variables:
# #         path = get_subpath(var)
# #         if path:
# #             try:
# #                 # Open Raw Zarr Array
# #                 z = zarr.open(path, mode='r')
# #
# #                 if isinstance(z, zarr.Array):
# #                     print(f" - Found {var}: shape {z.shape}")
# #
# #                     data = z[:] # Load into memory
# #
# #                     # --- SHAPE FIX LOGIC ---
# #
# #                     # Case 1: The weird 4D shape (1, 25, 720, 1440)
# #                     if data.ndim == 4 and data.shape[0] == 1:
# #                         # Squeeze out the first dim -> (25, 720, 1440)
# #                         data = data[0]
# #                         dims = ('time', 'lat', 'lon')
# #
# #                     # Case 2: Standard 3D (time, lat, lon)
# #                     elif data.ndim == 3:
# #                         dims = ('time', 'lat', 'lon')
# #
# #                     # Case 3: Standard 2D (lat, lon)
# #                     elif data.ndim == 2:
# #                         dims = ('lat', 'lon')
# #
# #                     else:
# #                         print(f"   Skipping {var}: Cannot handle shape {data.shape}")
# #                         continue
# #
# #                     # # Create Xarray DataArray
# #                     # da = xr.DataArray(data, name=var, dims=dims)
# #                     # datasets.append(da.to_dataset())
# #                     # print(f"   -> Converted {var} to Xarray with dims {dims}")
# #                         # Create Xarray DataArray
# #                         da = xr.DataArray(data, name=var, dims=dims)
# #
# #                         # --- NEW METADATA LINES ---
# #                         # Calculate and attach the min/max so Earth-2 knows how to color it
# #                         da.attrs['valid_min'] = float(np.nanmin(data))
# #                         da.attrs['valid_max'] = float(np.nanmax(data))
# #                         # --------------------------
# #
# #                         datasets.append(da.to_dataset())
# #                         print(f"   -> Converted {var} to Xarray with dims {dims} (Min: {da.attrs['valid_min']:.2f}, Max: {da.attrs['valid_max']:.2f})")
# #
# #                 else:
# #                     print(f" - Warning: {var} is not a valid Zarr Array.")
# #
# #             except Exception as e:
# #                 print(f" - Warning: Could not read {var}: {e}")
# #
# #     if not datasets:
# #         print("CRITICAL: No data found!")
# #         return
# #
# #     # 2. MERGE
# #     ds = xr.merge(datasets)
# #
# #     # 3. GENERATE COORDINATES
# #     print(" - Generating Grid Coordinates...")
# #
# #     # LATITUDE: Handle 720 vs 721
# #     lat_size = ds.sizes['lat']
# #     if 'lat' not in ds.coords:
# #         if lat_size == 720:
# #             # 0.25 deg grid excluding North Pole (typical in some models)
# #             ds.coords['lat'] = np.linspace(-90, 89.75, 720)
# #         elif lat_size == 721:
# #             # Full grid
# #             ds.coords['lat'] = np.linspace(-90, 90, 721)
# #         else:
# #             # Generic fallback
# #             ds.coords['lat'] = np.linspace(-90, 90, lat_size)
# #
# #     # LONGITUDE
# #     lon_size = ds.sizes['lon']
# #     if 'lon' not in ds.coords:
# #         ds.coords['lon'] = np.linspace(0, 360, lon_size, endpoint=False)
# #
# #     # TIME: Generate real dates
# #     start_date = pd.Timestamp("2025-12-17")
# #
# #     if 'time' in ds.dims:
# #         steps = ds.sizes['time']
# #         # 6-hour intervals
# #         times = [start_date + pd.Timedelta(hours=6*i) for i in range(steps)]
# #         ds = ds.assign_coords(time=times)
# #     else:
# #         ds = ds.expand_dims(time=[start_date])
# #
# #     # 4. FINALIZE & SAVE
# #     # Ensure (time, lat, lon) order
# #     if 'time' in ds.dims:
# #         ds = ds.transpose('time', 'lat', 'lon')
# #         ds = ds.set_coords(['time', 'lat', 'lon'])
# #     else:
# #         ds = ds.set_coords(['lat', 'lon'])
# #
# #     print(f"Saving to Clean Zarr V2: {OUTPUT_PATH}")
# #     if os.path.exists(OUTPUT_PATH):
# #         shutil.rmtree(OUTPUT_PATH)
# #
# #     # Save with consolidated metadata
# #     ds.to_zarr(OUTPUT_PATH, mode='w', consolidated=True)
# #     print("Success! Conversion Complete.")
# #
# # if __name__ == "__main__":
# #     convert_zarr()
#
# import xarray as xr
# import numpy as np
# import pandas as pd
# import os
# import zarr
# import shutil
#
#
# INPUT_PATH = "./outputs/fcn3_member_0.zarr"
# OUTPUT_PATH = "./outputs/fcn3_v2_fixed.zarr"
#
# def convert_zarr():
#     print(f"Reading from: {INPUT_PATH}")
#
#     datasets = []
#     variables = ['u10m', 'v10m', 't2m', 'sp', 'msl']
#
#     def get_subpath(var):
#         p = os.path.join(INPUT_PATH, var)
#         return p if os.path.exists(p) else None
#
#     for var in variables:
#         path = get_subpath(var)
#         if path:
#             try:
#                 z = zarr.open(path, mode='r')
#
#                 if isinstance(z, zarr.Array):
#                     print(f" - Found {var}: shape {z.shape}")
#
#                     data = z[:]
#
#
#                     if data.ndim == 4 and data.shape[0] == 1:
#                         data = data[0]
#                         dims = ('time', 'lat', 'lon')
#
#                     elif data.ndim == 3:
#                         dims = ('time', 'lat', 'lon')
#
#
#                     elif data.ndim == 2:
#                         dims = ('lat', 'lon')
#
#                     else:
#                         print(f"   Skipping {var}: Cannot handle shape {data.shape}")
#                         continue
#
#                     da = xr.DataArray(data, name=var, dims=dims)
#
#
#                     da.attrs['valid_min'] = float(np.nanmin(data))
#                     da.attrs['valid_max'] = float(np.nanmax(data))
#
#                     datasets.append(da.to_dataset())
#                     print(f"   -> Converted {var} to Xarray with dims {dims} (Min: {da.attrs['valid_min']:.2f}, Max: {da.attrs['valid_max']:.2f})")
#
#                 else:
#                     print(f" - Warning: {var} is not a valid Zarr Array.")
#
#             except Exception as e:
#                 print(f" - Warning: Could not read {var}: {e}")
#
#     if not datasets:
#         print("CRITICAL: No data found!")
#         return
#
#     ds = xr.merge(datasets)
#
#     print(" - Generating Grid Coordinates...")
#
#
#     lat_size = ds.sizes['lat']
#     if 'lat' not in ds.coords:
#         if lat_size == 720:
#             ds.coords['lat'] = np.linspace(-90, 89.75, 720)
#         elif lat_size == 721:
#             ds.coords['lat'] = np.linspace(-90, 90, 721)
#         else:
#             ds.coords['lat'] = np.linspace(-90, 90, lat_size)
#
#     lon_size = ds.sizes['lon']
#     if 'lon' not in ds.coords:
#         ds.coords['lon'] = np.linspace(0, 360, lon_size, endpoint=False)
#
#
#     start_date = pd.Timestamp("2025-12-17")
#
#     if 'time' in ds.dims:
#         steps = ds.sizes['time']
#
#         times = [start_date + pd.Timedelta(hours=6*i) for i in range(steps)]
#         ds = ds.assign_coords(time=times)
#     else:
#         ds = ds.expand_dims(time=[start_date])
#
#
#     if 'time' in ds.dims:
#         ds = ds.transpose('time', 'lat', 'lon')
#         ds = ds.set_coords(['time', 'lat', 'lon'])
#     else:
#         ds = ds.set_coords(['lat', 'lon'])
#
#     print(f"Saving to Clean Zarr V2: {OUTPUT_PATH}")
#     if os.path.exists(OUTPUT_PATH):
#         shutil.rmtree(OUTPUT_PATH)
#
#
#     ds.to_zarr(OUTPUT_PATH, mode='w', consolidated=True, zarr_format=2)
#     print("Success! Conversion Complete.")
#
# if __name__ == "__main__":
#     convert_zarr()



import xarray as xr
import numpy as np
import pandas as pd
import os
import zarr
import shutil

INPUT_PATH = "./outputs/fcn3_member_0.zarr"
OUTPUT_PATH = "./outputs/fcn3_v2_fixed.zarr"

def convert_zarr():
    print(f"Reading from: {INPUT_PATH}")

    datasets = []


    ignore_list = {'lat', 'lon', 'time', 'lead_time', 'zarr.json', '.zattrs', '.zgroup', '.zmetadata'}


    variables = [
        d for d in os.listdir(INPUT_PATH)
        if os.path.isdir(os.path.join(INPUT_PATH, d)) and d not in ignore_list
    ]

    print(f"Found {len(variables)} variables to process. Starting conversion...")


    def get_subpath(var):
        p = os.path.join(INPUT_PATH, var)
        return p if os.path.exists(p) else None

    for var in variables:
        path = get_subpath(var)
        if path:
            try:
                z = zarr.open(path, mode='r')

                if isinstance(z, zarr.Array):
                    data = z[:]

                    if data.ndim == 4 and data.shape[0] == 1:
                        data = data[0]
                        dims = ('time', 'lat', 'lon')
                    elif data.ndim == 3:
                        dims = ('time', 'lat', 'lon')
                    elif data.ndim == 2:
                        dims = ('lat', 'lon')
                    else:
                        print(f"   Skipping {var}: Cannot handle shape {data.shape}")
                        continue

                    da = xr.DataArray(data, name=var, dims=dims)


                    da.attrs['valid_min'] = float(np.nanmin(data))
                    da.attrs['valid_max'] = float(np.nanmax(data))

                    datasets.append(da.to_dataset())
                    print(f" [+] Converted {var} (Min: {da.attrs['valid_min']:.2f}, Max: {da.attrs['valid_max']:.2f})")

                else:
                    print(f" - Warning: {var} is not a valid Zarr Array.")

            except Exception as e:
                print(f" - Warning: Could not read {var}: {e}")

    if not datasets:
        print("CRITICAL: No data found!")
        return

    print(f"\n - Merging all {len(datasets)} datasets... (This may take a minute)")
    ds = xr.merge(datasets)

    print(" - Generating Grid Coordinates...")

    lat_size = ds.sizes['lat']
    if 'lat' not in ds.coords:
        if lat_size == 720:
            ds.coords['lat'] = np.linspace(-90, 89.75, 720)
        elif lat_size == 721:
            ds.coords['lat'] = np.linspace(-90, 90, 721)
        else:
            ds.coords['lat'] = np.linspace(-90, 90, lat_size)

    lon_size = ds.sizes['lon']
    if 'lon' not in ds.coords:
        ds.coords['lon'] = np.linspace(0, 360, lon_size, endpoint=False)

    start_date = pd.Timestamp("2025-12-17")

    if 'time' in ds.dims:
        steps = ds.sizes['time']
        times = [start_date + pd.Timedelta(hours=6*i) for i in range(steps)]
        ds = ds.assign_coords(time=times)
    else:
        ds = ds.expand_dims(time=[start_date])

    if 'time' in ds.dims:
        ds = ds.transpose('time', 'lat', 'lon')
        ds = ds.set_coords(['time', 'lat', 'lon'])
    else:
        ds = ds.set_coords(['lat', 'lon'])

    print(f"Saving Mega-Dataset to Clean Zarr V2: {OUTPUT_PATH}")
    if os.path.exists(OUTPUT_PATH):
        shutil.rmtree(OUTPUT_PATH)


    ds.to_zarr(OUTPUT_PATH, mode='w', consolidated=True, zarr_format=2)
    print("Success! Conversion Complete. All 70+ variables are now ready for Earth-2.")

if __name__ == "__main__":
    convert_zarr()