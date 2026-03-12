# import os
# import numpy as np
# import asyncio
# import tensorstore as ts
#
# E2_OUTPUTS_DIR = os.getenv("E2_OUTPUTS_DIR", "outputs")
# ZARR_ROOT = os.path.join(E2_OUTPUTS_DIR, "stormcast_member_0.zarr")
#
# async def read_array(path: str):
#     # Try zarr3 first, fall back to zarr v2
#     try:
#         ds = await ts.open({'driver': 'zarr3', 'kvstore': {'driver': 'file', 'path': path}})
#     except Exception:
#         ds = await ts.open({'driver': 'zarr', 'kvstore': {'driver': 'file', 'path': path}})
#     data = await ds.read()
#     return np.asarray(data)
#
# async def main():
#     for name in ["hrrr_x", "hrrr_y"]:
#         arr_path = os.path.join(ZARR_ROOT, name)
#         if not os.path.exists(arr_path):
#             print(f"[!] {name} not found at: {arr_path}")
#             continue
#
#         arr = await read_array(arr_path)
#         arr = np.squeeze(arr)
#
#         # Unique values and counts
#         uniq, counts = np.unique(arr, return_counts=True)
#         print(f"\n{name}:")
#         print(f"- shape: {arr.shape}")
#         print(f"- dtype: {arr.dtype}")
#         print(f"- unique values: {uniq.size}")
#
#         # Show the first few unique values and counts
#         preview_n = min(10, uniq.size)
#         print("  First few (value -> count):")
#         for u, c in zip(uniq[:preview_n], counts[:preview_n]):
#             print(f"    {u} -> {c}")
#
#
#         if arr.ndim == 1:
#             diffs = np.diff(arr)
#             is_monotonic = np.all(diffs > 0) or np.all(diffs < 0)
#             print(f"- monotonic 1D axis: {is_monotonic}")
#
# asyncio.run(main())


#count x and y in api.



import requests

url = "http://127.0.0.1:8000/api/stormcast/17%20december%202025/t2m/0?ensemble_id=0&preview=false"
response = requests.get(url).json()

print(f"count of Lon (X): {len(response['lon'])}")
print(f"count of Lat (Y): {len(response['lat'])}")