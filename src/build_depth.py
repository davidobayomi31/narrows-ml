"""Step 2: turn Simcoe County's depth map into a grid of depths for Lake Simcoe.

Asking the county server for depth one point at a time is slow, so we download
ONE picture of the lake, where colour stands for depth. We then ask the server
for the true depth at one pixel of each colour, which gives a colour -> depth key.
Finally we CHECK that key on random pixels that were not used to build it.

Output: data/raw/depth_grid.npz (depth in metres, NaN = not lake).
"""
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
from scipy import ndimage

SERVICE = "https://maps.simcoe.ca/arcgis/rest/services/Public/Bathymetry_Cache/MapServer"
WEST, SOUTH, EAST, NORTH = -79.75, 44.15, -79.05, 44.60  # north edge ~ the Narrows
W, H = 1400, 900                                         # roughly 40 m x 55 m pixels
RAW = Path(__file__).parents[1] / "data/raw"


def download_image():
    q = urllib.parse.urlencode({
        "bbox": f"{WEST},{SOUTH},{EAST},{NORTH}", "bboxSR": 4326, "imageSR": 4326,
        "size": f"{W},{H}", "layers": "show:0", "format": "png32",
        "transparent": "true", "f": "image"})
    path = RAW / "bathymetry.png"
    path.write_bytes(urllib.request.urlopen(f"{SERVICE}/export?{q}", timeout=60).read())
    return (mpimg.imread(path) * 255).round().astype(int)


def pixel_to_lonlat(row, col):
    return WEST + (col + 0.5) * (EAST - WEST) / W, NORTH - (row + 0.5) * (NORTH - SOUTH) / H


def query_depth(pixel):
    """True depth (m) at one pixel, or NaN if the server has none / times out."""
    lon, lat = pixel_to_lonlat(*pixel)
    d = 0.01
    q = urllib.parse.urlencode({
        "geometry": f"{lon},{lat}", "geometryType": "esriGeometryPoint", "sr": 4326,
        "layers": "all:0", "tolerance": 1, "returnGeometry": "false", "f": "json",
        "mapExtent": f"{lon-d},{lat-d},{lon+d},{lat+d}", "imageDisplay": "400,400,96"})
    try:
        res = json.load(urllib.request.urlopen(f"{SERVICE}/identify?{q}", timeout=15))
        return -float(res["results"][0]["attributes"]["Stretch.Pixel Value"])
    except Exception:
        return np.nan


def main():
    img = download_image()
    labels, _ = ndimage.label(img[..., 3] > 0)
    lake = labels == np.bincount(labels.ravel())[1:].argmax() + 1  # biggest water body
    code = img[..., 0] * 65536 + img[..., 1] * 256 + img[..., 2]
    rng = np.random.default_rng(0)

    colours, counts = np.unique(code[lake], return_counts=True)
    probes = []
    for c in colours:
        rows, cols = np.nonzero(lake & (code == c))
        i = rng.integers(len(rows))
        probes.append((rows[i], cols[i]))
    rows, cols = np.nonzero(lake)
    pick = rng.choice(len(rows), 40, replace=False)
    checks = list(zip(rows[pick], cols[pick]))

    with ThreadPoolExecutor(6) as pool:
        answers = np.array(list(pool.map(query_depth, probes + checks)))
    key, truth = answers[:len(colours)], answers[len(colours):]

    # Colours whose lookup failed copy the depth of the most similar colour.
    rgb = np.c_[colours // 65536, colours // 256 % 256, colours % 256]
    ok = np.isfinite(key)
    for i in np.flatnonzero(~ok):
        key[i] = key[ok][np.abs(rgb[ok] - rgb[i]).sum(1).argmin()]

    depth = np.full(lake.shape, np.nan)
    depth[lake] = key[np.searchsorted(colours, code[lake])]

    err = np.abs(np.array([depth[p] for p in checks]) - truth)
    err = err[np.isfinite(err)]
    print(f"{len(colours)} colours, {ok.sum()} looked up")
    print(f"Check on {len(err)} unseen pixels: median error {np.median(err):.2f} m, "
          f"90th percentile {np.percentile(err, 90):.2f} m, worst {err.max():.2f} m")
    px_km2 = (EAST - WEST) / W * 111.32 * np.cos(np.radians(44.4)) * (NORTH - SOUTH) / H * 111.2
    print(f"Lake area {lake.sum() * px_km2:.0f} km2, depth {np.nanmin(depth):.1f} to "
          f"{np.nanmax(depth):.1f} m, mean {np.nanmean(depth):.1f} m")
    np.savez_compressed(RAW / "depth_grid.npz", depth=depth, bounds=[WEST, SOUTH, EAST, NORTH])


if __name__ == "__main__":
    main()
