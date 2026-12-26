"""Step 3: cut the lake into ~500 m cells, compute features, attach sightings.

Outputs
  data/lake_cells.csv      every lake cell with its features (what we score)
  data/training_table.csv  only cells where somebody recorded ANY fish:
                           label 1 = yellow perch recorded, 0 = only other fish
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).parents[1]
CELL_M = 500          # cell size; no finer than the location error we accept
MAX_UNCERTAINTY = 500  # drop sightings whose location could be further off than this
MAX_SNAP = 400        # a sighting on a dock/shore may move this far to a lake cell
BLOCK_M = 5000        # big squares used later for spatial cross-validation


def to_metres(lon, lat):
    """Flat x,y in metres from the lake's SW corner (fine for an area this small)."""
    return ((np.asarray(lon) + 79.75) * 111320 * np.cos(np.radians(44.4)),
            (np.asarray(lat) - 44.15) * 111200)


def main():
    z = np.load(ROOT / "data/raw/depth_grid.npz")
    depth, (west, south, east, north) = z["depth"], z["bounds"]
    H, W = depth.shape
    dx = to_metres(west + (east - west) / W, south)[0]
    dy = to_metres(west, south + (north - south) / H)[1]
    lake = np.isfinite(depth)

    # Feature maps at pixel level. Distance to shore: metres to nearest non-lake pixel.
    shore = ndimage.distance_transform_edt(lake, sampling=(dy, dx))
    gy, gx = np.gradient(depth, dy, dx)
    slope = np.hypot(gx, gy) * 100  # metres of depth change per 100 m travelled

    r, c = np.nonzero(lake)
    x, y = to_metres(west + (c + .5) * (east - west) / W, north - (r + .5) * (north - south) / H)
    px = pd.DataFrame({"cx": (x // CELL_M).astype(int), "cy": (y // CELL_M).astype(int),
                       "depth": depth[r, c], "slope": slope[r, c], "shore": shore[r, c]})
    g = px.groupby(["cx", "cy"])
    cells = g.agg(depth_mean=("depth", "mean"), depth_min=("depth", "min"),
                  depth_max=("depth", "max"), slope_mean=("slope", "mean"),
                  dist_shore=("shore", "mean"), pixels=("depth", "size")).reset_index()
    cells = cells[cells.pixels >= 10].dropna().reset_index(drop=True)
    cells["depth_range"] = cells.depth_max - cells.depth_min
    cells["x"], cells["y"] = (cells.cx + .5) * CELL_M, (cells.cy + .5) * CELL_M
    cells["block"] = (cells.x // BLOCK_M).astype(int) * 100 + (cells.y // BLOCK_M).astype(int)

    obs = pd.read_csv(ROOT / "data/raw/observations.csv")
    def report(step):
        print(f"{step:44s} all fish {len(obs):5d}   perch {(obs.species == 'Perca flavescens').sum():4d}")
    report("downloaded")
    obs = obs[obs.species.notna() & (obs.coordinateUncertaintyInMeters <= MAX_UNCERTAINTY)]
    report(f"location known to within {MAX_UNCERTAINTY} m")
    ox, oy = to_metres(obs.decimalLongitude, obs.decimalLatitude)
    pd_, pi = cKDTree(np.c_[x, y]).query(np.c_[ox, oy])          # nearest lake pixel
    near = pd_ <= MAX_SNAP
    obs = obs[near].assign(cx=px.cx.values[pi[near]], cy=px.cy.values[pi[near]])
    obs = obs.merge(cells[["cx", "cy"]], on=["cx", "cy"])
    report("in Lake Simcoe")

    agg = (obs.assign(perch=obs.species == "Perca flavescens")
              .groupby(["cx", "cy"]).agg(perch=("perch", "max"), n_records=("perch", "size")))
    table = cells.merge(agg.reset_index(), on=["cx", "cy"])
    table["perch"] = table.perch.astype(int)
    cells.to_csv(ROOT / "data/lake_cells.csv", index=False)
    table.to_csv(ROOT / "data/training_table.csv", index=False)

    print(f"\nlake cells {len(cells)} | cells with any fish record {len(table)} "
          f"| with perch {table.perch.sum()} | 5 km blocks used {table.block.nunique()}, "
          f"with perch {table[table.perch == 1].block.nunique()}")
    f = ["depth_mean", "slope_mean", "depth_range", "dist_shore", "n_records"]
    print("\nmedians:\n", pd.DataFrame({"whole lake": cells[f[:-1]].median(),
          "other fish only": table[table.perch == 0][f].median(),
          "perch": table[table.perch == 1][f].median()}).round(2))


if __name__ == "__main__":
    main()
