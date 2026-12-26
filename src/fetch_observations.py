"""Step 1: download public fish sightings around Lake Simcoe from GBIF.

GBIF is a free, public database of species records (it includes iNaturalist).
Output: data/raw/observations.csv, one row per sighting, all fish species.
Yellow perch rows become our positives; the other fish are used later as
"target-group background" (places where people looked for fish).
"""
import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

API = "https://api.gbif.org/v1/"
BOX = {"decimalLatitude": "44.15,44.75", "decimalLongitude": "-79.75,-79.05"}
# Fish orders found in Ontario lakes (GBIF has no single working "all fish" key).
ORDERS = ["Perciformes", "Cypriniformes", "Esociformes", "Salmoniformes", "Siluriformes",
          "Gadiformes", "Clupeiformes", "Osmeriformes", "Lepisosteiformes", "Amiiformes",
          "Cyprinodontiformes", "Percopsiformes", "Atheriniformes", "Gasterosteiformes",
          "Acipenseriformes", "Anguilliformes", "Scorpaeniformes"]
KEEP = ["key", "species", "decimalLatitude", "decimalLongitude",
        "coordinateUncertaintyInMeters", "eventDate", "year", "month",
        "basisOfRecord", "datasetKey", "datasetName", "license"]


def get(path, **params):
    url = API + path + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def main():
    rows = []
    for order in ORDERS:
        match = get("species/match", name=order, rank="ORDER")
        if match.get("rank") != "ORDER":
            print(f"  no GBIF match for {order}, skipped")
            continue
        offset = 0
        while True:
            page = get("occurrence/search", taxonKey=match["usageKey"], hasCoordinate="true",
                       hasGeospatialIssue="false", limit=300, offset=offset, **BOX)
            rows += [{k: rec.get(k) for k in KEEP} for rec in page["results"]]
            offset += 300
            if page["endOfRecords"]:
                break
    df = pd.DataFrame(rows).drop_duplicates("key")
    out = Path(__file__).parents[1] / "data/raw/observations.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} fish records saved to {out.name}")
    print(df["species"].value_counts().head(12))


if __name__ == "__main__":
    main()
