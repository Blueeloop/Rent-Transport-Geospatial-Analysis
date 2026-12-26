import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
HEADERS = {"User-Agent": "portfolio-data-project/1.0 (rent-transport-analysis)"}

# City centers used as fallback anchors / distance reference
CITY_CENTERS = {
    "Lagos": {"lat": 6.4541, "lon": 3.3947, "label": "Lagos Island"},
    "Abuja": {"lat": 9.0765, "lon": 7.3986, "label": "Central Business District"},
}

# Manual overrides for common neighbourhoods where geocoding can be noisy
OVERRIDES = {
    ("Lagos", "lekki"): (6.4474, 3.4723),
    ("Lagos", "lekki phase 1"): (6.4502, 3.4820),
    ("Lagos", "lekki phase 2"): (6.4414, 3.5290),
    ("Lagos", "ajah"): (6.4667, 3.5667),
    ("Lagos", "ikoyi"): (6.4500, 3.4333),
    ("Lagos", "victoria island"): (6.4281, 3.4219),
    ("Lagos", "ikeja"): (6.6018, 3.3515),
    ("Lagos", "yaba"): (6.5095, 3.3711),
    ("Lagos", "surulere"): (6.4969, 3.3530),
    ("Lagos", "magodo"): (6.6170, 3.3886),
    ("Lagos", "maryland"): (6.5714, 3.3674),
    ("Lagos", "gbagada"): (6.5583, 3.3903),
    ("Lagos", "ogudu"): (6.5742, 3.3919),
    ("Lagos", "ikate"): (6.4428, 3.4887),
    ("Lagos", "osapa london"): (6.4400, 3.5100),
    ("Lagos", "chevron"): (6.4412, 3.5298),
    ("Lagos", "ikota"): (6.4490, 3.5560),
    ("Lagos", "sangotedo"): (6.4720, 3.6280),
    ("Lagos", "ogba"): (6.6327, 3.3411),
    ("Lagos", "opebi"): (6.5962, 3.3606),
    ("Lagos", "oshodi"): (6.5560, 3.3356),
    ("Abuja", "maitama district"): (9.0860, 7.4940),
    ("Abuja", "asokoro district"): (9.0430, 7.5240),
    ("Abuja", "gwarinpa"): (9.1103, 7.4114),
    ("Abuja", "wuse 2"): (9.0724, 7.4814),
    ("Abuja", "wuse"): (9.0670, 7.4670),
    ("Abuja", "garki"): (9.0310, 7.4820),
    ("Abuja", "jabi"): (9.0743, 7.4213),
    ("Abuja", "utako"): (9.0678, 7.4379),
    ("Abuja", "katampe district"): (9.1200, 7.4300),
    ("Abuja", "katampe extension"): (9.1260, 7.4270),
    ("Abuja", "guzape district"): (9.0067, 7.5078),
    ("Abuja", "life camp"): (9.0890, 7.4120),
    ("Abuja", "kubwa"): (9.1538, 7.3220),
    ("Abuja", "lokogoma district"): (8.9750, 7.4680),
    ("Abuja", "apo"): (8.9960, 7.4870),
    ("Abuja", "lugbe district"): (8.9650, 7.3670),
    ("Abuja", "kaura district"): (8.9740, 7.3690),
    ("Abuja", "wuye district"): (9.0450, 7.4500),
    ("Abuja", "mbora nbora"): (8.9770, 7.3920),
    ("Abuja", "durumi district"): (9.0160, 7.4610),
    ("Abuja", "galadimawa"): (8.9920, 7.4210),
    ("Abuja", "dawaki"): (9.1090, 7.3870),
    ("Abuja", "kado"): (9.0890, 7.4370),
    ("Abuja", "wuse 1"): (9.0580, 7.4650),
    ("Abuja", "gudu district"): (8.9980, 7.4880),
    ("Abuja", "idado district"): (8.9820, 7.4380),
    ("Abuja", "dakibiyu district"): (9.0720, 7.4220),
    ("Abuja", "jahi district"): (9.1030, 7.4430),
    ("Abuja", "mabushi district"): (9.0790, 7.4570),
    ("Abuja", "karsana district"): (9.1370, 7.3800),
    ("Abuja", "kyami district"): (8.9580, 7.2890),
    ("Abuja", "dape district"): (9.1150, 7.4420),
    ("Abuja", "kabusa district"): (8.9670, 7.4480),
    ("Abuja", "diplomatic zones"): (9.0360, 7.5120),
}


def geocode(query, session, sleep_seconds=1.0):
    params = {"q": query, "format": "json", "limit": 1, "countrycodes": "ng"}
    response = session.get(NOMINATIM_URL, params=params, headers=HEADERS, timeout=30)
    response.raise_for_status()
    data = response.json()
    time.sleep(sleep_seconds)
    if not data:
        return None
    item = data[0]
    return {
        "lat": float(item["lat"]),
        "lon": float(item["lon"]),
        "display_name": item.get("display_name"),
        "importance": item.get("importance"),
        "geocode_source": "nominatim",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/listings_clean.csv")
    parser.add_argument("--output", default="data/processed/neighbourhood_geocodes.csv")
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    listings = pd.read_csv(args.input)
    neighbourhoods = (
        listings[["city", "neighbourhood", "neighbourhood_slug"]]
        .drop_duplicates()
        .sort_values(["city", "neighbourhood"])
        .reset_index(drop=True)
    )

    output = Path(args.output)
    existing = pd.DataFrame()
    if output.exists() and not args.refresh:
        existing = pd.read_csv(output)

    session = requests.Session()
    rows = []
    for _, row in neighbourhoods.iterrows():
        city = row["city"]
        neighbourhood = str(row["neighbourhood"]).strip()
        slug = row["neighbourhood_slug"]
        key = (city, neighbourhood.lower())
        cached = existing[
            (existing["city"] == city) & (existing["neighbourhood_slug"] == slug)
        ] if len(existing) else pd.DataFrame()
        if len(cached):
            rows.append(cached.iloc[0].to_dict())
            continue

        if key in OVERRIDES:
            lat, lon = OVERRIDES[key]
            rows.append(
                {
                    "city": city,
                    "neighbourhood": neighbourhood,
                    "neighbourhood_slug": slug,
                    "lat": lat,
                    "lon": lon,
                    "display_name": f"{neighbourhood}, {city}, Nigeria (override)",
                    "importance": None,
                    "geocode_source": "manual_override",
                }
            )
            print(f"override {city} | {neighbourhood}")
            continue

        query = f"{neighbourhood}, {city}, Nigeria"
        try:
            result = geocode(query, session, sleep_seconds=args.sleep)
        except Exception as exc:
            print(f"warn geocode {query}: {exc}")
            result = None
        if result is None:
            center = CITY_CENTERS[city]
            result = {
                "lat": center["lat"],
                "lon": center["lon"],
                "display_name": f"{center['label']} fallback for {query}",
                "importance": None,
                "geocode_source": "city_center_fallback",
            }
            print(f"fallback {city} | {neighbourhood}")
        else:
            print(f"geocoded {city} | {neighbourhood}")
        rows.append(
            {
                "city": city,
                "neighbourhood": neighbourhood,
                "neighbourhood_slug": slug,
                **result,
            }
        )

    frame = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    summary = {
        "neighbourhoods": int(len(frame)),
        "manual_override": int((frame["geocode_source"] == "manual_override").sum()),
        "nominatim": int((frame["geocode_source"] == "nominatim").sum()),
        "city_center_fallback": int((frame["geocode_source"] == "city_center_fallback").sum()),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
