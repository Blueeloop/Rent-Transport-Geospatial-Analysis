import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd
import requests

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
HEADERS = {"User-Agent": "portfolio-data-project/1.0 (rent-transport-analysis)"}

QUERIES = {
    "schools": 'node["amenity"="school"]({south},{west},{north},{east});',
    "hospitals": 'node["amenity"~"hospital|clinic"]({south},{west},{north},{east});',
    "markets": 'node["amenity"="marketplace"]({south},{west},{north},{east});',
    "bus_stops": 'node["highway"="bus_stop"]({south},{west},{north},{east});',
}


def haversine_km(lat1, lon1, lat2, lon2):
    radius = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def bboxes_for_group(frame, padding_km=6.0, max_span_km=35.0):
    lat_pad = padding_km / 111.0
    mid_lat = frame["lat"].mean()
    lon_pad = padding_km / (111.0 * max(math.cos(math.radians(mid_lat)), 0.2))
    south = float(frame["lat"].min() - lat_pad)
    north = float(frame["lat"].max() + lat_pad)
    west = float(frame["lon"].min() - lon_pad)
    east = float(frame["lon"].max() + lon_pad)
    lat_span_km = (north - south) * 111.0
    lon_span_km = (east - west) * 111.0 * max(math.cos(math.radians(mid_lat)), 0.2)
    if lat_span_km <= max_span_km and lon_span_km <= max_span_km:
        return [{"south": south, "north": north, "west": west, "east": east}]
    # split into quadrants
    mid_lat_line = (south + north) / 2
    mid_lon_line = (west + east) / 2
    return [
        {"south": south, "north": mid_lat_line, "west": west, "east": mid_lon_line},
        {"south": south, "north": mid_lat_line, "west": mid_lon_line, "east": east},
        {"south": mid_lat_line, "north": north, "west": west, "east": mid_lon_line},
        {"south": mid_lat_line, "north": north, "west": mid_lon_line, "east": east},
    ]


def post_overpass(query, timeout=90):
    last_error = None
    for url in OVERPASS_URLS:
        try:
            response = requests.post(
                url,
                data=query.encode("utf-8"),
                headers={**HEADERS, "Content-Type": "text/plain"},
                timeout=timeout,
            )
            if response.status_code in {429, 502, 503, 504}:
                last_error = f"{response.status_code} {response.text[:120]}"
                time.sleep(2)
                continue
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            last_error = str(exc)
            time.sleep(2)
    raise RuntimeError(last_error or "overpass failed")


def fetch_points_for_bbox(template, bbox):
    query = "[out:json][timeout:90];(" + template.format(**bbox) + ");out body;"
    payload = post_overpass(query, timeout=120)
    points = []
    for element in payload.get("elements", []):
        if "lat" in element and "lon" in element:
            points.append((float(element["lat"]), float(element["lon"])))
    return points


def summarize_access(neighbourhoods, points, radius_km):
    counts = []
    nearest = []
    for _, row in neighbourhoods.iterrows():
        distances = [haversine_km(row["lat"], row["lon"], lat, lon) for lat, lon in points]
        counts.append(sum(distance <= radius_km for distance in distances))
        nearest.append(min(distances) if distances else None)
    return counts, nearest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/neighbourhood_geocodes.csv")
    parser.add_argument("--output", default="data/processed/neighbourhood_access.csv")
    parser.add_argument("--summary", default="outputs/amenity_summary.json")
    parser.add_argument("--radius-km", type=float, default=2.0)
    args = parser.parse_args()

    neighbourhoods = pd.read_csv(args.input)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    city_frames = []
    summary = {"radius_km": args.radius_km, "cities": {}}
    for city, group in neighbourhoods.groupby("city"):
        group = group.reset_index(drop=True).copy()
        bboxes = bboxes_for_group(group, padding_km=6.0, max_span_km=35.0)
        city_summary = {"bboxes": bboxes, "amenities": {}}
        for name, template in QUERIES.items():
            points = []
            errors = []
            for bbox in bboxes:
                try:
                    pts = fetch_points_for_bbox(template, bbox)
                    points.extend(pts)
                except Exception as exc:
                    errors.append(str(exc))
                time.sleep(1.0)
            # dedupe points
            points = list({(round(lat, 6), round(lon, 6)) for lat, lon in points})
            within, nearest = summarize_access(group, points, args.radius_km)
            col = str(args.radius_km).replace('.', '_')
            group[f"{name}_within_{col}km"] = within
            group[f"{name}_nearest_km"] = nearest
            city_summary["amenities"][name] = {
                "osm_points_in_bbox": len(points),
                "bbox_count": len(bboxes),
                "errors": errors[:2],
            }
            print(f"{city} {name}: points={len(points)} bboxes={len(bboxes)} errors={len(errors)}")
        city_frames.append(group)
        summary["cities"][city] = city_summary

    result = pd.concat(city_frames, ignore_index=True)
    result.to_csv(output, index=False)
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"saved {output} rows={len(result)}")


if __name__ == "__main__":
    main()
