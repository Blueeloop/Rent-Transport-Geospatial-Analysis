import argparse
from pathlib import Path

import numpy as np
import pandas as pd

USD_TO_NGN = 1600.0  # indicative conversion for listing normalization; documented as assumption


def clean_neighbourhood(slug, name, city):
    if isinstance(slug, str) and slug and not any(ch.isdigit() for ch in slug[:8]):
        # normal slug
        pass
    # fix malformed slugs like "3831488-luxury-..." by extracting location from url-like tail patterns
    if isinstance(slug, str) and slug and slug[0].isdigit():
        # try to recover nothing; will be filled from URL parse fallback
        slug = None
    if not isinstance(slug, str) or not slug:
        # try extracting from name? no reliable
        return None
    slug = slug.strip().lower()
    slug = slug.replace("-district", "")
    # common cleanups
    replacements = {
        "victoria-island-extension": "victoria-island",
        "lekki-phase-1": "lekki-phase-1",
        "lekki-phase-2": "lekki-phase-2",
        "off-allen": "allen-avenue",
        "allen": "allen-avenue",
    }
    return replacements.get(slug, slug)


def extract_neighbourhood_from_url(url):
    # /for-rent/flats-apartments/mini-flats/lagos/lekki/383...
    if not isinstance(url, str):
        return None
    parts = [p for p in url.split("/") if p]
    # expected: ..., city, neighbourhood, listing
    # find city index
    for i, p in enumerate(parts):
        if p in {"lagos", "abuja"} and i + 1 < len(parts):
            candidate = parts[i + 1]
            # if candidate looks like listing id-slug, neighbourhood missing
            if re.match(r"^\d+-", candidate):
                return None
            return candidate
    return None


import re


def annualize_price(row):
    price = row.get("price")
    if pd.isna(price):
        return np.nan
    price = float(price)
    currency = row.get("currency")
    unit = row.get("price_unit_code")
    if currency == "USD":
        price_ngn = price * USD_TO_NGN
    elif currency == "NGN":
        price_ngn = price
    else:
        return np.nan
    if unit == "ANN":
        annual = price_ngn
    elif unit == "MON":
        annual = price_ngn * 12
    else:
        # unknown; assume annual for this source but flag
        annual = price_ngn
    return annual


def property_type(row):
    cat = str(row.get("property_category") or "").lower()
    sub = str(row.get("property_subtype") or "").lower()
    name = str(row.get("name") or "").lower()
    if "house" in cat or "duplex" in sub or "terrace" in sub or "detached" in sub:
        return "house"
    if "flat" in cat or "apartment" in sub or "mini-flat" in sub or "self-contain" in sub:
        return "flat"
    if "duplex" in name or "terrace" in name or "detached" in name:
        return "house"
    return "flat"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/listings_raw.csv")
    parser.add_argument("--output", default="data/processed/listings_clean.csv")
    parser.add_argument("--summary", default="outputs/cleaning_summary.json")
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    raw_rows = len(frame)
    raw_urls = frame["url"].nunique() if "url" in frame else raw_rows

    frame["neighbourhood_slug"] = frame.apply(
        lambda r: clean_neighbourhood(r.get("neighbourhood_slug"), r.get("name"), r.get("city"))
        or extract_neighbourhood_from_url(r.get("url")),
        axis=1,
    )
    frame["neighbourhood"] = frame["neighbourhood_slug"].fillna("unknown").str.replace("-", " ").str.title()
    frame["annual_rent_ngn"] = frame.apply(annualize_price, axis=1)
    frame["property_type"] = frame.apply(property_type, axis=1)
    frame["bedrooms"] = pd.to_numeric(frame["bedrooms"], errors="coerce")
    frame["is_usd"] = frame["currency"].eq("USD")
    frame["is_monthly"] = frame["price_unit_code"].eq("MON")

    # dedupe: same listing_id can appear in multiple searches; keep first
    before_dedupe = len(frame)
    frame = frame.sort_values(["listing_id", "city", "neighbourhood_slug"]).drop_duplicates(
        subset=["listing_id"], keep="first"
    )
    # also dedupe by url
    frame = frame.drop_duplicates(subset=["url"], keep="first")

    # quality filters
    filtered = frame.copy()
    filtered = filtered[filtered["annual_rent_ngn"].notna()]
    filtered = filtered[filtered["annual_rent_ngn"].between(200_000, 200_000_000)]
    filtered = filtered[filtered["neighbourhood_slug"].notna()]
    filtered = filtered[filtered["neighbourhood_slug"] != "unknown"]
    filtered = filtered[filtered["bedrooms"].notna() | True]  # keep but flag
    # remove obvious bad parses where slug still numeric junk
    filtered = filtered[~filtered["neighbourhood_slug"].str.match(r"^\d", na=False)]

    filtered["bedrooms"] = filtered["bedrooms"].fillna(filtered.groupby("property_type")["bedrooms"].transform("median"))
    filtered["bedrooms"] = filtered["bedrooms"].fillna(filtered["bedrooms"].median())
    filtered["log_annual_rent"] = np.log1p(filtered["annual_rent_ngn"])
    filtered["price_per_bedroom"] = filtered["annual_rent_ngn"] / filtered["bedrooms"].clip(lower=1)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(output, index=False)

    summary = {
        "raw_rows": raw_rows,
        "raw_unique_urls": int(raw_urls),
        "rows_after_listing_id_dedupe": int(before_dedupe - len(frame)),
        "rows_deduped_removed": int(before_dedupe - len(frame)),
        "clean_rows": int(len(filtered)),
        "cities": filtered["city"].value_counts().to_dict(),
        "property_types": filtered["property_type"].value_counts().to_dict(),
        "furnishing": filtered["furnishing"].value_counts().to_dict(),
        "usd_listings": int(filtered["is_usd"].sum()),
        "monthly_listings": int(filtered["is_monthly"].sum()),
        "neighbourhoods": int(filtered["neighbourhood_slug"].nunique()),
        "median_annual_rent_ngn": float(filtered["annual_rent_ngn"].median()),
        "mean_annual_rent_ngn": float(filtered["annual_rent_ngn"].mean()),
        "usd_to_ngn_assumption": USD_TO_NGN,
        "output": str(output),
    }
    import json
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
