import argparse
import json
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests
from lxml import html

BASE = "https://nigeriapropertycentre.com"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; portfolio-data-project/1.0)"}

SEARCH_PAGES = [
    # (city, property segment, url template)
    ("Lagos", "flats-apartments", "/for-rent/flats-apartments/lagos/showtype?page={page}"),
    ("Lagos", "houses", "/for-rent/houses/lagos/showtype?page={page}"),
    ("Abuja", "flats-apartments", "/for-rent/flats-apartments/abuja/showtype?page={page}"),
    ("Abuja", "houses", "/for-rent/houses/abuja/showtype?page={page}"),
]


def fetch(url, timeout=30):
    response = requests.get(url, headers=HEADERS, timeout=timeout)
    response.raise_for_status()
    return response


def extract_item_list(page_html):
    items = []
    for match in re.finditer(
        r'<script[^>]*type="application/ld\+json"[^>]*>(.*?)</script>',
        page_html,
        re.S,
    ):
        raw = match.group(1).strip()
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        if isinstance(obj, dict) and obj.get("@type") == "ItemList":
            for element in obj.get("itemListElement", []):
                items.append(element)
    return items


def parse_listing_url(url):
    # /for-rent/flats-apartments/mini-flats/lagos/lekki/3830454-furnished-1-bedroom-apartment
    path = url.replace(BASE, "")
    parts = [p for p in path.split("/") if p]
    result = {
        "property_category": parts[1] if len(parts) > 1 else None,
        "property_subtype": parts[2] if len(parts) > 2 else None,
        "city_slug": parts[3] if len(parts) > 3 else None,
        "neighbourhood_slug": parts[4] if len(parts) > 4 else None,
        "listing_id": None,
        "slug": None,
    }
    if len(parts) > 5:
        tail = parts[5]
        m = re.match(r"(\d+)-(.*)", tail)
        if m:
            result["listing_id"] = m.group(1)
            result["slug"] = m.group(2)
        else:
            result["slug"] = tail
    return result


def parse_bedrooms(name, slug):
    text = f"{name} {slug or ''}".lower()
    patterns = [
        (r"(\d+)\s*bedroom", 1),
        (r"(\d+)\s*bed", 1),
        (r"studio", None),
    ]
    for pattern, group in patterns:
        m = re.search(pattern, text)
        if m:
            if pattern == r"studio":
                return 0
            return int(m.group(group))
    return None


def parse_furnishing(name, slug):
    text = f"{name} {slug or ''}".lower()
    if "furnished" in text and "unfurnished" not in text and "semi" not in text:
        return "furnished"
    if "semi-furnished" in text or "semi furnished" in text:
        return "semi-furnished"
    if "unfurnished" in text:
        return "unfurnished"
    return "unknown"


def normalize_record(element, city, segment):
    url = element.get("url")
    offers = element.get("offers") or {}
    spec = offers.get("priceSpecification") or {}
    price = offers.get("price")
    currency = offers.get("priceCurrency")
    unit = spec.get("unitCode")
    parsed = parse_listing_url(url or "")
    name = element.get("name") or ""
    slug = parsed.get("slug")
    record = {
        "listing_id": parsed.get("listing_id"),
        "name": name,
        "url": url,
        "image": element.get("image"),
        "city": city,
        "search_segment": segment,
        "property_category": parsed.get("property_category"),
        "property_subtype": parsed.get("property_subtype"),
        "neighbourhood_slug": parsed.get("neighbourhood_slug"),
        "price": price,
        "currency": currency,
        "price_unit_code": unit,
        "bedrooms": parse_bedrooms(name, slug),
        "furnishing": parse_furnishing(name, slug),
        "slug": slug,
    }
    return record


def scrape(max_pages_per_search=10, sleep_seconds=1.0):
    rows = []
    seen_urls = set()
    for city, segment, template in SEARCH_PAGES:
        for page in range(1, max_pages_per_search + 1):
            url = BASE + template.format(page=page)
            try:
                response = fetch(url)
            except Exception as exc:
                print(f"warn: {url} -> {exc}")
                break
            items = extract_item_list(response.text)
            if not items:
                print(f"stop: {url} -> no items")
                break
            new_count = 0
            for item in items:
                record = normalize_record(item, city, segment)
                listing_url = record.get("url")
                if not listing_url or listing_url in seen_urls:
                    continue
                seen_urls.add(listing_url)
                rows.append(record)
                new_count += 1
            print(f"ok {city} {segment} page={page} items={len(items)} new={new_count}")
            if new_count == 0:
                break
            time.sleep(sleep_seconds)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-pages", type=int, default=10)
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--output", default="data/raw/listings_raw.csv")
    args = parser.parse_args()

    frame = scrape(max_pages_per_search=args.max_pages, sleep_seconds=args.sleep)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"saved {output} rows={len(frame)}")
    if len(frame):
        print(frame["city"].value_counts().to_dict())
        print(frame["search_segment"].value_counts().to_dict())


if __name__ == "__main__":
    main()
