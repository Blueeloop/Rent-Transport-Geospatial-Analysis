# Rent & Transport Geospatial Analysis

An observational analysis of asking-rent variation across Lagos and Abuja neighbourhoods using public property listings and OpenStreetMap amenity context.

## Business Question

What explains rent variation across Lagos and Abuja neighbourhoods?

## Stack

- **Python** (pandas, statsmodels, scikit-learn, plotly, matplotlib)
- **Public listing data** scraped from Nigeria Property Centre search pages (JSON-LD listing metadata)
- **OpenStreetMap** Overpass API for amenity counts and Nominatim for neighbourhood geocoding
- **Hedonic regression** (log annual rent) and KMeans neighbourhood clustering

## Data

- Raw listings: `data/raw/listings_raw.csv` (977 scraped rows; 508 after dedupe/cleaning).
- Clean listings: `data/processed/listings_clean.csv` (265 Abuja, 243 Lagos; 83 neighbourhoods).
- Geocodes: `data/processed/neighbourhood_geocodes.csv` (manual overrides + Nominatim + bounded fallback).
- Amenity access: `data/processed/neighbourhood_access.csv` (OSM schools, hospitals/clinics, markets, bus stops within 2 km).
- USD listings converted at an indicative `1 USD = 1,600 NGN` assumption; monthly rents annualized.

## Method

1. Scrape listing metadata (price, currency, unit, property type, bedrooms, neighbourhood slug) from public search pages.
2. Clean and normalize rents to annual NGN; deduplicate by listing ID/URL; handle annual/monthly and USD/NGN.
3. Geocode neighbourhoods and compute distance to city center (Lagos Island / Abuja CBD reference points).
4. Query OpenStreetMap Overpass for amenity points and compute within-2km counts / nearest distances.
5. Fit OLS hedonic regression on `log(annual_rent)` with HC3 robust standard errors.
6. Cluster neighbourhoods by rent level, center distance, and amenity access; produce an interactive map.

## Key Findings (associational)

- Median annual asking rent (sample): Abuja **₦10.0M**, Lagos **₦7.0M** (mix differs by neighbourhood/property type).
- Highest sampled medians: Ikoyi (₦75M), Old Ikoyi (₦60M), Banana Island (₦42.5M); Maitama (₦60M), Asokoro (₦37.5M).
- Overall hedonic model: **R² = 0.514** (n=508). City models: Abuja R²=0.733 (n=265), Lagos R²=0.431 (n=243).
- Strongest associations: bedrooms (+59% per bedroom, approx.), house vs flat (+50%), distance to center (-3.0% per km). Amenity OSM signals are sparse/noisy and should be interpreted cautiously.

## Outputs

- `outputs/analysis_summary.json` — model metrics and top coefficients
- `outputs/hedonic_coefficients.csv` — full coefficient table
- `outputs/neighbourhood_summary.csv` — neighbourhood medians and access features
- `outputs/cluster_profiles.csv` — cluster profiles
- `figures/top_neighbourhood_rents.png`
- `figures/distance_vs_rent.png`
- `figures/rent_cluster_map.html` — interactive cluster map

## Reproduce

```bash
py -3 -m pip install -r requirements.txt
py -3 src/scrape_listings.py --max-pages 12
py -3 src/clean_listings.py
py -3 src/geocode_neighbourhoods.py
py -3 src/fetch_amenities.py
py -3 src/analyze_rent.py
```

## Limitations

- **Listing bias:** asking rents from one platform; not achieved rents, not representative of all stock.
- **Geocoding:** neighbourhood-level centroids (not listing coordinates); some manual overrides/fallbacks.
- **OSM coverage:** amenity completeness varies by area; missing amenities can reflect mapping gaps, not reality.
- **Omitted variables:** building quality, security, power/water, road condition, and micro-location are unobserved.
- **Not causal:** regression coefficients are descriptive associations.

## Structure

```text
src/                scrape, clean, geocode, amenities, analysis
data/raw/           scraped listings
data/processed/     cleaned listings and geospatial features
outputs/            model/cluster summaries
figures/            charts and interactive map
docs/               methodology and data notes
```
