# Methodology

## Question
What explains rent variation across Lagos and Abuja neighbourhoods? (associational, not causal)

## Data sources
- Nigeria Property Centre public search pages (Lagos/Abuja flats, houses; first 12 pages per segment). Listing metadata extracted from JSON-LD ItemList blocks.
- OpenStreetMap Nominatim (neighbourhood geocoding) and Overpass API (amenity points).

## Cleaning rules
- Deduplicate by `listing_id` and URL.
- Normalize all prices to annual NGN: `ANN` as-is; `MON * 12`; `USD * 1,600` (indicative assumption, flagged).
- Drop rows with missing/invalid price, missing neighbourhood, or extreme out-of-range rents.
- Keep bedrooms missingness as median-imputed for modeling; property type inferred from category/subtype.

## Features
- `bedrooms`, `property_type`, `city`, `furnishing`
- `distance_to_center_km` (haversine to Lagos Island / Abuja CBD reference point)
- OSM amenity access within 2 km: schools, hospitals/clinics, markets, bus stops (counts + nearest-km)

## Model
- OLS: `log(annual_rent_ngn) ~ bedrooms + property_type + city + furnishing + distance_to_center_km + amenity counts`
- HC3 robust standard errors.
- Separate city models for Lagos and Abuja.

## Clustering
- KMeans (k=4) on standardized neighbourhood medians: log median rent, center distance, and amenity counts.
- Labels assigned by rent/profile rank for interpretability.

## Caveats
- Asking rents, single platform, sample window.
- Neighbourhood centroids (not parcel coordinates).
- OSM completeness varies; sparse coverage can bias amenity coefficients.
- Omitted variables (quality, security, power, road access) likely material.
