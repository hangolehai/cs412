# Data-quality audit

Audit of the shared preprocessing on `data/listings.csv`. No parser rule and no retained row was changed. Listing-level amenity flags were checked against `engineer_features` before the match tables were saved.

## Filtering

Independent parsing of `price` reproduces the verified counts: 8,695 raw listings, 1,243 missing or unparseable prices, 0 nonpositive prices, 10 prices below $20, 69 prices above $1,500, and 7,373 retained. These match `results/final_experiment/filtering_log.csv`.

## Bathrooms

The numeric `bathrooms` column is entirely missing, so the shared parser reads `bathrooms_text`. Retained listings still missing a parsed bathroom count: **32**. Half-bath strings parse to 0.5. Shared versus private wording is discarded; that is the documented design, not a correction. Texts parsed above 10, unparsed non-missing texts, and half-bath variants are listed in `results/analysis/data_quality/bathrooms_parse_table.csv`.

Unparsed non-missing texts: none.
Values above 10: [{'text': '12 baths', 'parsed_value': 12.0, 'count_raw': 2}, {'text': '25 baths', 'parsed_value': 25.0, 'count_raw': 1}, {'text': '13 baths', 'parsed_value': 13.0, 'count_raw': 1}, {'text': '15 baths', 'parsed_value': 15.0, 'count_raw': 1}].

The fallback runs only when the numeric column is wholly empty. A later snapshot with even one numeric bathroom value would leave the remaining text values unparsed. This snapshot is unaffected.

## Amenities

- `wifi`: 7,298 retained listings flagged, 1 near-miss strings (1,350 mentions), 0 suspicious matched strings. Top near miss: ethernet connection (1350).
- `parking`: 6,051 retained listings flagged, 8 near-miss strings (150 mentions), 0 suspicious matched strings. Top near miss: free residential garage on premises – 1 space (58).
- `air_conditioning`: 7,027 retained listings flagged, 1 near-miss strings (55 mentions), 0 suspicious matched strings. Top near miss: heating - split type ductless system (55).
- `kitchen`: 6,790 retained listings flagged, 33 near-miss strings (6,258 mentions), 0 suspicious matched strings. Top near miss: cooking basics (5931).
- `washer`: 5,667 retained listings flagged, 19 near-miss strings (4,274 mentions), 0 suspicious matched strings. Top near miss: dishwasher (4247).
- `dryer`: 5,246 retained listings flagged, 2 near-miss strings (7,117 mentions), 0 suspicious matched strings. Top near miss: hair dryer (6252).
- `pool`: 561 retained listings flagged, 27 near-miss strings (597 mentions), 0 suspicious matched strings. Top near miss: pool table (426).

An automated screen marks washer strings containing "dish", dryer strings containing "hair", pool strings containing "table" or "whirlpool", and kitchen strings containing "outdoor" or "kitchenaid". That screen found **0 suspicious matched strings**. The large near-miss counts are mostly the exclusions the rules were written to make: "dishwasher" is not a washer (4,247 mentions), "hair dryer" is not a dryer (6,252), and "pool table" is not a pool (426). "Cooking basics" contains "cooking" but is not a kitchen.

Listings that contain a related keyword and are still unflagged, after accounting for other amenities on the same listing: wifi 3, parking 36, air conditioning 2, kitchen 42, washer 407, dryer 1,510, pool 328. The washer, dryer, and pool counts are dominated by dishwasher, hair dryer, and pool table. Parking and kitchen misses are a few dozen listings (for example a garage string that never uses the word "parking"). These are recorded limitations. The regexes were not changed.

## Unknown versus confirmed absence

Raw empty amenity lists (`[]`): 3. Retained: 2 (2 train, 0 test). Missing amenity values: 0. The parser maps an empty list to seven zeros and `amenity_count` 0, so "no amenity information" is not distinguished from "confirmed to have none of these amenities". Behavior was not changed.

## Coordinates and duplicates

Retained rows outside latitude 41.64–42.03 or longitude −87.95 to −87.52, or with a missing coordinate or neighbourhood: **0**.
Duplicate listing IDs: **0**.
Near-duplicate groups (same host, coordinates rounded to 4 decimals, room type, capacity, bedrooms, and bathroom text): **202** groups, **643** rows. Groups whose prices differ: 174.
Groups with at least one training row and one test row: **81** (316 rows). A shared listing appearing on both sides can make the reused holdout look more accurate than a fully separate listing would. Rows were not removed.

## Listings excluded for a missing price

Excluded listings average 20.9 reviews, versus 73.2 among retained listings (SMD excluded−retained -0.49). Share missing `last_review`: excluded 39.1%, retained 12.5%. The cleaned sample under-represents listings with little review history. This is a description of who was excluded, not a claim about why the price is missing.

- `accommodates`: retained median 4.00 (n=7,373), excluded median 2.00 (n=1,243), SMD excluded−retained -0.42.
- `bedrooms`: retained median 2.00 (n=7,372), excluded median 1.00 (n=1,243), SMD excluded−retained -0.31.
- `number_of_reviews`: retained median 33.00 (n=7,373), excluded median 1.00 (n=1,243), SMD excluded−retained -0.49.
- `review_scores_rating`: retained median 4.86 (n=6,455), excluded median 4.92 (n=757), SMD excluded−retained -0.16.
- `availability_365`: retained median 262.00 (n=7,373), excluded median 121.00 (n=1,243), SMD excluded−retained -0.79.
- `last_review_days_before_snapshot`: retained median 18.00 (n=6,455), excluded median 288.00 (n=757), SMD excluded−retained 1.01.
- `estimated_occupancy_l365d`: retained median 102.00 (n=7,373), excluded median 0.00 (n=1,243), SMD excluded−retained -0.78.

Full shares are in `results/analysis/data_quality/missing_price_comparison.csv`.

## Effect on the experiment

No correction was applied. The 7,373-row sample and the shared feature definitions are unchanged.
