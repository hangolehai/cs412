"""Data-quality and parser audit. Does not change the cleaned sample or the shared parser."""
import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from airbnb_experiment.data import engineer_features
from analysis.common import DATA_PATH, FINAL_DIR, ROOT, load_frame

OUT = ROOT / 'results' / 'analysis' / 'data_quality'
SNAPSHOT = pd.Timestamp('2026-09-19')
# Inspection mirror of the rules inside engineer_features. Listing-level flags are
# checked against engineer_features before any match table is trusted.
AMENITY_RULES = {
    'wifi': (r'wifi', None),
    'parking': (r'parking', None),
    'air_conditioning': (r'air conditioning|\bac\b', None),
    'kitchen': (r'^(?:private |shared )?kitchen(?:ette)?$', None),
    'washer': (r'\bwasher\b', None),
    'dryer': (r'\bdryer\b', r'hair dryer'),
    'pool': (r'\bpool\b', r'pool table'),
}
NEAR_MISS_KEYWORDS = {
    'wifi': ['wi-fi', 'wireless', 'internet', 'ethernet'],
    'parking': ['garage', 'driveway', 'carport'],
    'air_conditioning': ['a/c', 'cooling', 'air condition', 'ac unit', 'split'],
    'kitchen': ['kitchen', 'cooking'],
    'washer': ['wash', 'laundry'],
    'dryer': ['dry', 'laundry'],
    'pool': ['pool', 'swim'],
}
SUSPICIOUS_MATCH = {
    'washer': ['dish'],
    'dryer': ['hair'],
    'pool': ['table', 'whirlpool'],
    'kitchen': ['outdoor', 'kitchenaid'],
}


def parse_amenities(value):
    if pd.isna(value):
        return []
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        try:
            parsed = ast.literal_eval(str(value))
        except (SyntaxError, ValueError):
            return []
    return [str(item).strip().lower() for item in parsed] if isinstance(parsed, list) else []


def item_matches(item, include, exclude):
    return bool(re.search(include, item) and not (exclude and re.search(exclude, item)))


def standardized_mean_difference(left, right):
    left, right = left.dropna().astype(float), right.dropna().astype(float)
    if len(left) < 2 or len(right) < 2:
        return np.nan
    pooled = np.sqrt(((len(left) - 1) * left.var(ddof=1) + (len(right) - 1) * right.var(ddof=1)) / (len(left) + len(right) - 2))
    if pooled == 0:
        return 0.0
    return float((left.mean() - right.mean()) / pooled)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(DATA_PATH, low_memory=False)
    frame, groups, filtering = load_frame()
    price = pd.to_numeric(raw['price'].astype(str).str.replace(r'[$,]', '', regex=True), errors='coerce')
    counts = [
        len(raw), int(price.isna().sum()), int((price <= 0).sum()),
        int(((price > 0) & (price < 20)).sum()), int((price > 1500).sum()),
        int(price.between(20, 1500).sum()),
    ]
    saved = pd.read_csv(FINAL_DIR / 'filtering_log.csv')
    if counts != [8695, 1243, 0, 10, 69, 7373] or counts != saved.Rows.tolist():
        raise SystemExit(f'Filtering counts do not match the verified run: {counts}')
    pd.DataFrame({'step': saved.Step, 'rows': counts}).to_csv(OUT / 'filtering_check.csv', index=False)

    engineered_raw, _ = engineer_features(raw.copy())
    raw_counts = raw['bathrooms_text'].value_counts(dropna=False)
    retained_counts = frame['bathrooms_text'].value_counts(dropna=False)
    parsed = engineered_raw.groupby(raw['bathrooms_text'].fillna('__NA__').to_numpy(), sort=False)['bathrooms'].agg(['nunique', 'min', 'max'])
    bathroom_rows = []
    for text, count in raw_counts.items():
        key = '__NA__' if pd.isna(text) else text
        parsed_value = parsed.loc[key, 'min'] if key in parsed.index else np.nan
        bathroom_rows.append({
            'text': text, 'count_raw': int(count),
            'count_retained': int(retained_counts.get(text, 0)),
            'parsed_value': parsed_value,
            'parsed_nunique': int(parsed.loc[key, 'nunique']) if key in parsed.index else 0,
            'flag_unparsed': bool(pd.isna(parsed_value)),
            'flag_half_bath': bool(pd.notna(text) and 'half-bath' in str(text).lower()),
            'flag_zero': parsed_value == 0,
            'flag_over_10': bool(pd.notna(parsed_value) and parsed_value > 10),
        })
    bathrooms = pd.DataFrame(bathroom_rows).sort_values('count_raw', ascending=False)
    bathrooms.to_csv(OUT / 'bathrooms_parse_table.csv', index=False)
    missing_bathrooms = int(frame['bathrooms'].isna().sum())

    lists = frame['amenities'].map(parse_amenities)
    mirror = pd.DataFrame({
        f'amenity_{name}': lists.map(lambda items, inc=inc, exc=exc: int(any(item_matches(item, inc, exc) for item in items)))
        for name, (inc, exc) in AMENITY_RULES.items()
    }, index=frame.index)
    mirror['amenity_count'] = lists.map(len)
    shared_flags = [f'amenity_{name}' for name in AMENITY_RULES] + ['amenity_count']
    if not mirror[shared_flags].equals(frame[shared_flags].astype(mirror[shared_flags].dtypes)):
        mismatch = (mirror[shared_flags] != frame[shared_flags]).sum()
        raise SystemExit(f'Amenity mirror disagrees with engineer_features:\n{mismatch}')

    exploded = frame[['id']].copy()
    exploded['amenity'] = lists
    exploded = exploded.explode('amenity').dropna(subset=['amenity'])
    summaries = []
    for name, (include, exclude) in AMENITY_RULES.items():
        exploded[name] = exploded['amenity'].map(lambda item, inc=include, exc=exclude: item_matches(item, inc, exc))
        matched = exploded.loc[exploded[name], 'amenity'].value_counts().rename_axis('amenity').reset_index(name='listings_containing')
        matched.to_csv(OUT / f'amenity_matches_{name}.csv', index=False)
        keywords = NEAR_MISS_KEYWORDS[name]
        misses = []
        for amenity, count in exploded.loc[~exploded[name], 'amenity'].value_counts().items():
            if any(keyword in amenity for keyword in keywords):
                misses.append({'amenity': amenity, 'listings_containing': int(count)})
        misses = pd.DataFrame(misses)
        misses.to_csv(OUT / f'amenity_near_misses_{name}.csv', index=False)
        suspicious = matched[matched.amenity.map(lambda text: any(word in text for word in SUSPICIOUS_MATCH.get(name, [])))]
        summaries.append({
            'amenity': name,
            'listings_flagged': int(frame[f'amenity_{name}'].sum()),
            'distinct_matched_strings': int(len(matched)),
            'distinct_near_miss_strings': int(len(misses)),
            'near_miss_listing_mentions': int(misses.listings_containing.sum()) if len(misses) else 0,
            'suspicious_matched_strings': int(len(suspicious)),
            'top_near_miss': '' if misses.empty else f"{misses.iloc[0].amenity} ({int(misses.iloc[0].listings_containing)})",
        })
    pd.DataFrame(summaries).to_csv(OUT / 'amenity_audit_summary.csv', index=False)

    def amenity_status(value):
        if pd.isna(value) or str(value).strip() == '':
            return 'missing'
        if str(value).strip() == '[]':
            return 'empty_list'
        return 'present'

    raw_status = raw['amenities'].map(amenity_status)
    retained_status = frame['amenities'].map(amenity_status)
    train_ids = set(pd.read_csv(FINAL_DIR / 'train_manifest.csv').row_index)
    test_ids = set(pd.read_csv(FINAL_DIR / 'test_manifest.csv').row_index)
    empty_index = frame.index[retained_status.eq('empty_list')]
    statuses = ['missing', 'empty_list', 'present']
    absence_rows = []
    for status in statuses:
        retained_index = frame.index[retained_status.eq(status)]
        absence_rows.append({
            'status': status,
            'raw_rows': int(raw_status.eq(status).sum()),
            'retained_rows': int(len(retained_index)),
            'retained_train': int(sum(i in train_ids for i in retained_index)),
            'retained_test': int(sum(i in test_ids for i in retained_index)),
        })
    absence = pd.DataFrame(absence_rows)
    absence.to_csv(OUT / 'amenity_unknown_vs_absence.csv', index=False)

    outside = frame[
        frame.latitude.isna() | frame.longitude.isna() | frame.neighbourhood_cleansed.isna()
        | ~frame.latitude.between(41.64, 42.03) | ~frame.longitude.between(-87.95, -87.52)
    ]
    outside[['id', 'latitude', 'longitude', 'neighbourhood_cleansed']].rename_axis('row_index').reset_index().to_csv(
        OUT / 'coordinate_flags.csv', index=False)

    duplicate_ids = int(raw['id'].duplicated().sum())
    near = frame.copy()
    near['lat_r'] = near.latitude.round(4)
    near['lon_r'] = near.longitude.round(4)
    key = ['host_id', 'lat_r', 'lon_r', 'room_type', 'accommodates', 'bedrooms', 'bathrooms_text']
    near['group_id'] = near.groupby(key, dropna=False).ngroup()
    sizes = near.groupby('group_id').size()
    duplicated = near[near.group_id.isin(sizes[sizes > 1].index)].copy()
    duplicated['partition'] = np.where(duplicated.index.isin(train_ids), 'train', 'test')
    price_span = duplicated.groupby('group_id').price.nunique()
    partitions = duplicated.groupby('group_id').partition.nunique()
    duplicated['prices_differ_in_group'] = duplicated.group_id.map(price_span).gt(1)
    duplicated['spans_train_and_test'] = duplicated.group_id.map(partitions).gt(1)
    duplicated.rename_axis('row_index').reset_index()[
        ['group_id', 'row_index', 'id', 'host_id', 'price', 'partition', 'prices_differ_in_group', 'spans_train_and_test']
    ].to_csv(OUT / 'near_duplicates.csv', index=False)
    leakage_groups = int((partitions > 1).sum())
    leakage_rows = int(duplicated.spans_train_and_test.sum())

    missing_price = price.isna()
    excluded = raw.loc[missing_price].copy()
    retained_raw = raw.loc[price.between(20, 1500)].copy()
    for part in (excluded, retained_raw):
        part['last_review_days_before_snapshot'] = (SNAPSHOT - pd.to_datetime(part['last_review'], errors='coerce')).dt.days
    numeric_rows = []
    for column in ['accommodates', 'bedrooms', 'number_of_reviews', 'review_scores_rating', 'availability_365',
                   'last_review_days_before_snapshot', 'estimated_occupancy_l365d']:
        numeric_rows.append({
            'variable': column, 'kind': 'numeric',
            'retained_n': int(retained_raw[column].notna().sum()), 'retained_median': retained_raw[column].median(),
            'retained_mean': retained_raw[column].mean(),
            'excluded_n': int(excluded[column].notna().sum()), 'excluded_median': excluded[column].median(),
            'excluded_mean': excluded[column].mean(),
            'smd_excluded_minus_retained': standardized_mean_difference(excluded[column], retained_raw[column]),
        })
    share_rows = []
    for column in ['room_type', 'has_availability', 'host_is_superhost']:
        for label in sorted(set(raw[column].dropna().unique()), key=str):
            share_rows.append({
                'variable': f'{column}={label}', 'kind': 'share',
                'retained_n': int((retained_raw[column] == label).sum()),
                'retained_mean': float((retained_raw[column] == label).mean()),
                'excluded_n': int((excluded[column] == label).sum()),
                'excluded_mean': float((excluded[column] == label).mean()),
                'retained_median': np.nan, 'excluded_median': np.nan, 'smd_excluded_minus_retained': np.nan,
            })
    top_neighbourhoods = retained_raw.neighbourhood_cleansed.value_counts().head(10).index
    for label in top_neighbourhoods:
        share_rows.append({
            'variable': f'neighbourhood_cleansed={label}', 'kind': 'share_top10_retained',
            'retained_n': int((retained_raw.neighbourhood_cleansed == label).sum()),
            'retained_mean': float((retained_raw.neighbourhood_cleansed == label).mean()),
            'excluded_n': int((excluded.neighbourhood_cleansed == label).sum()),
            'excluded_mean': float((excluded.neighbourhood_cleansed == label).mean()),
            'retained_median': np.nan, 'excluded_median': np.nan, 'smd_excluded_minus_retained': np.nan,
        })
    comparison = pd.concat([pd.DataFrame(numeric_rows), pd.DataFrame(share_rows)], ignore_index=True)
    comparison.to_csv(OUT / 'missing_price_comparison.csv', index=False)

    findings = {
        'retained': len(frame), 'missing_bathrooms_retained': missing_bathrooms,
        'bathroom_texts': int(bathrooms.text.notna().sum()),
        'unparsed_texts': bathrooms.loc[bathrooms.flag_unparsed & bathrooms.text.notna(), 'text'].tolist(),
        'over_10': bathrooms.loc[bathrooms.flag_over_10, ['text', 'parsed_value', 'count_raw']].to_dict('records'),
        'half_baths': bathrooms.loc[bathrooms.flag_half_bath, ['text', 'parsed_value', 'count_raw']].to_dict('records'),
        'amenity_summary': summaries,
        'empty_amenity_lists_raw': int(raw_status.eq('empty_list').sum()),
        'empty_amenity_lists_retained': int(len(empty_index)),
        'empty_in_train': int(sum(i in train_ids for i in empty_index)),
        'empty_in_test': int(sum(i in test_ids for i in empty_index)),
        'coordinate_flags': int(len(outside)),
        'duplicate_ids': duplicate_ids,
        'near_duplicate_groups': int(duplicated.group_id.nunique()),
        'near_duplicate_rows': int(len(duplicated)),
        'near_duplicate_groups_with_different_prices': int(price_span.gt(1).sum()),
        'leakage_groups': leakage_groups, 'leakage_rows': leakage_rows,
        'excluded_last_review_missing_share': float(excluded.last_review.isna().mean()),
        'retained_last_review_missing_share': float(retained_raw.last_review.isna().mean()),
        'excluded_reviews_mean': float(excluded.number_of_reviews.mean()),
        'retained_reviews_mean': float(retained_raw.number_of_reviews.mean()),
        'reviews_smd': standardized_mean_difference(excluded.number_of_reviews, retained_raw.number_of_reviews),
        'feature_group_sizes': {name: len(nums) + len(cats) for name, (nums, cats) in groups.items()},
    }
    (OUT / 'audit_findings.json').write_text(json.dumps(findings, indent=2, default=str))
    write_report(findings, comparison)
    print(json.dumps({k: findings[k] for k in ['missing_bathrooms_retained', 'coordinate_flags', 'duplicate_ids', 'near_duplicate_groups', 'leakage_groups', 'empty_amenity_lists_retained']}, indent=2))


def write_report(findings, comparison):
    amenity_lines = '\n'.join(
        f"- `{row['amenity']}`: {row['listings_flagged']:,} retained listings flagged, "
        f"{row['distinct_near_miss_strings']} near-miss strings "
        f"({row['near_miss_listing_mentions']:,} mentions), "
        f"{row['suspicious_matched_strings']} suspicious matched strings. Top near miss: {row['top_near_miss'] or 'none'}."
        for row in findings['amenity_summary']
    )
    numeric = comparison[comparison.kind.eq('numeric')]
    numeric_lines = '\n'.join(
        f"- `{row.variable}`: retained median {row.retained_median:.2f} (n={int(row.retained_n):,}), "
        f"excluded median {row.excluded_median:.2f} (n={int(row.excluded_n):,}), "
        f"SMD excluded−retained {row.smd_excluded_minus_retained:.2f}."
        for row in numeric.itertuples()
    )
    text = f"""# Data-quality audit

Audit of the shared preprocessing on `data/listings.csv`. No parser rule and no retained row was changed. Listing-level amenity flags were checked against `engineer_features` before the match tables were saved.

## Filtering

Independent parsing of `price` reproduces the verified counts: 8,695 raw listings, 1,243 missing or unparseable prices, 0 nonpositive prices, 10 prices below $20, 69 prices above $1,500, and 7,373 retained. These match `results/final_experiment/filtering_log.csv`.

## Bathrooms

The numeric `bathrooms` column is entirely missing, so the shared parser reads `bathrooms_text`. Retained listings still missing a parsed bathroom count: **{findings['missing_bathrooms_retained']}**. Half-bath strings parse to 0.5. Shared versus private wording is discarded; that is the documented design, not a correction. Texts parsed above 10, unparsed non-missing texts, and half-bath variants are listed in `results/analysis/data_quality/bathrooms_parse_table.csv`.

Unparsed non-missing texts: {findings['unparsed_texts'] or 'none'}.
Values above 10: {findings['over_10'] or 'none'}.

The fallback runs only when the numeric column is wholly empty. A later snapshot with even one numeric bathroom value would leave the remaining text values unparsed. This snapshot is unaffected.

## Amenities

{amenity_lines}

An automated screen marks washer strings containing "dish", dryer strings containing "hair", pool strings containing "table" or "whirlpool", and kitchen strings containing "outdoor" or "kitchenaid". Suspicious matched strings are in the summary above. Near misses are strings that failed the rule but contain a related keyword (`results/analysis/data_quality/amenity_near_misses_*.csv`). They are documented and not patched.

## Unknown versus confirmed absence

Raw empty amenity lists (`[]`): {findings['empty_amenity_lists_raw']}. Retained: {findings['empty_amenity_lists_retained']} ({findings['empty_in_train']} train, {findings['empty_in_test']} test). Missing amenity values: 0. The parser maps an empty list to seven zeros and `amenity_count` 0, so "no amenity information" is not distinguished from "confirmed to have none of these amenities". Behavior was not changed.

## Coordinates and duplicates

Retained rows outside latitude 41.64–42.03 or longitude −87.95 to −87.52, or with a missing coordinate or neighbourhood: **{findings['coordinate_flags']}**.
Duplicate listing IDs: **{findings['duplicate_ids']}**.
Near-duplicate groups (same host, coordinates rounded to 4 decimals, room type, capacity, bedrooms, and bathroom text): **{findings['near_duplicate_groups']}** groups, **{findings['near_duplicate_rows']}** rows. Groups whose prices differ: {findings['near_duplicate_groups_with_different_prices']}.
Groups with at least one training row and one test row: **{findings['leakage_groups']}** ({findings['leakage_rows']} rows). A shared listing appearing on both sides can make the reused holdout look more accurate than a fully separate listing would. Rows were not removed.

## Listings excluded for a missing price

Excluded listings average {findings['excluded_reviews_mean']:.1f} reviews, versus {findings['retained_reviews_mean']:.1f} among retained listings (SMD excluded−retained {findings['reviews_smd']:.2f}). Share missing `last_review`: excluded {findings['excluded_last_review_missing_share']:.1%}, retained {findings['retained_last_review_missing_share']:.1%}. The cleaned sample under-represents listings with little review history. This is a description of who was excluded, not a claim about why the price is missing.

{numeric_lines}

Full shares are in `results/analysis/data_quality/missing_price_comparison.csv`.

## Effect on the experiment

No correction was applied. The 7,373-row sample and the shared feature definitions are unchanged.
"""
    (ROOT / 'reports' / 'data_quality_audit.md').write_text(text)


if __name__ == '__main__':
    main()
