import ast
import json
import re
import numpy as np
import pandas as pd

def load_and_clean(path):
    raw = pd.read_csv(path, low_memory=False)
    PRICE_MIN, PRICE_MAX = 20, 1500
    
    df = raw.copy()
    if 'price' not in df.columns:
        raise ValueError("Detailed listings data with a 'price' column required. Did you download the summary listings.csv instead?")
    df['price'] = pd.to_numeric(df['price'].astype(str).str.replace(r'[$,]', '', regex=True), errors='coerce')
    
    missing_price = df['price'].isna()
    nonpositive_price = df['price'] <= 0
    below_min = (df['price'] > 0) & (df['price'] < PRICE_MIN)
    above_max = df['price'] > PRICE_MAX
    filtering_log = pd.DataFrame({
        'Step': ['Raw listings', 'Removed: missing or unparseable price', 'Removed: price <= 0',
                 f'Removed: 0 < price < ${PRICE_MIN}', f'Removed: price > ${PRICE_MAX:,}', 'Retained listings'],
        'Rows': [len(df), missing_price.sum(), nonpositive_price.sum(), below_min.sum(), above_max.sum(),
                 df['price'].between(PRICE_MIN, PRICE_MAX).sum()],
    })
    df = df.loc[df['price'].between(PRICE_MIN, PRICE_MAX)].copy()
    return df, filtering_log
    

def engineer_features(frame):
    df = frame.copy()
    base_numeric = ['accommodates', 'bedrooms', 'bathrooms', 'beds', 'number_of_reviews', 'review_scores_rating', 'minimum_nights']
    base_categorical = ['room_type', 'property_type', 'host_is_superhost']
    loc_numeric = ['latitude', 'longitude', 'distance_to_chicago_center_km']
    loc_categorical = ['neighbourhood_cleansed']
    
    # --- Bathrooms: this snapshot ships an empty `bathrooms` column; the count is only in `bathrooms_text`.
    def parse_bathrooms(text):
        if pd.isna(text):
            return np.nan
        text = str(text).lower()
        if 'half-bath' in text:
            return 0.5
        match = re.search(r'\d+(?:\.\d+)?', text)
        return float(match.group()) if match else np.nan
    
    if 'bathrooms' not in df.columns or df['bathrooms'].isna().all():
        df['bathrooms'] = df['bathrooms_text'].map(parse_bathrooms)
    
    for column in base_numeric + ['latitude', 'longitude']:
        df[column] = pd.to_numeric(df[column], errors='coerce')
    
    # --- Location: great-circle (haversine) distance to downtown Chicago.
    CHICAGO_CENTER = (41.8781, -87.6298)
    lat1, lon1 = np.radians(df['latitude']), np.radians(df['longitude'])
    lat2, lon2 = np.radians(CHICAGO_CENTER[0]), np.radians(CHICAGO_CENTER[1])
    a = np.sin((lat1 - lat2) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon1 - lon2) / 2) ** 2
    df['distance_to_chicago_center_km'] = 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    
    # --- Amenities: a JSON list of free-text strings per listing.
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
    
    # Matched per amenity item with word boundaries: plain substring matching would count
    # "dishwasher" as a washer, "hair dryer" as a dryer, and "pool table"/"whirlpool" as a pool.
    AMENITY_RULES = {
        'wifi': (r'wifi', None),
        'parking': (r'parking', None),
        'air_conditioning': (r'air conditioning|\bac\b', None),
        'kitchen': (r'^(?:private |shared )?kitchen(?:ette)?$', None),
        'washer': (r'\bwasher\b', None),
        'dryer': (r'\bdryer\b', r'hair dryer'),
        'pool': (r'\bpool\b', r'pool table'),
    }
    
    def has_amenity(items, include, exclude):
        return int(any(re.search(include, item) and not (exclude and re.search(exclude, item)) for item in items))
    
    amenity_lists = df['amenities'].map(parse_amenities)
    for feature, (include, exclude) in AMENITY_RULES.items():
        df[f'amenity_{feature}'] = amenity_lists.map(lambda items: has_amenity(items, include, exclude))
    df['amenity_count'] = amenity_lists.map(len)
    
    amenity_numeric = [f'amenity_{name}' for name in AMENITY_RULES] + ['amenity_count']
    amenity_prevalence = (df[amenity_numeric[:-1]].mean() * 100).round(1).rename('percent_of_listings')
    
    # Fail loudly rather than silently changing the research design if important columns are missing.
    required = base_numeric + base_categorical + loc_numeric + loc_categorical + amenity_numeric
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Expected fields absent: {missing}. Inspect raw.columns and adjust with documented rationale.")
    feature_sets = {
        'Baseline': (base_numeric, base_categorical),
        'Baseline + location': (base_numeric + loc_numeric, base_categorical + loc_categorical),
        'Baseline + location + amenities': (base_numeric + loc_numeric + amenity_numeric, base_categorical + loc_categorical),
    }
    
    feature_sets['Baseline + amenities'] = (base_numeric + amenity_numeric, base_categorical)
    return df, feature_sets
    
