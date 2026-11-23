import numpy as np
import pandas as pd
import pytest

from airbnb_experiment.data import engineer_features, load_and_clean


def row(**overrides):
    base = {
        'accommodates': 2, 'bedrooms': 1, 'bathrooms': np.nan, 'beds': 1,
        'number_of_reviews': 0, 'review_scores_rating': 5.0, 'minimum_nights': 1,
        'room_type': 'Entire home/apt', 'property_type': 'Entire rental unit',
        'host_is_superhost': 't', 'latitude': 41.8781, 'longitude': -87.6298,
        'neighbourhood_cleansed': 'Loop', 'amenities': '[]', 'bathrooms_text': '1 bath',
    }
    base.update(overrides)
    return base


def engineered(rows):
    frame, _ = engineer_features(pd.DataFrame(rows))
    return frame


def test_bathroom_text_parser():
    frame = engineered([
        row(bathrooms_text='1 bath'),
        row(bathrooms_text='1.5 shared baths'),
        row(bathrooms_text='Half-bath'),
        row(bathrooms_text='Shared half-bath'),
        row(bathrooms_text='0 baths'),
        row(bathrooms_text=np.nan),
    ])
    assert frame.bathrooms.tolist() == pytest.approx([1, 1.5, 0.5, 0.5, 0, np.nan], nan_ok=True)


def test_numeric_bathrooms_are_kept_when_the_column_is_not_entirely_missing():
    frame = engineered([row(bathrooms=3, bathrooms_text='1 bath')])
    assert frame.bathrooms.iloc[0] == 3


def test_amenity_rules_avoid_known_false_friends():
    cases = [
        ('["Dishwasher"]', dict(wifi=0, parking=0, air_conditioning=0, kitchen=0, washer=0, dryer=0, pool=0)),
        ('["Hair dryer"]', dict(dryer=0)),
        ('["Pool table"]', dict(pool=0)),
        ('["Whirlpool refrigerator"]', dict(pool=0)),
        ('["Window AC unit"]', dict(air_conditioning=1)),
        ('["Kitchenette"]', dict(kitchen=1)),
        ('["Outdoor kitchen"]', dict(kitchen=0)),
        ('["Fast wifi – 500 Mbps"]', dict(wifi=1)),
        ('[]', dict(wifi=0, parking=0, air_conditioning=0, kitchen=0, washer=0, dryer=0, pool=0)),
    ]
    frame = engineered([row(amenities=text) for text, _ in cases])
    for index, (_, expected) in enumerate(cases):
        for name, value in expected.items():
            assert frame.iloc[index][f'amenity_{name}'] == value
    assert frame.iloc[-1].amenity_count == 0


def test_distance_is_zero_at_the_downtown_reference_point():
    frame = engineered([row()])
    assert frame.distance_to_chicago_center_km.iloc[0] == pytest.approx(0, abs=1e-8)


def test_price_filter_bounds(tmp_path):
    path = tmp_path / 'prices.csv'
    pd.DataFrame({'price': ['$19.99', '$20.00', '$1,500.00', '$1,500.01', '']}).to_csv(path, index=False)
    kept, log = load_and_clean(path)
    assert kept.price.round(2).tolist() == [20.0, 1500.0]
    assert log.Rows.tolist()[1:] == [1, 0, 1, 1, 2]
