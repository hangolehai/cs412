"""Execute only notebook cleaning/engineering statements, never training or writes."""
import ast
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from airbnb_experiment.data import load_and_clean, engineer_features


def notebook_reference():
    notebook = json.loads(Path('notebooks/CS412_Airbnb_Cursor_Ready.ipynb').read_text(encoding='utf-8'))
    namespace = dict(ast=ast, json=json, re=re, np=np, pd=pd,
                     raw=pd.read_csv('data/listings.csv', low_memory=False))
    for marker in ['PRICE_MIN, PRICE_MAX =', 'base_numeric =']:
        sources = [''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code' and marker in ''.join(c['source'])]
        assert len(sources) == 1
        tree = ast.parse(sources[0])
        # Remove only presentation/output expressions and final presentation loop.
        tree.body = [node for node in tree.body if not isinstance(node, ast.Expr)
                     and not (isinstance(node, ast.For) and isinstance(node.target, ast.Tuple)
                              and isinstance(node.target.elts[0], ast.Name) and node.target.elts[0].id == 'name')]
        exec(compile(tree, '<notebook preprocessing>', 'exec'), namespace)
    return namespace['df'], namespace['feature_sets']


def test_preprocessing_parity():
    reference, original_groups = notebook_reference()
    cleaned, _ = load_and_clean('data/listings.csv')
    actual, groups = engineer_features(cleaned)
    pd.testing.assert_index_equal(reference.index, actual.index)
    columns = ['price'] + list(dict.fromkeys(sum((n+c for n,c in original_groups.values()), [])))
    pd.testing.assert_frame_equal(reference[columns], actual[columns], rtol=1e-12, atol=1e-12)
    for name, spec in original_groups.items():
        assert groups[name] == spec
