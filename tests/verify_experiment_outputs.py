"""Standalone verification: python tests/verify_experiment_outputs.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airbnb_experiment.verify import verify

if __name__ == '__main__':
    print(verify('results/final_experiment', 'data/listings.csv'))
