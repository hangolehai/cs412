from airbnb_experiment.verify import verify


def test_saved_outputs():
    verify('results/final_experiment', 'data/listings.csv')
