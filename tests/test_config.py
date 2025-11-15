from src import config

def test_paths_are_set():
    assert config.TRAIN_FILE is not None
    assert config.TEST_FILE is not None

def test_columns_cover_schema():
    all_features = set(config.num_cols) | set(config.cat_cols)
    assert config.TARGET_COL not in all_features
    assert len(all_features) > 0

def test_seed_is_int():
    assert isinstance(config.SEED, int)
