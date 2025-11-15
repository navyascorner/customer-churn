from src.data import load_data
from src.config import TARGET_COL

def test_load_data_basic_shapes():
    X_train, y_train, X_test, y_test = load_data()
    assert len(X_train) > 0
    assert len(X_test) > 0
    assert X_train.shape[0] == len(y_train)
    assert X_test.shape[0] == len(y_test)

def test_target_not_in_features():
    X_train, y_train, X_test, y_test = load_data()
    assert TARGET_COL not in X_train.columns
    assert TARGET_COL not in X_test.columns

def test_no_na_in_required_columns():
    X_train, y_train, X_test, y_test = load_data()
    assert not X_train.isnull().any().any()
    assert not X_test.isnull().any().any()
    assert not y_train.isnull().any()
    assert not y_test.isnull().any()
