import numpy as np
from src.data import load_data
from src.model import get_rf_pipeline

def test_rf_preprocessor_runs_and_has_expected_output_shape():
    X_train, y_train, X_test, y_test = load_data()
    pipe = get_rf_pipeline()
    preprocessor = pipe.named_steps["preprocess"]
    Xt = preprocessor.fit_transform(X_train, y_train)
    assert Xt.shape[0] == X_train.shape[0]
    assert len(Xt.shape) == 2

def test_rf_pipeline_can_fit_and_predict():
    X_train, y_train, X_test, y_test = load_data()
    pipe = get_rf_pipeline()
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    assert len(y_pred) == len(y_test)
    assert set(np.unique(y_pred)).issubset({0, 1})