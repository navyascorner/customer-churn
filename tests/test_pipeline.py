import numpy as np
from src.data import load_data
from src.model import get_rf_pipeline
from sklearn.metrics import f1_score

def test_rf_pipeline_reasonable_f1():
    X_train, y_train, X_test, y_test = load_data()
    pipe = get_rf_pipeline()
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    f1 = f1_score(y_test, y_pred)
    assert f1 > 0.4

def test_rf_pipeline_deterministic():
    X_train, y_train, X_test, y_test = load_data()
    pipe1 = get_rf_pipeline()
    pipe2 = get_rf_pipeline()
    pipe1.fit(X_train, y_train)
    pipe2.fit(X_train, y_train)
    y_pred1 = pipe1.predict(X_test)
    y_pred2 = pipe2.predict(X_test)
    assert np.array_equal(y_pred1, y_pred2)