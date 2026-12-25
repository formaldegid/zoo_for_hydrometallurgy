import pandas as pd
from app.data_service import prepare_data, infer_task

def test_regression_prepare():
    df = pd.DataFrame({"x": range(30), "cat": ["a", "b"]*15, "y": [i*2.0 for i in range(30)]})
    p = prepare_data(df, "y", "regression")
    assert p["X_train"].shape[1] >= 2
    assert len(p["y_test"]) > 0

def test_infer_classification():
    df = pd.DataFrame({"x": range(20), "label": ["a", "b"]*10})
    assert infer_task(df, "label") == "classification"
