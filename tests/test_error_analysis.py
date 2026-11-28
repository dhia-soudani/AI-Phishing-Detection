import pandas as pd

from src.error_analysis import add_outcome


def test_add_outcome_covers_four_cases():
    df = pd.DataFrame({"label": [0, 0, 1, 1], "pred": [0, 1, 0, 1]})
    assert list(add_outcome(df)["outcome"]) == ["TN", "FP", "FN", "TP"]