import numpy as np
import pandas as pd


WINDOWS = (5, 10, 15, 20, 30, 60)
KEY = ["period", "window", "model", "Date"]
SIGN_ONLY = {"Constant-positive", "Constant-negative"}


def validate(frame):
    frame = frame.copy()
    frame["Date"] = pd.to_datetime(frame.Date).dt.normalize()
    frame["window"] = frame.window.astype(int)
    if frame.duplicated(KEY).any():
        raise ValueError("Duplicate period/window/model/date")
    if not np.isfinite(frame.Actual).all() or not np.isin(frame.PredSign, [-1, 0, 1]).all():
        raise ValueError("Invalid actual or direction")
    values = frame.loc[~frame.model.isin(SIGN_ONLY)]
    if not np.isfinite(values.Predicted).all() or not np.array_equal(np.sign(values.Predicted), values.PredSign):
        raise ValueError("Invalid numeric prediction or sign")

    for (period, window), group in frame.groupby(["period", "window"]):
        first_model = group[group.model == group.model.iloc[0]]
        expected = first_model.set_index("Date").Actual.sort_index()
        for model, series in group.groupby("model"):
            actual = series.set_index("Date").Actual.sort_index()
            if not actual.index.equals(expected.index) or not np.allclose(actual, expected, atol=1e-6, rtol=1e-6):
                raise ValueError(f"Target/date mismatch: {period}/SW{window}/{model}")
    return frame.sort_values(KEY).reset_index(drop=True)


def read_prices(path):
    prices = pd.read_csv(path)
    prices["Date"] = pd.to_datetime(prices.Date).dt.normalize()
    prices = prices.sort_values("Date").set_index("Date")
    if prices.index.has_duplicates:
        raise ValueError("Duplicate price dates")
    for field in ["Price", "Open"]:
        prices[field] = pd.to_numeric(prices[field].astype(str).str.replace(",", "", regex=False), errors="raise")
    prices["previous_close"] = prices.Price.shift(1)
    prices["origin_date"] = prices.index.to_series().shift(1)
    return prices
