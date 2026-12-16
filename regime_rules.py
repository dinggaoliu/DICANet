import numpy as np
import pandas as pd


MA_WINDOW = 20
MA_PATTERN = r'MA\(\d+\)'
MA_MODEL = f'MA({MA_WINDOW})'
VOL_WINDOWS = (10, 15, 20, 30)
CALIBRATION_DAYS = 252
TREND_DAYS = 60


def market_log_returns(prices):
    close = prices['Price'].astype(float)
    if not close.index.is_monotonic_increasing or close.index.has_duplicates:
        raise ValueError('Price dates must be unique and chronological')
    if not np.isfinite(close).all() or not close.gt(0).all():
        raise ValueError('Market closes must be finite and positive')
    return 100 * np.log(close / close.shift(1))


def moving_average_forecast(prices, targets, window=MA_WINDOW):
    model = f'MA({window})'
    forecast = market_log_returns(prices).rolling(window, min_periods=window).mean().shift(1)
    forecast = forecast.reindex(pd.DatetimeIndex(targets)).rename(model)
    if forecast.isna().any():
        raise ValueError(f'Insufficient price history for {model}')
    return forecast


def market_regimes(prices, targets, vol_window):
    if vol_window not in VOL_WINDOWS:
        raise ValueError(f'Volatility lookback must be in {VOL_WINDOWS}')
    target_dates = pd.DatetimeIndex(targets)
    if target_dates.empty or target_dates.has_duplicates or not target_dates.is_monotonic_increasing:
        raise ValueError('Evaluation dates must be nonempty, unique and chronological')
    close = prices['Price']
    volatility = market_log_returns(prices).rolling(vol_window, min_periods=vol_window).std(ddof=1).shift(1)
    calibration = volatility.loc[volatility.index < target_dates[0]].dropna().tail(CALIBRATION_DAYS)
    if len(calibration) != CALIBRATION_DAYS:
        raise ValueError('Insufficient pre-evaluation history to calibrate volatility thresholds')
    lower, upper = calibration.quantile([1 / 3, 2 / 3]).to_numpy()
    origin = prices.index.to_series().shift(1).reindex(target_dates)
    vol = volatility.reindex(target_dates)
    trend = (100 * np.log(close / close.shift(TREND_DAYS))).shift(1).reindex(target_dates)
    if vol.isna().any() or trend.isna().any() or origin.isna().any():
        raise ValueError('Insufficient price history for a market-state target')
    states = pd.DataFrame({
        'forecast_origin': origin,
        'volatility': vol,
        'vol_state': np.select([vol.le(lower), vol.le(upper)], ['Low', 'Medium'], default='High'),
        'trend_60_pct': trend,
        'trend_state': np.select([trend.gt(0), trend.lt(0)], ['Bull', 'Bear'], default='Neutral'),
    }, index=target_dates)
    states.attrs.update(low_cutoff=float(lower), high_cutoff=float(upper), calibration_n=len(calibration),
                        calibration_start=calibration.index[0], calibration_end=calibration.index[-1])
    return states
