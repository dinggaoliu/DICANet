import numpy as np
import pandas as pd
import evaluate_forecasts
from regime_rules import MA_PATTERN, market_regimes

STATES = ("High", "Medium", "Low", "Bear", "Bull")


def tabulate_regimes(predictions, prices, lookback):
    mixed = predictions[predictions.period.eq('mixed') & ~predictions.model.str.fullmatch(MA_PATTERN)]
    targets = pd.DatetimeIndex(mixed.Date.unique()).sort_values()
    assignment = market_regimes(prices, targets, lookback)
    labels = [*STATES, *(['Neutral'] if assignment.trend_state.eq('Neutral').any() else [])]
    rows = []
    for (length, model), results in mixed.groupby(['window', 'model']):
        ordered = results.sort_values('Date')
        if not targets.equals(pd.DatetimeIndex(ordered.Date)):
            raise ValueError(f'Mixed targets differ across windows or models: {length}/{model}')
        for state in labels:
            is_state = (assignment.vol_state if state in STATES[:3] else assignment.trend_state).eq(state).to_numpy()
            active = ordered.iloc[is_state]
            record = evaluate_forecasts.summarize(active.Actual, active.Predicted, active.PredSign, model) if len(active) else {
                'RMSE': np.nan, 'MAE': np.nan, 'DA': np.nan, 'n_obs': 0, 'n_DA': 0, 'correct': 0,
                'actual_positive': 0, 'actual_negative': 0, 'actual_zero': 0, 'pred_positive': 0,
                'pred_negative': 0, 'pred_zero': 0, 'pred_positive_frac': np.nan, 'pred_negative_frac': np.nan,
                'pred_zero_frac': np.nan, 'DA_CI_low': np.nan, 'DA_CI_high': np.nan, 'collapsed': False,
            }
            rows.append({'period': 'mixed', 'window': length, 'model': model, 'state': state, **record})
    by_state = evaluate_forecasts.rank(pd.DataFrame(rows), ['period', 'window', 'state'])
    by_state.loc[by_state.n_DA.eq(0), 'outcome'] = 'unavailable'
    return by_state, assignment
