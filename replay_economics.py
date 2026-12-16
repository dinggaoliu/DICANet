import gzip
from contextlib import nullcontext
import re
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd


import compliance
from forecast_io import WINDOWS, read_prices, validate
from regime_rules import MA_PATTERN, MA_WINDOW, moving_average_forecast


MAIN_PERIODS = ('covid19', 'fit55', 'ukraine', 'mixed')
TEMPORAL_PERIODS = ('mixed_extended', '2026_to_may15')
PERIODS = MAIN_PERIODS + TEMPORAL_PERIODS
REFERENCE_STRATEGIES = (*compliance.BASES, 'Constant-negative')
LOOKBACK = 60
ABS_TOL = 5e-7
SHEET_NAME = re.compile(r'(' + '|'.join(PERIODS) + r')_sw(\d+)')


@dataclass(frozen=True)
class Scenario:
    name: str = 'base'
    family: str = 'base'
    lambda_multiplier: float = 1.
    rho: float = .85
    cap: float = .30
    positive_weight: float = 1.6
    negative_weight: float = .4
    equal_share: float | None = None

    def parameters(self, reference_price):
        return compliance.Params(cost=self.lambda_multiplier * reference_price, rho=self.rho, cap=self.cap,
                                 pos=self.positive_weight, neg=self.negative_weight)

    def metadata(self, reference_price):
        params = self.parameters(reference_price)
        return {'scenario': self.name, 'family': self.family, 'P_ref': reference_price,
                'lambda_multiplier': self.lambda_multiplier, 'C_A': params.cost, 'rho': self.rho,
                'threshold': self.rho * params.cost, 'cap': self.cap, 'positive_weight': self.positive_weight,
                'negative_weight': self.negative_weight,
                'equal_share': self.equal_share if self.equal_share is not None else np.nan}


def parameter_grid():
    base = Scenario()
    yield base
    for family, attr, values in (
        ('lambda', 'lambda_multiplier', (.75, 1.25, 1.50)),
        ('rho', 'rho', (.75, 1., 1.10)),
        ('cap', 'cap', (.10, .20)),
    ):
        for value in values:
            yield replace(base, name=f'{family}_{value:.2f}', family=family, **{attr: value})
    for up, down in ((1.2, .8), (1.4, .6), (1.8, .2)):
        yield replace(base, name=f'weights_{up:.1f}_{down:.1f}', family='weights', positive_weight=up, negative_weight=down)
    for share in (0., .10, .20, .25, .30):
        yield replace(base, name=f'equal_{share:.2f}', family='equal_share', equal_share=share)


def load_predictions(path, prices, ma_window=MA_WINDOW, temporal_models=19):
    frames = []
    loaded = set()
    with pd.ExcelFile(path) as book:
        for name in book.sheet_names:
            match = SHEET_NAME.fullmatch(name)
            if not match:
                continue
            period, length = match[1], int(match[2])
            data = pd.read_excel(book, sheet_name=name).rename(columns={'True': 'Actual'})
            data['Date'] = pd.to_datetime(data.Date).dt.normalize()
            if data.Date.duplicated().any() or not data.Date.is_monotonic_increasing:
                raise ValueError(f'Forecast target dates must be unique and chronological in {name}')
            market = prices.reindex(data.Date)
            returns = 100 * np.log(market.Price / market.previous_close)
            if not np.allclose(returns, data.Actual, atol=2e-10, rtol=0):
                raise ValueError(f'Forecast targets do not match market prices in {name}')
            moving_averages = [column for column in data if re.fullmatch(MA_PATTERN, str(column))]
            if period in MAIN_PERIODS:
                expected_ma = moving_average_forecast(prices, data.Date, ma_window)
                if moving_averages != [expected_ma.name]:
                    raise ValueError(f'{name} must contain exactly one active average, {expected_ma.name}')
                if not np.allclose(data[expected_ma.name], expected_ma, atol=2e-12, rtol=0):
                    raise ValueError(f'{expected_ma.name} does not match returns through the origin in {name}')
            elif moving_averages:
                raise ValueError(f'Temporal workbook sheet {name} unexpectedly contains a moving-average comparator')
            if period in TEMPORAL_PERIODS and "Chronos" in data:
                data = data.rename(columns={"Chronos": "Chronos (LSTM proxy, seed 42)"})
            values = data.melt(id_vars=['Date', 'Actual'], var_name='model', value_name='Predicted')
            values['model'] = values.model.str.removesuffix(' [sign]')
            if period in TEMPORAL_PERIODS and (values.model.nunique() != temporal_models or values.model.eq('Chronos').any()):
                raise ValueError(f'{name} must contain {temporal_models} complete Temporal forecast columns; use the explicit label for the LSTM proxy')
            values['PredSign'] = np.sign(values.Predicted)
            frames.append(values.assign(period=period, window=length))
            loaded.add((period, length))
    expected = {(period, length) for period in PERIODS for length in WINDOWS}
    if loaded != expected:
        raise ValueError(f'Prediction worksheets differ from expected combinations: {loaded ^ expected}')
    return validate(pd.concat(frames, ignore_index=True))


def calibrate(prices, predictions):
    parameters, samples = [], []
    for period, group in predictions.groupby('period', sort=False):
        first = group.Date.min()
        scope = 'main' if period in MAIN_PERIODS else 'temporal_exploratory'
        history = prices.loc[prices.index < first, 'Price'].tail(LOOKBACK)
        signal = prices.loc[first, 'origin_date']
        if (len(history) != LOOKBACK or not history.index[-1] == signal or
                not history.notna().all() or not history.gt(0).all()):
            raise ValueError(f'Invalid pre-test price history for {period}')
        ref = float(history.median())
        parameters.append({'period': period, 'scope': scope, 'first_target_date': first, 'first_signal_date': signal,
                           'calibration_start_date': history.index[0], 'calibration_end_date': history.index[-1],
                           'calibration_n': len(history), 'P_ref': ref, 'base_C_A': ref})
        samples.append(history.rename('Close').rename_axis('date').reset_index().assign(period=period, scope=scope))
    return pd.DataFrame(parameters).set_index('period').loc[list(PERIODS)].reset_index(), pd.concat(samples)


def purchase_path(sign, known, params, kind, equal_share):
    hist = compliance.purchase_schedule(sign, known, params, kind)
    q = hist.resolved.to_numpy()
    if equal_share is None:
        fraction = hist.abatement_fraction.to_numpy()
        abatement = hist.abatement.to_numpy()
    else:


        fraction = np.full(len(q), equal_share)
        abatement = q * equal_share
    allowances = q - abatement
    total_q, total_a = q.sum(), abatement.sum()
    if (abs(params.Q - total_q) > ABS_TOL or total_a > params.Q * params.cap + ABS_TOL or
            np.any(q < -ABS_TOL) or np.any(abatement < -ABS_TOL) or np.any(allowances < -ABS_TOL)):
        raise ValueError('Quantity or abatement-cap reconciliation failed')
    if equal_share is not None and abs(total_a - equal_share * params.Q) > ABS_TOL:
        raise ValueError('Equal-share abatement does not match the mandated total')
    return {'progress_weight': hist.progress_weight.to_numpy(), 'abatement_fraction': fraction,
            'resolved': q, 'abatement': abatement, 'allowances': allowances,
            'remaining': hist.remaining.to_numpy()}


def decompose_cost(path, price, params):
    a, e, q = path['abatement'], path['allowances'], path['resolved']
    allowance_cost = e * price
    abatement_cost = a * params.cost
    cost = allowance_cost + abatement_cost
    avg = float(np.mean(price))
    sum_allowance_cost = float(allowance_cost.sum())
    sum_abatement_cost = float(abatement_cost.sum())
    sum_e, sum_a = float(e.sum()), float(a.sum())
    quantity = sum_a * (params.cost - avg)
    timing = float(np.dot(e, price - avg))
    total = float(cost.sum())
    residual = total - (params.Q * avg + quantity + timing)
    if abs(residual) > ABS_TOL or abs(total - sum_allowance_cost - sum_abatement_cost) > ABS_TOL:
        raise ValueError('Cost decomposition failed')
    result = {'total_cost': total, 'allowance_cost': sum_allowance_cost, 'abatement_cost': sum_abatement_cost,
              'abatement_units': sum_a, 'allowance_units': sum_e, 'abatement_share': sum_a / params.Q,
              'average_allowance_price': sum_allowance_cost / sum_e if sum_e else np.nan,
              'mean_execution_price': avg, 'quantity_component': quantity, 'timing_component': timing,
              'uniform_zero_cost': params.Q * avg, 'terminal_remaining': params.Q - q.sum(),
              'reconciliation_residual': residual}
    return result, {'allowance_cost': allowance_cost, 'abatement_cost': abatement_cost, 'day_cost': cost}


def reference_breakdown(costs, equal_share):
    by_model = costs.set_index('model')
    records = []
    for benchmark in REFERENCE_STRATEGIES:
        ref = by_model.loc[benchmark]
        savings = ref.total_cost - costs.total_cost
        timing = ref.timing_component - costs.timing_component
        quantity = ref.quantity_component - costs.quantity_component
        err = savings - timing - quantity
        if not np.allclose(err, 0., atol=ABS_TOL, rtol=0.) or (equal_share is not None and
                not np.allclose(quantity, 0., atol=ABS_TOL, rtol=0.)):
            raise ValueError(f'CCR decomposition failed for {benchmark}')
        title = 'Uniform timing at common abatement share' if (equal_share is not None and benchmark == compliance.BASES[-1]) else benchmark
        records.append(pd.DataFrame({'model': costs.model, 'baseline': benchmark, 'baseline_display': title,
                                     'model_cost': costs.total_cost, 'baseline_cost': ref.total_cost,
                                     'savings': savings, 'CCR_pct': 100 * savings / ref.total_cost,
                                     'timing_savings': timing, 'abatement_quantity_savings': quantity,
                                     'reconciliation_residual': err}))
    return pd.concat(records, ignore_index=True)


def plan_signals(predictions):
    signals = predictions.pivot(index='Date', columns='model', values='PredSign').sort_index()
    if signals.isna().any().any():
        raise ValueError('Signals must have identical target dates across all strategies')

    zero = np.zeros(len(signals))
    plans = [(model, 'FGS', signals[model].to_numpy()) for model in signals]
    plans.extend((model, model, zero) for model in compliance.BASES)
    return signals.index, plans


def model_cross_checks(group_costs):
    single = group_costs.set_index(['model', 'execution'])
    state_columns = ['abatement_units', 'allowance_units', 'abatement_share', 'abatement_cost', 'terminal_remaining']
    close = single.xs('same_close', level='execution')[state_columns]
    after = single.xs('next_open', level='execution')[state_columns]
    if not close.equals(after):
        raise ValueError('Execution scenario changed quantities or the abatement decision')


def add_context(frame, fields):
    return frame.assign(**fields)[list(fields) + list(frame.columns)]


def replay(predictions, prices, calibration, output, *, daily=False):
    calibration = calibration.set_index('period')
    scenarios = tuple(parameter_grid())
    outputs = []
    decompositions = []
    daily_count = 0
    writer = gzip.open(output / 'daily_compliance.csv.gz', 'wt', compresslevel=2, newline='') if daily else nullcontext()
    with writer as daily_output:
        for (period, window), series in predictions.groupby(['period', 'window'], sort=False):
            dates, plans = plan_signals(series)
            summary = calibration.loc[period]
            if dates[0] != summary.first_target_date:
                raise ValueError(f'Target windows disagree on calibration start for {period}/{window}')
            market = prices.reindex(dates)
            known = market.previous_close.to_numpy()
            origin = market.origin_date.to_numpy()
            next_open = market.Open.to_numpy()
            if (not np.isfinite(known).all() or not np.isfinite(next_open).all() or
                    min(known.min(), next_open.min()) <= 0 or not (origin < dates.to_numpy()).all()):
                raise ValueError(f'Invalid execution price/time alignment for {period}/{window}')
            execution_inputs = {'same_close': (known, origin), 'next_open': (next_open, dates.to_numpy())}
            identifiers = {'period': period, 'scope': summary.scope, 'window': window}
            for scenario in scenarios:
                params = scenario.parameters(summary.P_ref)
                context = identifiers | scenario.metadata(summary.P_ref)
                paths = [(model, sign, purchase_path(sign, known, params, rule, scenario.equal_share))
                         for model, rule, sign in plans]
                for execution, (price, date) in execution_inputs.items():
                    costs = []
                    histories = []
                    fields = context | {'execution': execution}
                    daily_fields = identifiers | {'scenario': scenario.name, 'execution': execution}
                    for model, sign, path in paths:
                        result, daily_cost = decompose_cost(path, price, params)
                        costs.append({'model': model, **result})
                        if daily_output is not None:
                            hist = pd.DataFrame({'target_date': dates, 'forecast_origin': origin, 'execution_date': date,
                                                 'PredSign': sign, 'known_price': known, 'execution_price': price,
                                                 **path, **daily_cost})
                            histories.append(add_context(hist, daily_fields | {'model': model}))
                    if daily_output is not None:
                        daily_history = pd.concat(histories, ignore_index=True)
                        daily_history.to_csv(daily_output, mode='a', index=False, header=(daily_count == 0),
                                     date_format='%Y-%m-%d', float_format='%.15g')
                        daily_count += len(daily_history)
                    results = pd.DataFrame(costs)
                    results['rank_all'] = results.total_cost.round(2).rank(method='min').astype(int)
                    outputs.append(add_context(results, fields))
                    decompositions.append(add_context(reference_breakdown(results, scenario.equal_share), fields))
            print(f'Replayed {period} SW{window} ({len(dates)} dates)', flush=True)
    costs = pd.concat(outputs, ignore_index=True)
    decomposition = pd.concat(decompositions, ignore_index=True)
    for _, group in costs.groupby(['period', 'window', 'scenario']):
        model_cross_checks(group)
    costs.to_csv(output / 'strategy_costs.csv', index=False)
    decomposition.to_csv(output / 'ccr_decomposition.csv', index=False)
    return costs, decomposition, daily_count
