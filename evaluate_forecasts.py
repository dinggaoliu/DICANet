import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

from forecast_io import SIGN_ONLY, validate


def hac_test(x, alternative="two-sided"):
    values = np.asarray(x, float)
    n = len(values)
    if n < 3:
        return np.nan, np.nan
    centered = values - values.mean()
    lag = min(n - 1, int(np.floor(4 * (n / 100) ** (2 / 9))))
    variance = np.dot(centered, centered) / n + 2 * sum(
        (1 - k / (lag + 1)) * np.dot(centered[k:], centered[:-k]) / n
        for k in range(1, lag + 1)
    )
    if variance <= 1e-15:
        return np.nan, np.nan
    statistic = values.mean() / np.sqrt(variance / n)
    probability = 2 * norm.sf(abs(statistic)) if alternative == "two-sided" else norm.sf(statistic)
    return statistic, float(probability)


def pt(actual, sign):
    active = (actual != 0) & (sign != 0)
    actual, sign = actual[active] > 0, sign[active] > 0
    n = len(actual)
    if n < 3:
        return np.nan, np.nan, n
    py, ps = actual.mean(), sign.mean()
    independent = py * ps + (1 - py) * (1 - ps)
    hit = (actual == sign).mean()
    variance = independent * (1 - independent) / n - (
        (2 * py - 1) ** 2 * ps * (1 - ps) / n
        + (2 * ps - 1) ** 2 * py * (1 - py) / n
        + 4 * py * (1 - py) * ps * (1 - ps) / n**2
    )
    if min(py, ps, 1 - py, 1 - ps) <= 0 or variance <= 0:
        return np.nan, np.nan, n
    statistic = (hit - independent) / np.sqrt(variance)
    return statistic, float(norm.sf(statistic)), n


def bootstrap_indices(n, count, block):
    rng = np.random.default_rng(42)
    block = min(n, block)
    starts = rng.integers(0, n, size=(count, int(np.ceil(n / block))))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(count, -1)[:, :n]


def ci(values, indices):
    if not len(values):
        return np.nan, np.nan
    resampled = np.asarray(values)[indices].mean(axis=1)
    return tuple(np.quantile(resampled, [0.025, 0.975]))


def summarize(actual, predicted, sign, model, indices=None):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    sign = np.asarray(sign)
    active = actual != 0
    hits = (np.sign(actual[active]) == sign[active]).astype(float)
    lower, upper = ci(hits, indices) if len(hits) and indices is not None else (np.nan, np.nan)
    error = actual - predicted
    fractions = [(sign > 0).mean(), (sign < 0).mean(), (sign == 0).mean()]
    return {
        "RMSE": np.nan if model in SIGN_ONLY else np.sqrt(np.mean(error**2)),
        "MAE": np.nan if model in SIGN_ONLY else np.mean(abs(error)),
        "DA": hits.mean() if len(hits) else np.nan,
        "n_obs": len(actual),
        "n_DA": len(hits),
        "correct": int(hits.sum()),
        "actual_positive": int((actual > 0).sum()),
        "actual_negative": int((actual < 0).sum()),
        "actual_zero": int((actual == 0).sum()),
        "pred_positive": int((sign > 0).sum()),
        "pred_negative": int((sign < 0).sum()),
        "pred_zero": int((sign == 0).sum()),
        "pred_positive_frac": float(fractions[0]),
        "pred_negative_frac": float(fractions[1]),
        "pred_zero_frac": float(fractions[2]),
        "DA_CI_low": lower,
        "DA_CI_high": upper,
        "collapsed": bool(max(fractions) >= 0.95),
    }


def rank(frame, groups):
    frame = frame.copy()
    grouped = frame.groupby(groups).DA
    frame["DA_rank"] = grouped.rank(ascending=False, method="min")
    frame["best_count"] = grouped.transform(lambda x: sum(np.isclose(x, x.max(), atol=1e-12, rtol=0)))
    frame["outcome"] = np.where(frame.DA_rank != 1, "not_best", np.where(frame.best_count == 1, "outright_win", "tie"))
    return frame


def holm(values):
    ordered = values.dropna().sort_values()
    adjusted = pd.Series(np.nan, index=values.index)
    adjusted.loc[ordered.index] = np.minimum(1, np.maximum.accumulate(ordered.to_numpy() * np.arange(len(ordered), 0, -1)))
    return adjusted


def evaluate(predictions, output, *, resamples=2000, block=5):
    predictions = validate(predictions)
    metrics, comparisons = [], []
    keys = ["period", "window"]
    for (period, window), series in predictions.groupby(keys):
        models = {name: rows.sort_values("Date") for name, rows in series.groupby("model")}
        actual = models["DICANet"].Actual.to_numpy()
        active = actual != 0
        actual_sign = np.sign(actual[active])
        reference = models["DICANet"].Predicted.to_numpy()
        reference_hits = (actual_sign == models["DICANet"].PredSign.to_numpy()[active]).astype(float)
        indices = bootstrap_indices(active.sum(), resamples, block) if active.any() else None

        for model, rows in models.items():
            predicted, sign = rows.Predicted.to_numpy(), rows.PredSign.to_numpy()
            result = summarize(actual, predicted, sign, model, indices)
            pt_stat, pt_p, pt_n = pt(actual, sign) if not ((sign == 0) & active).any() else (np.nan, np.nan, 0)
            hits = (actual_sign == sign[active]).astype(float)
            iid_p = binomtest(int(hits.sum()), len(hits), 0.5, alternative="greater").pvalue if len(hits) else np.nan
            half_stat, half_p = hac_test(hits - 0.5, "greater")
            metrics.append({
                "period": period, "window": window, "model": model, **result,
                "PT_z": pt_stat, "PT_p_one_sided": pt_p, "PT_n": pt_n, "sign_binomial_p_iid": iid_p,
                "DA_vs_half_HAC_z": half_stat, "DA_vs_half_HAC_p": half_p,
            })
            if model == "DICANet":
                continue

            difference = reference_hits - hits
            lower, upper = ci(difference, indices)
            statistic, p = hac_test(difference)
            comparison = {
                "period": period, "window": window, "benchmark": model,
                "DA_DICANet": reference_hits.mean(), "DA_benchmark": hits.mean(), "DA_diff": difference.mean(),
                "DA_diff_CI_low": lower, "DA_diff_CI_high": upper, "DM_direction_z": statistic, "DM_direction_p": p,
            }
            if model not in SIGN_ONLY:
                loss_differences = {
                    "squared": (predicted - actual) ** 2 - (reference - actual) ** 2,
                    "absolute": abs(predicted - actual) - abs(reference - actual),
                }
                for name, values in loss_differences.items():
                    comparison[f"DM_{name}_z"], comparison[f"DM_{name}_p"] = hac_test(values)
            comparisons.append(comparison)

    scores = rank(pd.DataFrame(metrics), keys)
    paired = pd.DataFrame(comparisons)
    for field in [c for c in paired if c.endswith("_p")]:
        paired[f"{field}_holm"] = paired.groupby(keys)[field].transform(holm)
    scores.to_csv(output / "table3_metrics.csv", index=False)
    paired.to_csv(output / "paired_tests.csv", index=False)
    return scores, paired
