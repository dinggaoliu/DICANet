from dataclasses import dataclass

import numpy as np
import pandas as pd


BASES = [
    "Uniform Compliance Plan",
    "Conservative Early Action",
    "Delayed Compliance Action",
    "Fixed High-Abatement Plan",
    "Uniform Procurement without Abatement",
]


@dataclass(frozen=True)
class Params:
    cost: float
    Q: float = 100000.0
    cap: float = 0.30
    rho: float = 0.85
    pos: float = 1.6
    neg: float = 0.4


def purchase_schedule(sign, known, params, kind):
    n = len(known)
    days = np.arange(1, n + 1)
    total_quantity = params.Q
    if kind == "FGS":
        weights = np.where(sign > 0, params.pos, np.where(sign < 0, params.neg, 1.0))
        eligible = (sign > 0) & (known >= params.rho * params.cost)
        fractions = np.where(eligible, 0.35, np.where(sign < 0, 0.10, 0.25))
    else:
        if kind == BASES[1]:
            weights = (n - days + 1) ** 0.5
        elif kind == BASES[2]:
            weights = days ** 0.5
        else:
            weights = np.ones(n)
        rate = {BASES[3]: 0.30, BASES[4]: 0.0}.get(kind, 0.25)
        fractions = np.full(n, rate)

    resolved, abatement = [], []
    remaining = total_quantity
    available_cap = total_quantity * params.cap
    for i, (weight, fraction) in enumerate(zip(weights, fractions, strict=True)):
        denominator = weight + n - i if kind == "FGS" else weights[i:].sum()
        quantity = remaining if i == n - 1 else remaining * weight / denominator
        redeemed = min(quantity * fraction, quantity, max(0.0, available_cap))
        resolved.append(quantity)
        abatement.append(redeemed)
        remaining -= quantity
        available_cap -= redeemed

    resolved = np.array(resolved)
    return pd.DataFrame({
        "progress_weight": weights,
        "abatement_fraction": fractions,
        "resolved": resolved,
        "abatement": abatement,
        "remaining": total_quantity - np.cumsum(resolved),
    })
