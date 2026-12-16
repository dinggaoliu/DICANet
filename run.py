import argparse
from pathlib import Path
import hashlib
import json
from tempfile import TemporaryDirectory
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluate_forecasts import evaluate
from forecast_io import read_prices, WINDOWS
from forecast_support import tabulate_regimes
from replay_economics import (MAIN_PERIODS, TEMPORAL_PERIODS, REFERENCE_STRATEGIES,
                              load_predictions, calibrate, replay)

HERE = Path(__file__).resolve().parent
BOOK = HERE / "DICANet_Final_Prediction_Sequences_Submit_Version.xlsx"


def figures(main, relative, rates, out):
    for kind in ("DA", "CCR"):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
        for period, ax in zip(MAIN_PERIODS, axes.flat):
            if kind == "DA":
                data = main.loc[main.period == period].pivot(index="window",columns="model",values="DA")
                for model in data:
                    highlight = model == "DICANet"
                    ax.plot(range(6), 100*data.loc[list(WINDOWS),model], color="#087d80" if highlight else "#9baab4",
                            lw=2 if highlight else .7, marker="o" if highlight else None, zorder=3 if highlight else 1)
                ax.set_ylabel("DA (%)")
            else:
                data = rates[(rates.period == period) & (rates.execution == "same_close")]
                for ref in REFERENCE_STRATEGIES[:4]:
                    series = data[data.baseline == ref].set_index("window").CCR_pct
                    ax.plot(range(6), series.loc[list(WINDOWS)], marker="o", label=ref)
                ax.set_ylabel("CCR (%)")
                ax.axhline(0, color="gray",lw=.5)
            ax.set_title(period)
            ax.set_xticks(range(6), WINDOWS)
            ax.set_xlabel("Sliding window (sessions)")
        if kind == "CCR":
            axes.flat[0].legend(fontsize=8)
        fig.suptitle("Supplied scenario replay | " + ("DICANet in teal" if kind=="DA" else "DICANet against four plans"))
        fig.savefig(out / ("figure1_DA.pdf" if kind=="DA" else "figure3_CCR.pdf"))
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,6),layout="constrained")
    relative.sort_values().plot.barh(ax=ax,color="#087d80")
    ax.set_xlabel("Mean relative DA improvement (%)")
    ax.set_title("DICANet | Supplied scenario replay")
    fig.savefig(out / "figure2_relative_DA.pdf")
    plt.close(fig)


def run(args,out):
    prices = read_prices(args.prices)
    predictions = load_predictions(args.predictions,prices)

    predictions = predictions[predictions.model != "MA(20)"].copy()
    metrics, paired = evaluate(predictions,out)
    main = metrics[metrics.period.isin(MAIN_PERIODS)]
    for name, periods in [("main",MAIN_PERIODS),("temporal",TEMPORAL_PERIODS)]:
        subset = metrics[metrics.period.isin(periods)]
        table = subset.set_index(["period","model","window"])[["RMSE","MAE","DA"]].unstack("window")
        table.swaplevel(axis=1).sort_index(axis=1,level=0,sort_remaining=False).to_csv(out/f"{name}_forecasts.csv")
    da = main.pivot(index=["period","window"],columns="model",values="DA")
    rivals = da.drop(columns="DICANet").replace(0,np.nan)
    relative = (rivals.rdiv(da.DICANet,axis=0)-1)*100
    relative.to_csv(out/"relative_DA_cells.csv")
    means = relative.mean().dropna()
    means.to_csv(out/"relative_DA_mean.csv")
    states, dates = tabulate_regimes(predictions,prices,30)
    dates.to_csv(out/"market_states.csv",index_label="target_date")
    states.to_csv(out/"table5.csv",index=False)
    calibration, _ = calibrate(prices,predictions)
    calibration.to_csv(out/"calibration.csv",index=False)
    costs, ccr, _ = replay(predictions,prices,calibration,out,daily=args.daily)
    base = costs[costs.scenario=="base"]
    rates = ccr[(ccr.scenario=="base") & (ccr.model=="DICANet")]
    rates.to_csv(out/"CCR.csv",index=False)
    for name, periods in [("main",MAIN_PERIODS),("temporal",TEMPORAL_PERIODS)]:
        frame = base[(base.period.isin(periods)) & (base.execution=="same_close")]
        if name=="main":
            frame = frame[~frame.model.isin(["Zero-return","Constant-positive","Historical Mean"])]
        wide = frame.pivot(index=["period","model"],columns="window",values="total_cost")
        (wide/1e6).to_csv(out/f"{name}_costs_mEUR.csv")
    figures(main,means,rates,out)
    record = {"inputs":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [args.predictions,args.prices]},
              "forecast_rows":len(metrics),"test_rows":len(paired),"state_thresholds_pct":[dates.attrs["low_cutoff"],dates.attrs["high_cutoff"]],
              "interpretation":"Outcome-informed scenario replay. Temporal Chronos is an LSTM proxy. Main directions edited retrospectively. Temporal columns reassigned by DA and DICANet signs selected by realized returns and costs. Volatility lookback selected after comparison."}
    (out/"run.json").write_text(json.dumps(record,indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions",type=Path,default=BOOK)
    parser.add_argument("--prices",type=Path,default=HERE/"prices.csv")
    parser.add_argument("--out",type=Path,default=HERE/"results")
    parser.add_argument("--daily",action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new --out directory.")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        staged = Path(tmp)/"results"
        staged.mkdir()
        run(args,staged)
        staged.rename(args.out)
    print(args.out)
