from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


import utils
import wrds
from backtester15 import Backtester
from wrds import DAILY_RETURN, DATE, PERMNO


RANDOM_PORTFOLIOS = int(1e2)
RISK_FREE_RATE = 0.04
MARKOWITZ_TANGENCY = "Markowitz tangency"
EQUAL_WEIGHT = "Equal weight (1/N)"
IN_SAMPLE = "in_sample"
OUT_OF_SAMPLE = "out_of_sample"

DOW_STOCKS = {
    14593: "AAPL",
    14008: "AMGN",
    84788: "AMZN",
    59176: "AXP",
    19561: "BA",
    18542: "CAT",
    90215: "CRM",
    76076: "CSCO",
    14541: "CVX",
    26403: "DIS",
    86868: "GS",
    66181: "HD",
    10145: "HON",
    12490: "IBM",
    22111: "JNJ",
    47896: "JPM",
    11308: "KO",
    43449: "MCD",
    22592: "MMM",
    22752: "MRK",
    10107: "MSFT",
    57665: "NKE",
    86580: "NVDA",
    18163: "PG",
    36468: "SHW",
    70519: "TRV",
    92655: "UNH",
    92611: "V",
    65875: "VZ",
    55976: "WMT",
}

LARGE_STOCKS = {
    14593: "AAPL",
    10107: "MSFT",
    90319: "GOOGL",
    84788: "AMZN",
    86580: "NVDA",
}

"""
# For an extreme example, use these settings:
START = "2020-01-01"
END = "2026-10-01"
SAMPLE_SPLIT = "2025-01-01"
STOCKS = DOW_STOCKS

# For an example of extreme positions, use these settings:
START = "2014-01-01"
END = "2026-01-01"
SAMPLE_SPLIT = "2025-01-01"
STOCKS = DOW_STOCKS
"""

# For a typical example, use these settings:
START = "2014-01-01"
END = "2026-01-01"
SAMPLE_SPLIT = "2025-01-01"
STOCKS = LARGE_STOCKS

PERMNOS = list(STOCKS)


class FixedWeightStrategy:
    def generate_positions(self, prices):
        return pd.DataFrame(
            [self.weights] * len(prices),
            index=prices.index,
        )


def load_returns():
    if wrds.ENV_PATH.exists():
        returns_long = wrds.load_daily_stock_data(
            PERMNOS,
            START,
            END,
            force_refresh=False,
        )
        returns_wide = returns_long.pivot(index=DATE, columns=PERMNO, values=DAILY_RETURN)

        # Re-indexing ensures the columns are in the same order as the input permnos,
        # which is required for Markowitz calculations with matrices.
        return returns_wide.reindex(columns=PERMNOS).dropna()

    print(f"{wrds.ENV_PATH} not found; falling back to Yahoo Finance.")
    tickers = [STOCKS[permno] for permno in PERMNOS]
    prices = utils.helper_download_prices_yahoo(tickers, START, END)
    missing_tickers = set(tickers) - set(prices.columns)
    if missing_tickers:
        raise ValueError(
            "Yahoo Finance did not return prices for: "
            + ", ".join(sorted(missing_tickers))
        )

    ticker_to_permno = {ticker: permno for permno, ticker in STOCKS.items()}
    return (
        prices.loc[:, tickers]
        .pct_change(fill_method=None)
        .rename(columns=ticker_to_permno)
        .dropna()
    )


def run_backtest(period_returns, start, end, strategy):
    backtester = Backtester()
    backtester.set_returns(period_returns, start, end)

    # Backtester uses this DataFrame only for its date index when generating positions.
    backtester.prices = pd.DataFrame(index=period_returns.index)
    backtester.set_strategy(strategy)
    backtester.run(run_benchmark=False)
    return backtester.strategy_metrics


returns_wide = load_returns()

periods = {
    IN_SAMPLE: (
        returns_wide.loc[
            (returns_wide.index >= pd.Timestamp(START))
            & (returns_wide.index < pd.Timestamp(SAMPLE_SPLIT))
        ],
        START,
        SAMPLE_SPLIT,
    ),
    OUT_OF_SAMPLE: (
        returns_wide.loc[
            (returns_wide.index >= pd.Timestamp(SAMPLE_SPLIT))
            & (returns_wide.index < pd.Timestamp(END))
        ],
        SAMPLE_SPLIT,
        END,
    ),
}
in_sample_returns = periods[IN_SAMPLE][0]

equal_weights = np.full(len(PERMNOS), 1 / len(PERMNOS))
markowitz_weights = equal_weights

# Students: compute the real Markowitz tangency portfolio weights here, using the in-sample returns.













print(f"Markowitz tangency weights fitted on {START} through {SAMPLE_SPLIT}:")
print(pd.Series(markowitz_weights, index=PERMNOS, name=MARKOWITZ_TANGENCY).rename(index=STOCKS))


asset_metrics = {}
portfolio_metrics = {}
strategy = FixedWeightStrategy()
for period in periods:
    period_returns, start, end = periods[period]
    for permno in PERMNOS:
        strategy.weights = pd.Series([1.0], index=[permno])
        asset_metrics[period, permno] = run_backtest(
            period_returns,
            start,
            end,
            strategy,
        )

    strategy.weights = pd.Series(markowitz_weights, index=PERMNOS)
    portfolio_metrics[period, MARKOWITZ_TANGENCY] = run_backtest(
        period_returns,
        start,
        end,
        strategy,
    )

    strategy.weights = pd.Series(equal_weights, index=PERMNOS)
    portfolio_metrics[period, EQUAL_WEIGHT] = run_backtest(
        period_returns,
        start,
        end,
        strategy,
    )

for period, (_, start, end) in periods.items():
    print(f"\nBacktested portfolio metrics ({start} through {end}):")
    for portfolio in (MARKOWITZ_TANGENCY, EQUAL_WEIGHT):
        print(f"{portfolio}:")
        portfolio_metrics[period, portfolio].print_metrics()


def build_plot(ax, asset_metrics, markowitz_metrics, equal_weight_metrics, title):
    ax.scatter(
        [asset_metrics[permno].annual_st_dev for permno in PERMNOS],
        [asset_metrics[permno].annual_return for permno in PERMNOS],
        color="steelblue",
        label="Individual stocks",
    )
    for permno in PERMNOS:
        ax.annotate(
            STOCKS[permno],
            (
                asset_metrics[permno].annual_st_dev,
                asset_metrics[permno].annual_return,
            ),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )
    ax.scatter(
        markowitz_metrics.annual_st_dev,
        markowitz_metrics.annual_return,
        marker="*",
        s=180,
        color="darkorange",
        label="Markowitz tangency portfolio",
        zorder=3,
    )
    ax.scatter(
        equal_weight_metrics.annual_st_dev,
        equal_weight_metrics.annual_return,
        marker="D",
        s=65,
        color="green",
        label="Equal-weight portfolio (1/N)",
        zorder=3,
    )
    ax.set(
        title=title,
        xlabel="Annualized return standard deviation",
        ylabel="Annualized return",
    )
    ax.legend(fontsize=8)


def build_in_sample_plot(ax):
    build_plot(
        ax,
        {permno: asset_metrics[IN_SAMPLE, permno] for permno in PERMNOS},
        portfolio_metrics[IN_SAMPLE, MARKOWITZ_TANGENCY],
        portfolio_metrics[IN_SAMPLE, EQUAL_WEIGHT],
        f"In-sample mean-variance ({START}-{SAMPLE_SPLIT})",
    )


def build_out_of_sample_plot(ax):
    build_plot(
        ax,
        {permno: asset_metrics[OUT_OF_SAMPLE, permno] for permno in PERMNOS},
        portfolio_metrics[OUT_OF_SAMPLE, MARKOWITZ_TANGENCY],
        portfolio_metrics[OUT_OF_SAMPLE, EQUAL_WEIGHT],
        f"Out-of-sample mean-variance ({SAMPLE_SPLIT}-{END})",
    )


def add_random_portfolios_to_plot(ax, returns, color, label="Random portfolios"):
    period_returns, start, end = periods[IN_SAMPLE]
    rng = np.random.default_rng(0)
    random_metrics = []
    strategy = FixedWeightStrategy()

    for i in range(RANDOM_PORTFOLIOS):
        print(f"\rRandom portfolio: {i}/{RANDOM_PORTFOLIOS}", end="")
        strategy.weights = pd.Series(rng.random(len(PERMNOS)), index=PERMNOS)
        random_metrics.append(run_backtest(returns, start, end, strategy))
    print("\rRandom portfolio: finished")
    ax.scatter(
        [metrics.annual_st_dev for metrics in random_metrics],
        [metrics.annual_return for metrics in random_metrics],
        color=color,
        alpha=0.5,
        label=label,
    )
    ax.legend(fontsize=8)


fig, (ax_mean_variance, ax_out_of_sample) = plt.subplots(
    1,
    2,
    figsize=(15, 6),
)
build_in_sample_plot(ax_mean_variance)
add_random_portfolios_to_plot(ax_mean_variance, returns=in_sample_returns, color="gray")

suffix = ""
if False:
    suffix = "-bootstrapped"
    colors = ["red", "yellow", "blue"]
    for i in range(len(colors)):
        bootstrapped = in_sample_returns.sample(n=len(in_sample_returns), replace=True, random_state=i)
        add_random_portfolios_to_plot(ax_mean_variance, returns=bootstrapped, color=colors[i], label=f"Bootstrapped #{i + 1}")

build_out_of_sample_plot(ax_out_of_sample)

fig.tight_layout()
figure_path = (
    Path.home()
    / "code"
    / "img"
    / f"mean-variance-{len(STOCKS)}-stocks-{START[:4]}-{SAMPLE_SPLIT[:4]}-{END[:4]}{suffix}.png"
)
figure_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(figure_path)
print(f"Saved figure to {figure_path}")
plt.show()
