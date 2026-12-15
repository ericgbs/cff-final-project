"""Run the whole project: rolling-window Markowitz portfolios vs 1/N on the S&P
500.

Main specification (agreed by the group):
    universe   top 50 S&P 500 members by market cap on each rebalance date
    lookback   252 trading days, rebalanced quarterly
    shorts     allowed (unconstrained tangency), long-only as a sensitivity
    risk-free  constant 4% a year, as in lecture 16
    costs      10 bp per unit traded

Sensitivity analyses change one setting at a time: costs (0, 25, 50 bp),
universe (top 25) and lookback (1260 days). Every run starts its out-of-sample
period on the same date, so the runs cover exactly the same days.

Data: CRSP through WRDS (needs Code/.env or a filled Code/cache). Without
either, the script runs on synthetic data so it still demonstrates every step,
and says so loudly in its output.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

THIS_DIR = pathlib.Path(__file__).resolve().parent
CODE_DIR = THIS_DIR / "Code" if (THIS_DIR / "Code").is_dir() else THIS_DIR
sys.path.insert(0, str(CODE_DIR))

import wrds  # noqa: E402  (needs CODE_DIR on the path)
from BootstrapCI import compare_strategies  # noqa: E402
from equal_weight import EqualWeightStrategy  # noqa: E402
from min_variance import MinimumVarianceStrategy  # noqa: E402
from risk_parity import RiskParityStrategy  # noqa: E402
from rolling_backtester import RollingMetrics, StrategyComparison  # noqa: E402
from tangency import TangencyStrategy  # noqa: E402

DATA_START = "2008-01-01"  # early enough for the 1260-day lookback
OUT_OF_SAMPLE_START = "2014-01-01"
DATA_END = "2025-12-31"
REBALANCE_FREQUENCY = "Q"

MAIN_UNIVERSE_SIZE = 50
MAIN_LOOKBACK = 252
MAIN_COST_BPS = 10
SENSITIVITY_COSTS = (0, 25, 50)
SENSITIVITY_UNIVERSE_SIZE = 25
SENSITIVITY_LOOKBACK = 1260
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_BLOCK_SIZE = 21  # about one month of trading days
BENCHMARK = "Equal weight (1/N)"
RESULTS_DIR = THIS_DIR / "results"

MARKET_CAP = "dlycap"
INDEX_DATE = "date"
INDEX_RETURN = (
    "sprtrn"  # S&P 500 price return, from the index level (no dividends)
)

# Same pattern as wrds.DAILY_STOCK_DATA_SQL, plus market cap for picking the
# universe.
STOCK_DATA_WITH_CAP_SQL = f"""
    SELECT {wrds.PERMNO}, {wrds.DATE}, {wrds.DAILY_RETURN}, {MARKET_CAP}
    FROM crsp.dsf_v2
    WHERE {wrds.PERMNO} IN :permnos
      AND {wrds.DATE} BETWEEN :start AND :end
    ORDER BY {wrds.PERMNO}, {wrds.DATE}
"""

SP500_INDEX_SQL = f"""
    SELECT {INDEX_DATE}, {INDEX_RETURN}
    FROM crsp.dsi
    WHERE {INDEX_DATE} BETWEEN :start AND :end
    ORDER BY {INDEX_DATE}
"""


def make_strategies():
    """Fresh strategy objects, so the logs of one run do not mix with the next.

    >>> len(make_strategies()), BENCHMARK in make_strategies()
    (6, True)
    """
    return {
        BENCHMARK: EqualWeightStrategy(),
        "Tangency": TangencyStrategy(),
        "Tangency, long only": TangencyStrategy(long_only=True),
        "Minimum variance": MinimumVarianceStrategy(),
        "Minimum variance, long only": MinimumVarianceStrategy(long_only=True),
        "Risk parity": RiskParityStrategy(),
    }


def largest_by_market_cap(market_caps, members, date, size):
    """The `size` members with the largest market cap at the close of `date`.

    Uses each stock's latest cap on or before `date`, so nothing later is seen.

    >>> dates = pd.bdate_range("2020-01-01", periods=3)
    >>> caps = pd.DataFrame({1: [5.0, 5, 5], 2: [9.0, 9, 1], 3: [7.0, 7, 7]},
    ...                     index=dates)
    >>> sorted(largest_by_market_cap(caps, {1, 2, 3}, dates[1], 2))
    [2, 3]
    >>> sorted(largest_by_market_cap(caps, {1, 2, 3}, dates[2], 2))
    [1, 3]
    >>> sorted(largest_by_market_cap(caps, {1, 2}, dates[2], 2))
    [1, 2]
    """
    latest = market_caps.loc[:date].ffill().iloc[-1]
    latest = latest[latest.index.isin(members)].dropna()
    return set(latest.nlargest(size).index)


def make_universe(history, market_caps, size):
    """Universe function for RollingBacktester: top `size` S&P members by cap
    on each date.

    >>> dates = pd.bdate_range("2020-01-01", periods=2)
    >>> caps = pd.DataFrame({1: [5.0, 5], 2: [9.0, 9], 3: [7.0, 7]},
    ...                     index=dates)
    >>> history = pd.DataFrame({
    ...     wrds.PERMNO: [1, 2, 3],
    ...     wrds.MEMBERSHIP_START_DATE: pd.Timestamp("2000-01-01"),
    ...     wrds.MEMBERSHIP_END_DATE: pd.Timestamp("2030-01-01")})
    >>> sorted(make_universe(history, caps, 2)(dates[1]))
    [2, 3]
    """
    def universe(date):
        in_index = (history[wrds.MEMBERSHIP_START_DATE] <= date) & (
            history[wrds.MEMBERSHIP_END_DATE] >= date)
        members = set(history.loc[in_index, wrds.PERMNO])
        return largest_by_market_cap(market_caps, members, date, size)
    return universe


def real_data_available():
    """True if a WRDS login or a filled cache is present.

    >>> isinstance(real_data_available(), bool)
    True
    """
    has_cache = wrds.CACHE_DIR.is_dir() and any(
        wrds.CACHE_DIR.glob("*.parquet")
    )
    return wrds.ENV_PATH.exists() or has_cache


def load_crsp_data():
    """Daily returns and market caps (wide, one column per permno) plus S&P
    history.

    >>> returns, market_caps, history = load_crsp_data()  # doctest: +SKIP
    >>> returns.columns.equals(market_caps.columns)  # doctest: +SKIP
    True
    """
    history = wrds.load_sp500_history()
    overlaps = (history[wrds.MEMBERSHIP_START_DATE] <= DATA_END) & (
        history[wrds.MEMBERSHIP_END_DATE] >= DATA_START)
    permnos = tuple(
        sorted({int(p) for p in history.loc[overlaps, wrds.PERMNO]})
    )

    stocks = wrds.cached_query(
        f"project_stock_data_{DATA_START}_{DATA_END}",
        STOCK_DATA_WITH_CAP_SQL,
        date_columns_to_parse=[wrds.DATE],
        params_dict={
            "permnos": permnos,
            "start": pd.Timestamp(DATA_START).date(),
            "end": pd.Timestamp(DATA_END).date(),
        },
    )
    returns = stocks.pivot(
        index=wrds.DATE, columns=wrds.PERMNO, values=wrds.DAILY_RETURN
    )
    market_caps = stocks.pivot(
        index=wrds.DATE, columns=wrds.PERMNO, values=MARKET_CAP
    )
    return returns.sort_index(), market_caps.sort_index(), history


def load_sp500_index_returns():
    """S&P 500 daily price returns from CRSP (no dividends); None if the query
    fails.

    >>> load_sp500_index_returns().name  # doctest: +SKIP
    'sprtrn'
    """
    try:
        index = wrds.cached_query(
            f"project_sp500_index_{DATA_START}_{DATA_END}",
            SP500_INDEX_SQL,
            date_columns_to_parse=[INDEX_DATE],
            params_dict={"start": pd.Timestamp(DATA_START).date(),
                         "end": pd.Timestamp(DATA_END).date()},
        )
    except (
        Exception
    ) as error:  # the benchmark is a nice-to-have; keep the main results
        print(
            f"Could not load the S&P 500 index ({error}); skipping that "
            "benchmark."
        )
        return None
    return index.set_index(INDEX_DATE)[INDEX_RETURN].sort_index()


def make_synthetic_data(seed=0):
    """Stand-in data with the same shape as CRSP: one market factor plus noise.

    80 permnos, of which 70 are in the index at any time; 10 swap in and out
    halfway, so the point-in-time universe changes. Caps follow each stock's
    cumulative return, so the top-N ranking moves over time.

    >>> returns, caps, history, index_returns = make_synthetic_data()
    >>> returns.shape[1], len(history), len(index_returns) == len(returns)
    (80, 80, True)
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(DATA_START, DATA_END)
    permnos = list(range(10001, 10081))
    market = rng.normal(0.0003, 0.010, len(dates))
    betas = rng.uniform(0.5, 1.5, len(permnos))
    noise_vols = rng.uniform(0.005, 0.025, len(permnos))
    returns = pd.DataFrame(
        np.outer(market, betas)
        + rng.normal(0, noise_vols, (len(dates), len(permnos))),
        index=dates,
        columns=permnos,
    )
    starting_caps = rng.lognormal(10, 1, len(permnos))
    market_caps = (1 + returns).cumprod() * starting_caps

    halfway = dates[len(dates) // 2]
    history = pd.DataFrame({
        wrds.PERMNO: permnos,
        wrds.MEMBERSHIP_START_DATE: pd.Timestamp(DATA_START),
        wrds.MEMBERSHIP_END_DATE: pd.Timestamp(DATA_END),
    })
    history.loc[60:69, wrds.MEMBERSHIP_END_DATE] = halfway  # leave the index
    history.loc[70:79, wrds.MEMBERSHIP_START_DATE] = halfway  # join the index
    index_returns = pd.Series(
        market + rng.normal(0, 0.001, len(dates)), index=dates
    )
    return returns, market_caps, history, index_returns


def trim_to_common_start(returns, lookback):
    """Drop early days so the first rebalance is the last day before
    OUT_OF_SAMPLE_START.

    With exactly `lookback` days up to that date, every lookback starts
    investing
    on the same day, so all runs are compared over the same out-of-sample
    period.

    >>> dates = pd.bdate_range("2013-12-20", "2014-01-10")
    >>> returns = pd.DataFrame({1: 0.0}, index=dates)
    >>> trimmed = trim_to_common_start(returns, 3)
    >>> trimmed.index[0].date(), trimmed.index[2].date()
    (datetime.date(2013, 12, 27), datetime.date(2013, 12, 31))
    """
    first_rebalance = returns.index[returns.index < OUT_OF_SAMPLE_START][-1]
    position = returns.index.get_loc(first_rebalance)
    if position + 1 < lookback:
        raise ValueError(
            f"Not enough data before {OUT_OF_SAMPLE_START} for lookback "
            f"{lookback}."
        )
    return returns.iloc[position - lookback + 1:]


def run_comparison(
    returns, history, market_caps, universe_size, lookback, cost_bps
):
    """All strategies on one specification, from the common start date.

    >>> returns, caps, history, _ = make_synthetic_data()
    >>> run = run_comparison(returns, history, caps, 5, 252, 10)
    >>> run.results.shape[0], run.returns.index[0].date()
    (6, datetime.date(2014, 1, 1))
    """
    comparison = StrategyComparison(make_strategies())
    comparison.run(
        trim_to_common_start(returns, lookback),
        lookback,
        REBALANCE_FREQUENCY,
        universe=make_universe(history, market_caps, universe_size),
        cost_bps=cost_bps,
    )
    return comparison


def index_summary(index_returns, start, end):
    """Annual return, st-dev, Sharpe and drawdown of the index.

    >>> dates = pd.bdate_range("2020-01-01", periods=3)
    >>> index = pd.Series([0.01, -0.005, 0.02], index=dates)
    >>> sorted(index_summary(index, "2020-01-01", "2020-01-03"))
    ['Annual return', 'Annual st-dev', 'Max drawdown', 'Sharpe']
    """
    metrics = RollingMetrics()
    metrics.set_returns(index_returns.loc[start:end].dropna())
    return {
        "Annual return": metrics.annual_return,
        "Annual st-dev": metrics.annual_st_dev,
        "Sharpe": metrics.sharpe,
        "Max drawdown": metrics.max_drawdown,
    }


def print_section(title):
    """A title between two rules of '='.

    >>> print_section("Main")  # doctest: +ELLIPSIS
    <BLANKLINE>
    =====...
    Main
    =====...
    """
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def main():
    """Main run, bootstrap and sensitivities; tables go to results/.

    >>> main()  # doctest: +SKIP
    """
    if real_data_available():
        returns, market_caps, history = load_crsp_data()
        index_returns = load_sp500_index_returns()
    else:
        print("*" * 100)
        print("No Code/.env and no Code/cache: running on SYNTHETIC data.")
        print(
            "These numbers demonstrate the pipeline only; they are not our "
            "results."
        )
        print("*" * 100)
        returns, market_caps, history, index_returns = make_synthetic_data()
    RESULTS_DIR.mkdir(exist_ok=True)

    print_section(
        f"Main specification: top {MAIN_UNIVERSE_SIZE}, {MAIN_LOOKBACK}-day "
        "lookback, "
        f"{MAIN_COST_BPS} bp costs"
    )
    main_run = run_comparison(returns, history, market_caps,
                              MAIN_UNIVERSE_SIZE, MAIN_LOOKBACK, MAIN_COST_BPS)
    main_run.print_results()
    main_run.results.to_csv(RESULTS_DIR / "main.csv")
    start, end = main_run.returns.index[0], main_run.returns.index[-1]
    print(f"Out of sample: {start.date()} to {end.date()}")

    if index_returns is not None:
        print(
            "\nS&P 500 index over the same period (different universe, for "
            "reference):"
        )
        summary = index_summary(index_returns, start, end)
        print(
            "  "
            + "   ".join(
                f"{key}: {value:.2f}" for key, value in summary.items()
            )
        )

    print_section(
        f"Bootstrap: Sharpe ratios and differences vs 1/N "
        f"({BOOTSTRAP_SAMPLES} samples, {BOOTSTRAP_BLOCK_SIZE}-day blocks)"
    )
    bootstrap = compare_strategies(
        {name: main_run.returns[name] for name in main_run.returns},
        benchmark=BENCHMARK,
        num_samples=BOOTSTRAP_SAMPLES,
        block_size=BOOTSTRAP_BLOCK_SIZE,
    )
    print(bootstrap.round(3).to_string())
    bootstrap.to_csv(RESULTS_DIR / "bootstrap.csv")

    sensitivity = {}
    for cost_bps in SENSITIVITY_COSTS:
        print_section(f"Sensitivity: {cost_bps} bp costs")
        run = run_comparison(returns, history, market_caps,
                             MAIN_UNIVERSE_SIZE, MAIN_LOOKBACK, cost_bps)
        run.print_results()
        sensitivity[f"{cost_bps} bp costs"] = run.results["Sharpe"]

    print_section(f"Sensitivity: top {SENSITIVITY_UNIVERSE_SIZE} stocks")
    run = run_comparison(
        returns,
        history,
        market_caps,
        SENSITIVITY_UNIVERSE_SIZE,
        MAIN_LOOKBACK,
        MAIN_COST_BPS,
    )
    run.print_results()
    sensitivity[f"top {SENSITIVITY_UNIVERSE_SIZE}"] = run.results["Sharpe"]

    print_section(f"Sensitivity: {SENSITIVITY_LOOKBACK}-day lookback")
    run = run_comparison(
        returns,
        history,
        market_caps,
        MAIN_UNIVERSE_SIZE,
        SENSITIVITY_LOOKBACK,
        MAIN_COST_BPS,
    )
    run.print_results()
    sensitivity[f"{SENSITIVITY_LOOKBACK}-day lookback"] = run.results["Sharpe"]

    print_section("Sharpe ratio by specification (rows: strategy)")
    sharpe_table = pd.DataFrame(
        {"main": main_run.results["Sharpe"], **sensitivity}
    )
    print(sharpe_table.astype(float).round(2).to_string())
    sharpe_table.to_csv(RESULTS_DIR / "sensitivity_sharpe.csv")
    print(f"\nTables saved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
