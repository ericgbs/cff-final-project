"""Look-ahead demo: the same strategy under the old and the rolling engine.

The strategy holds, each quarter, the stocks with the best return over that
same quarter. Under backtester15 it receives the whole price history, so
nothing stops it and it posts an absurd Sharpe ratio. Under RollingBacktester
the window ends at the rebalance close, so the quarter it wants to read is not
in the data it receives and the strategy cannot run.

The honest version of the idea (last quarter's winners, i.e. momentum) runs
fine under the rolling engine. The returns are random noise with no signal,
so any Sharpe ratio far from that of 1/N comes from the look-ahead, not skill.
"""
import numpy as np
import pandas as pd

from backtester15 import Backtester
from equal_weight import EqualWeightStrategy
from rolling_backtester import RollingBacktester, RollingMetrics, Strategy

N_WINNERS = 5
REBALANCE_FREQUENCY = "Q"
LOOKBACK = 252


def quarter_winners(returns):
    """True for the N_WINNERS best compounded returns in each calendar quarter."""
    quarters = returns.index.to_period(REBALANCE_FREQUENCY)
    quarter_returns = (1 + returns.fillna(0)).groupby(quarters).prod() - 1
    return quarter_returns.rank(axis=1, ascending=False) <= N_WINNERS


class PeekingStrategy(Strategy):
    """Holds this quarter's winners, which is only knowable at the quarter's end."""

    def generate_positions(self, prices):
        """backtester15 interface: positions for every day, from the full history."""
        returns = prices.pct_change(fill_method=None)
        winners = quarter_winners(returns)
        quarters = prices.index.to_period(REBALANCE_FREQUENCY)
        return winners.loc[quarters].set_axis(prices.index).astype(float)

    def compute_weights(self, window):
        """RollingBacktester interface: the coming quarter is not in the window."""
        today = window.index[-1]
        future = window.loc[window.index > today]
        if future.empty:
            raise LookupError(
                f"Window ends on {today.date()}: next quarter's returns are not in it.")
        return pd.Series(dtype=float)  # never reached


class MomentumStrategy(Strategy):
    """Holds last quarter's winners: the same idea using only past data."""

    def compute_weights(self, window):
        winners = quarter_winners(window).iloc[-1]
        winners = winners[winners].index
        return pd.Series(1 / len(winners), index=winners)


def run_old_engine(returns, strategy):
    backtester = Backtester()
    backtester.set_returns(returns, returns.index[0], returns.index[-1])
    # The old engine hands prices to the strategy; rebuild them from returns.
    backtester.prices = (1 + returns.fillna(0)).cumprod()
    backtester.set_strategy(strategy)
    backtester.run(run_benchmark=False)
    metrics = RollingMetrics()
    metrics.set_returns(backtester.strategy_metrics.returns.dropna())
    return metrics


def run_rolling_engine(returns, strategy):
    backtester = RollingBacktester()
    backtester.set_returns(returns)
    backtester.set_windows(LOOKBACK, REBALANCE_FREQUENCY)
    backtester.set_strategy(strategy)
    backtester.run()
    return backtester.strategy_metrics


def print_row(label, metrics):
    print(f"{label:<42} annual return {metrics.annual_return:7.1%}   "
          f"Sharpe {metrics.sharpe:6.2f}")


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2015-01-01", "2020-12-31")
    permnos = list(range(10001, 10031))
    returns = pd.DataFrame(rng.normal(0.0004, 0.015, (len(dates), len(permnos))),
                           index=dates, columns=permnos)

    print_row("Old engine, peeking at this quarter", run_old_engine(returns, PeekingStrategy()))
    try:
        run_rolling_engine(returns, PeekingStrategy())
    except LookupError as error:
        print(f"{'Rolling engine, peeking at this quarter':<42} cannot run: {error}")
    print_row("Rolling engine, last quarter's winners",
              run_rolling_engine(returns, MomentumStrategy()))
    print_row("Rolling engine, equal weight (1/N)",
              run_rolling_engine(returns, EqualWeightStrategy()))
