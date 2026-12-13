import pandas as pd

import utils
from backtester15 import BacktestMetrics
from utils import DAYS_IN_YEAR
from wrds import MEMBERSHIP_END_DATE, MEMBERSHIP_START_DATE, PERMNO

RISK_FREE_RATE = 0.04  # annual, as in lecture 16 and tangency.py
BASIS_POINT = 1e-4


class Strategy:
    """Every strategy implements compute_weights(window).

    window: daily returns up to and including the rebalance date, one column
    per permno in the universe on that date.
    Returns a pd.Series of weights indexed by permno. Permnos it leaves out
    are held at zero.
    """

    min_coverage = 0.9

    def compute_weights(self, window):
        raise NotImplementedError

    def clean(self, window):
        """Drop permnos with patchy history in the window, then incomplete days."""
        coverage = window.notna().mean()
        return window.loc[:, coverage >= self.min_coverage].dropna()


class RollingMetrics(BacktestMetrics):
    """BacktestMetrics plus a Sharpe ratio.

    The Sharpe ratio annualizes the arithmetic mean (mean * 252), as tangency.py
    does when it estimates mu, so it is not computed from the compounded
    annual_return.
    """

    def __init__(self, risk_free_rate=RISK_FREE_RATE):
        self.risk_free_rate = risk_free_rate

    def set_returns(self, returns):
        """Metrics up to the day the account is wiped out, if that happens.

        A leveraged book can lose more than everything in a single day. Past
        that point wealth is negative, and mean, standard deviation, drawdown
        and compounded return are all arithmetic on days that could not have
        been traded: they produce figures like a 1.5e17% drawdown and a Sharpe
        ratio better than the benchmark's for a portfolio that went bankrupt.
        So the series is cut at the wipeout and every metric describes only the
        days the money actually survived.
        """
        returns = returns.sort_index()
        self.wipeout_date = self.find_wipeout(returns)
        if self.wipeout_date is not None:
            returns = returns.loc[:self.wipeout_date]
        super().set_returns(returns)  # calls compute_annual_return below

        excess_return = self.returns.mean() * DAYS_IN_YEAR - self.risk_free_rate
        # A portfolio that never moves (all weights zero, or one constant return)
        # has no volatility to divide by, so its Sharpe ratio is undefined.
        self.sharpe = (excess_return / self.annual_st_dev
                       if 0 < self.annual_st_dev else float("nan"))
        if self.wipeout_date is not None:
            self.max_drawdown = 1.0  # everything was lost

    def compute_annual_return(self):
        """Annualized compounded return, or exactly -100% when all capital is lost.

        BacktestMetrics raises (1 + total_return) to a fractional power. For a
        total return at or below -100% that base is zero or negative, which in
        Python yields 0, a complex number, or NaN depending on the dtype, so the
        figure silently stops being a return. Losing everything is -100%.
        """
        total_return = (1 + self.returns).prod() - 1
        if total_return <= -1:
            self.annual_return = -1.0
            return
        self.annual_return = utils.convert_interest_rate(
            total_return, len(self.returns.index), DAYS_IN_YEAR)

    @staticmethod
    def find_wipeout(returns):
        """The first day cumulative wealth goes non-positive, or None."""
        wealth = (1 + returns.fillna(0)).cumprod()
        wiped = wealth <= 0
        return wealth.index[wiped.argmax()] if wiped.any() else None

    def print_metrics(self):
        super().print_metrics()
        print(f"Sharpe ratio: {self.sharpe:.2f}")
        if self.wipeout_date is not None:
            print(f"  WIPED OUT on {self.wipeout_date.date()}: metrics above cover only "
                  "the days up to that date")


def sp500_universe(history):
    """Universe function from wrds.load_sp500_history(): members on each date.

    The end date is the stock's last day in the index, so it is inclusive,
    as in sp500_replication.py.
    """
    def members(date):
        in_index = (history[MEMBERSHIP_START_DATE] <= date) & (
            history[MEMBERSHIP_END_DATE] >= date)
        return set(history.loc[in_index, PERMNO])
    return members


class RollingBacktester:

    def __init__(self):
        self.universe = None  # None means every column is eligible
        self.cost_bps = 0.0

    def set_returns(self, returns):
        self.returns = returns.sort_index()

    def set_strategy(self, strategy):
        self.strategy = strategy

    def set_windows(self, lookback, rebalance_frequency):
        self.lookback = lookback
        self.rebalance_frequency = rebalance_frequency

    def set_universe(self, universe):
        """universe: a function date -> set of permnos eligible on that date."""
        self.universe = universe

    def set_transaction_costs(self, cost_bps):
        """Proportional cost in basis points of the value traded, buys and sells alike."""
        self.cost_bps = cost_bps

    def compute_rebalance_dates(self):
        """The last trading day of each rebalance period."""
        dates = pd.Series(self.returns.index, index=self.returns.index)
        periods = self.returns.index.to_period(self.rebalance_frequency)
        self.rebalance_dates = set(dates.groupby(periods).max())

    def compute_window(self, day, date):
        """Trailing returns up to today's close, restricted to today's universe."""
        window = self.returns.iloc[day - self.lookback + 1:day + 1]
        if self.universe is not None:
            members = self.universe(date)
            window = window.loc[:, window.columns.isin(members)]
        return window

    def compute_positions(self):
        """Weights held on each day, decided strictly before that day opens."""
        self.positions = pd.DataFrame(
            0.0, index=self.returns.index, columns=self.returns.columns)
        self.rebalances_done = []
        weights = None

        for day, date in enumerate(self.returns.index):
            # Today is traded on weights decided at an earlier close.
            if weights is not None:
                self.positions.iloc[day] = weights

            # Only now, at today's close, may today's return inform tomorrow.
            if date in self.rebalance_dates and self.lookback <= day + 1:
                window = self.compute_window(day, date)
                # Strategies may drop permnos (missing data, not in universe):
                # those are held at zero, so every strategy fits the same frame.
                weights = self.strategy.compute_weights(window).reindex(
                    self.returns.columns, fill_value=0.0)
                self.rebalances_done.append(date)

    def compute_trades(self):
        """Share of the portfolio traded on each day: the sum of |weight changes|.

        Selling all of A to buy B counts as 200% (100% sold plus 100% bought),
        which is what a cost per unit of value traded needs. The first trade
        buys from cash, so it counts the whole initial position.
        """
        changes = self.positions.diff().fillna(self.positions)
        self.trades = changes.abs().sum(axis=1)

    def compute_strategy_returns(self):
        # Measure performance only once money is invested. The days before
        # the first rebalance have zero positions and zero returns, which
        # would drag the annual return and st-dev towards zero.
        if not self.rebalances_done:
            raise ValueError("No rebalance happened: the lookback is longer than the data.")
        invested = self.positions.index > self.rebalances_done[0]
        positions = self.positions.loc[invested]
        returns = self.returns.loc[invested]

        # Caveat: a held permno with a NaN return (e.g. after delisting) is
        # skipped by sum(), so its weight earns zero instead of its true return.
        self.missing_weight = (positions.where(returns.isna(), 0.0).abs().sum(axis=1)).max()

        # Costs are charged on the first day the new weights are held. Subtracting
        # them from that day's return ignores the cost-times-return cross term,
        # which is a fraction of a basis point.
        self.costs = self.trades.loc[invested] * self.cost_bps * BASIS_POINT
        gross_returns = (positions * returns).sum(axis=1)
        self.gross_metrics = RollingMetrics()
        self.gross_metrics.set_returns(gross_returns)
        self.strategy_metrics = RollingMetrics()
        self.strategy_metrics.set_returns(gross_returns - self.costs)

    def compute_turnover(self):
        """Mean share traded per rebalance, excluding the first entry from cash.

        Weights are held flat between rebalances, so this is turnover from
        re-optimizing only. Real holdings also drift with returns, so a
        buy-and-hold comparison would show some turnover where this shows none,
        and the transaction costs above understate costs by the same amount.
        """
        rebalance_days = self.positions.index.get_indexer(self.rebalances_done)
        # Weights chosen at a rebalance close are first held, and traded, a day later.
        trade_days = [day + 1 for day in rebalance_days[1:] if day + 1 < len(self.trades)]
        self.turnover = self.trades.iloc[trade_days].mean() if trade_days else 0.0

    def run(self):
        self.compute_rebalance_dates()
        self.compute_positions()
        self.compute_trades()
        self.compute_strategy_returns()
        self.compute_turnover()

    def annual_cost(self):
        """Average yearly return lost to transaction costs."""
        return self.costs.mean() * DAYS_IN_YEAR

    def summary(self):
        """One row of the comparison table, net of transaction costs."""
        metrics = self.strategy_metrics
        return {
            "Annual return": metrics.annual_return,
            "Annual st-dev": metrics.annual_st_dev,
            "Sharpe": metrics.sharpe,
            "Sharpe before costs": self.gross_metrics.sharpe,
            "Max drawdown": metrics.max_drawdown,
            "Turnover per rebalance": self.turnover,
            "Annual cost": self.annual_cost(),
            "Rebalances": len(self.rebalances_done),
            "Max gross": float(self.positions.abs().sum(axis=1).max()),
            "Wiped out": metrics.wipeout_date.date() if metrics.wipeout_date else "",
        }

    def print_results(self):
        self.strategy_metrics.print_metrics()
        print(f"Turnover per rebalance: {self.turnover:.1%}")
        print(f"Rebalances: {len(self.rebalances_done)}")
        print(f"Largest weight on a missing return: {self.missing_weight:.1%}")
        if self.cost_bps:
            print(f"Transaction costs at {self.cost_bps:g} bp: {self.annual_cost():.2%} a year "
                  f"(Sharpe before costs {self.gross_metrics.sharpe:.2f})")


class StrategyComparison:
    """Runs several strategies through identical RollingBacktester settings.

    strategies: dict of name -> Strategy. A dict rather than a list, because two
    strategies can share a class (tangency with and without shorts) and the
    table needs a label for each. Every strategy gets the same returns,
    universe, windows and costs, so differences come from the weights alone.
    """

    def __init__(self, strategies):
        self.strategies = strategies

    def run(self, returns, lookback, rebalance_frequency, universe=None, cost_bps=0.0):
        self.backtesters = {}
        for name, strategy in self.strategies.items():
            backtester = RollingBacktester()
            backtester.set_returns(returns)
            backtester.set_windows(lookback, rebalance_frequency)
            backtester.set_universe(universe)
            backtester.set_transaction_costs(cost_bps)
            backtester.set_strategy(strategy)
            backtester.run()
            self.backtesters[name] = backtester

        self.positions = {name: bt.positions for name, bt in self.backtesters.items()}
        # Daily returns net of costs, one column per strategy, for plots and bootstraps.
        self.returns = pd.DataFrame(
            {name: bt.strategy_metrics.returns for name, bt in self.backtesters.items()})
        self.results = pd.DataFrame(
            {name: bt.summary() for name, bt in self.backtesters.items()}).T

    def print_results(self):
        formats = {
            "Annual return": "{:.1%}",
            "Annual st-dev": "{:.1%}",
            "Sharpe": "{:.2f}",
            "Sharpe before costs": "{:.2f}",
            "Max drawdown": "{:.1%}",
            "Turnover per rebalance": "{:.1%}",
            "Annual cost": "{:.2%}",
            "Rebalances": "{:.0f}",
            "Max gross": "{:.1f}x",
        }
        print(self.results.to_string(formatters={
            column: style.format for column, style in formats.items()}))
