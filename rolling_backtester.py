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
        """Implemented by each strategy.

        >>> Strategy().compute_weights(example_returns())
        Traceback (most recent call last):
        NotImplementedError
        """
        raise NotImplementedError

    def clean(self, window):
        """Drop permnos with patchy history in the window, then incomplete
        days.

        >>> window = example_returns()
        >>> window.iloc[:5, 0] = float("nan")
        >>> Strategy().clean(window).columns.tolist()
        [2]
        """
        coverage = window.notna().mean()
        return window.loc[:, coverage >= self.min_coverage].dropna()


class RollingMetrics(BacktestMetrics):
    """BacktestMetrics plus a Sharpe ratio.

    The Sharpe ratio annualizes the arithmetic mean (mean * 252), as
    tangency.py
    does when it estimates mu, so it is not computed from the compounded
    annual_return.
    """

    def __init__(self, risk_free_rate=RISK_FREE_RATE):
        """Sharpe ratios use this annual risk-free rate.

        >>> RollingMetrics(0.02).risk_free_rate
        0.02
        """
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

        >>> metrics = RollingMetrics()
        >>> metrics.set_returns(example_returns()[1])
        >>> round(float(metrics.sharpe), 2), metrics.wipeout_date
        (3.21, None)
        """
        returns = returns.sort_index()
        self.wipeout_date = self.find_wipeout(returns)
        if self.wipeout_date is not None:
            returns = returns.loc[:self.wipeout_date]
        super().set_returns(returns)  # calls compute_annual_return below

        excess_return = (
            self.returns.mean() * DAYS_IN_YEAR - self.risk_free_rate
        )
        # A portfolio that never moves (all weights zero, or one
        # constant return)
        # has no volatility to divide by, so its Sharpe ratio is undefined.
        self.sharpe = (excess_return / self.annual_st_dev
                       if 0 < self.annual_st_dev else float("nan"))
        if self.wipeout_date is not None:
            self.max_drawdown = 1.0  # everything was lost

    def compute_annual_return(self):
        """Annualized compounded return, or exactly -100% when all capital is
        lost.

        BacktestMetrics raises (1 + total_return) to a fractional power. For a
        total return at or below -100% that base is zero or negative, which in
        Python yields 0, a complex number, or NaN depending on the dtype, so
        the
        figure silently stops being a return. Losing everything is -100%.

        >>> metrics = RollingMetrics()
        >>> dates = pd.bdate_range("2020-01-01", periods=2)
        >>> metrics.set_returns(pd.Series([0.1, -1.5], index=dates))
        >>> metrics.annual_return
        -1.0
        """
        total_return = (1 + self.returns).prod() - 1
        if total_return <= -1:
            self.annual_return = -1.0
            return
        self.annual_return = utils.convert_interest_rate(
            total_return, len(self.returns.index), DAYS_IN_YEAR)

    @staticmethod
    def find_wipeout(returns):
        """The first day cumulative wealth goes non-positive, or None.

        >>> dates = pd.bdate_range("2020-01-01", periods=3)
        >>> returns = pd.Series([0.1, -1.2, 0.5], index=dates)
        >>> RollingMetrics.find_wipeout(returns).date()
        datetime.date(2020, 1, 2)
        >>> RollingMetrics.find_wipeout(returns.iloc[:1]) is None
        True
        """
        wealth = (1 + returns.fillna(0)).cumprod()
        wiped = wealth <= 0
        return wealth.index[wiped.argmax()] if wiped.any() else None

    def print_metrics(self):
        """BacktestMetrics output plus the Sharpe ratio.

        >>> metrics = RollingMetrics()
        >>> metrics.set_returns(example_returns()[1])
        >>> metrics.print_metrics()
        Annual return: 162.5%
        Annual st-dev: 30.1%
        Maximum drawdown: 3.0%
        Sharpe ratio: 3.21
        """
        super().print_metrics()
        print(f"Sharpe ratio: {self.sharpe:.2f}")
        if self.wipeout_date is not None:
            print(
                f"  WIPED OUT on {self.wipeout_date.date()}: metrics above "
                "cover only "
                "the days up to that date"
            )


def sp500_universe(history):
    """Universe function from wrds.load_sp500_history(): members on each date.

    The end date is the stock's last day in the index, so it is inclusive,
    as in sp500_replication.py.

    >>> history = pd.DataFrame({
    ...     PERMNO: [1, 2],
    ...     MEMBERSHIP_START_DATE: pd.to_datetime(["2000-01-01",
    ...                                            "2021-01-01"]),
    ...     MEMBERSHIP_END_DATE: pd.Timestamp("2030-01-01")})
    >>> sorted(sp500_universe(history)(pd.Timestamp("2020-06-30")))
    [1]
    """
    def members(date):
        in_index = (history[MEMBERSHIP_START_DATE] <= date) & (
            history[MEMBERSHIP_END_DATE] >= date)
        return set(history.loc[in_index, PERMNO])
    return members


class RollingBacktester:

    def __init__(self):
        """No universe filter and no costs until set.

        >>> backtester = RollingBacktester()
        >>> backtester.universe, backtester.cost_bps
        (None, 0.0)
        """
        self.universe = None  # None means every column is eligible
        self.cost_bps = 0.0

    def set_returns(self, returns):
        """Daily returns, one column per permno, in date order.

        >>> backtester = RollingBacktester()
        >>> backtester.set_returns(example_returns().iloc[::-1])
        >>> bool(backtester.returns.index.is_monotonic_increasing)
        True
        """
        self.returns = returns.sort_index()

    def set_strategy(self, strategy):
        """Any object with compute_weights(window).

        >>> backtester = RollingBacktester()
        >>> backtester.set_strategy(Strategy())
        >>> type(backtester.strategy).__name__
        'Strategy'
        """
        self.strategy = strategy

    def set_windows(self, lookback, rebalance_frequency):
        """Trailing days per window and a pandas period code.

        >>> backtester = RollingBacktester()
        >>> backtester.set_windows(252, "Q")
        >>> backtester.lookback, backtester.rebalance_frequency
        (252, 'Q')
        """
        self.lookback = lookback
        self.rebalance_frequency = rebalance_frequency

    def set_universe(self, universe):
        """universe: a function date -> set of permnos eligible on that date.

        >>> backtester = RollingBacktester()
        >>> backtester.set_universe(lambda date: {1})
        >>> backtester.universe(pd.Timestamp("2020-01-01"))
        {1}
        """
        self.universe = universe

    def set_transaction_costs(self, cost_bps):
        """Proportional cost in basis points of the value traded, buys and
        sells alike.

        >>> backtester = RollingBacktester()
        >>> backtester.set_transaction_costs(10)
        >>> backtester.cost_bps
        10
        """
        self.cost_bps = cost_bps

    def compute_rebalance_dates(self):
        """The last trading day of each rebalance period.

        >>> backtester = example_backtester()
        >>> sorted(date.day for date in backtester.rebalance_dates)
        [3, 10, 14]
        """
        dates = pd.Series(self.returns.index, index=self.returns.index)
        periods = self.returns.index.to_period(self.rebalance_frequency)
        self.rebalance_dates = set(dates.groupby(periods).max())

    def compute_window(self, day, date):
        """Trailing returns up to today's close, restricted to today's
        universe.

        >>> backtester = example_backtester()
        >>> backtester.set_universe(lambda date: {2})
        >>> window = backtester.compute_window(4, backtester.returns.index[4])
        >>> window.shape, window.columns.tolist()
        ((3, 1), [2])
        """
        window = self.returns.iloc[day - self.lookback + 1:day + 1]
        if self.universe is not None:
            members = self.universe(date)
            window = window.loc[:, window.columns.isin(members)]
        return window

    def compute_positions(self):
        """Weights held on each day, decided strictly before that day opens.

        >>> backtester = example_backtester()
        >>> positions = backtester.positions
        >>> positions.iloc[2].tolist(), positions.iloc[3].tolist()
        ([0.0, 0.0], [0.5, 0.5])
        """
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
                # those are held at zero, so every strategy
                # fits the same frame.
                weights = self.strategy.compute_weights(window).reindex(
                    self.returns.columns, fill_value=0.0)
                self.rebalances_done.append(date)

    def compute_trades(self):
        """Share of the portfolio traded on each day: the sum of |weight
        changes|.

        Selling all of A to buy B counts as 200% (100% sold plus 100% bought),
        which is what a cost per unit of value traded needs. The first trade
        buys from cash, so it counts the whole initial position.

        >>> backtester = example_backtester()
        >>> backtester.trades.tolist()[2:5]
        [0.0, 1.0, 0.0]
        """
        changes = self.positions.diff().fillna(self.positions)
        self.trades = changes.abs().sum(axis=1)

    def compute_strategy_returns(self):
        """Net daily returns from the day after the first rebalance.

        >>> backtester = example_backtester(cost_bps=10)
        >>> returns = backtester.strategy_metrics.returns
        >>> len(returns), float(backtester.costs.iloc[0])
        (7, 0.001)
        """
        # Measure performance only once money is invested. The days before
        # the first rebalance have zero positions and zero returns, which
        # would drag the annual return and st-dev towards zero.
        if not self.rebalances_done:
            raise ValueError(
                "No rebalance happened: the lookback is longer than the data."
            )
        invested = self.positions.index > self.rebalances_done[0]
        positions = self.positions.loc[invested]
        returns = self.returns.loc[invested]

        # Caveat: a held permno with a NaN return (e.g. after delisting) is
        # skipped by sum(), so its weight earns zero instead of its
        # true return.
        self.missing_weight = (
            positions.where(returns.isna(), 0.0).abs().sum(axis=1)
        ).max()

        # Costs are charged on the first day the new weights are
        # held. Subtracting
        # them from that day's return ignores the cost-times-return cross term,
        # which is a fraction of a basis point.
        self.costs = self.trades.loc[invested] * self.cost_bps * BASIS_POINT
        gross_returns = (positions * returns).sum(axis=1)
        self.gross_metrics = RollingMetrics()
        self.gross_metrics.set_returns(gross_returns)
        self.strategy_metrics = RollingMetrics()
        self.strategy_metrics.set_returns(gross_returns - self.costs)

    def compute_turnover(self):
        """Mean share traded per rebalance, excluding the first entry from
        cash.

        Weights are held flat between rebalances, so this is turnover from
        re-optimizing only. Real holdings also drift with returns, so a
        buy-and-hold comparison would show some turnover where this shows none,
        and the transaction costs above understate costs by the same amount.

        >>> float(example_backtester().turnover)
        0.0
        """
        rebalance_days = self.positions.index.get_indexer(self.rebalances_done)
        # Weights chosen at a rebalance close are first held, and
        # traded, a day later.
        trade_days = [
            day + 1 for day in rebalance_days[1:] if day + 1 < len(self.trades)
        ]
        self.turnover = (
            self.trades.iloc[trade_days].mean() if trade_days else 0.0
        )

    def run(self):
        """Rebalance dates, positions, trades, returns and turnover, in order.

        >>> len(example_backtester().rebalances_done)
        3
        """
        self.compute_rebalance_dates()
        self.compute_positions()
        self.compute_trades()
        self.compute_strategy_returns()
        self.compute_turnover()

    def annual_cost(self):
        """Average yearly return lost to transaction costs.

        >>> round(float(example_backtester(cost_bps=10).annual_cost()), 4)
        0.036
        """
        return self.costs.mean() * DAYS_IN_YEAR

    def summary(self):
        """One row of the comparison table, net of transaction costs.

        >>> row = example_backtester().summary()
        >>> row["Rebalances"], row["Max gross"], row["Wiped out"]
        (3, 1.0, '')
        """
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
            "Wiped out": (
                metrics.wipeout_date.date() if metrics.wipeout_date else ""
            ),
        }

    def print_results(self):
        """Metrics, turnover and costs for one run.

        >>> example_backtester().print_results()
        Annual return: 144.1%
        Annual st-dev: 11.9%
        Maximum drawdown: 1.0%
        Sharpe ratio: 7.24
        Turnover per rebalance: 0.0%
        Rebalances: 3
        Largest weight on a missing return: 0.0%
        """
        self.strategy_metrics.print_metrics()
        print(f"Turnover per rebalance: {self.turnover:.1%}")
        print(f"Rebalances: {len(self.rebalances_done)}")
        print(f"Largest weight on a missing return: {self.missing_weight:.1%}")
        if self.cost_bps:
            print(
                f"Transaction costs at {self.cost_bps:g} bp: "
                f"{self.annual_cost():.2%} a year "
                f"(Sharpe before costs {self.gross_metrics.sharpe:.2f})"
            )


def example_returns():
    """Two permnos over ten business days, shared by the doctests below.

    >>> example_returns().shape
    (10, 2)
    """
    dates = pd.bdate_range("2020-01-01", periods=10)
    return pd.DataFrame({
        1: [0.01, -0.02, 0.03, 0.00, 0.01, -0.01, 0.02, 0.01, -0.03, 0.02],
        2: [0.00, 0.01, -0.01, 0.02, 0.00, 0.01, -0.02, 0.01, 0.01, 0.00],
    }, index=dates)


def example_backtester(cost_bps=0.0):
    """A finished weekly 1/N run on example_returns(), for doctests.

    >>> example_backtester().rebalances_done[0].date()
    datetime.date(2020, 1, 3)
    """
    from equal_weight import EqualWeightStrategy  # it imports this module
    backtester = RollingBacktester()
    backtester.set_returns(example_returns())
    backtester.set_windows(lookback=3, rebalance_frequency="W")
    backtester.set_strategy(EqualWeightStrategy())
    backtester.set_transaction_costs(cost_bps)
    backtester.run()
    return backtester


class StrategyComparison:
    """Runs several strategies through identical RollingBacktester settings.

    strategies: dict of name -> Strategy. A dict rather than a list, because
    two
    strategies can share a class (tangency with and without shorts) and the
    table needs a label for each. Every strategy gets the same returns,
    universe, windows and costs, so differences come from the weights alone.
    """

    def __init__(self, strategies):
        """strategies: dict of name -> Strategy.

        >>> sorted(StrategyComparison({"a": Strategy()}).strategies)
        ['a']
        """
        self.strategies = strategies

    def run(
        self,
        returns,
        lookback,
        rebalance_frequency,
        universe=None,
        cost_bps=0.0,
    ):
        """Runs every strategy with identical settings.

        >>> from equal_weight import EqualWeightStrategy
        >>> comparison = StrategyComparison({"1/N": EqualWeightStrategy()})
        >>> comparison.run(example_returns(), 3, "W")
        >>> comparison.results.loc["1/N", "Rebalances"]
        3
        """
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

        self.positions = {
            name: bt.positions for name, bt in self.backtesters.items()
        }
        # Daily returns net of costs, one column per strategy, for
        # plots and bootstraps.
        self.returns = pd.DataFrame(
            {
                name: bt.strategy_metrics.returns
                for name, bt in self.backtesters.items()
            }
        )
        self.results = pd.DataFrame(
            {name: bt.summary() for name, bt in self.backtesters.items()}).T

    def print_results(self):
        """The comparison table, formatted.

        >>> from equal_weight import EqualWeightStrategy
        >>> comparison = StrategyComparison({"1/N": EqualWeightStrategy()})
        >>> comparison.run(example_returns(), 3, "W")
        >>> comparison.print_results()  # doctest: +ELLIPSIS
            Annual return Annual st-dev Sharpe ...
        1/N        144.1%         11.9%   7.24 ...
        """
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
