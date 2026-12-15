"""Equal-weight (1/N) benchmark for RollingBacktester.

Uses the same cleaning as tangency.py and risk_parity.py (Strategy.clean), so
1/N holds exactly the stocks the optimizers choose from on each rebalance date,
and the comparison isolates the effect of the weights.

Caveat: the engine holds weights flat between rebalances, which for 1/N means
rebalancing back to 1/N every day at no cost. A real 1/N portfolio drifts
towards the winners and pays to trade back at each rebalance.
"""
import pandas as pd

from rolling_backtester import Strategy


class EqualWeightStrategy(Strategy):
    """w_i = 1/N over every permno with enough history in the window."""

    def __init__(self, min_coverage=0.9):
        """Share of days a permno needs to be held.

        >>> EqualWeightStrategy(0.8).min_coverage
        0.8
        """
        self.min_coverage = min_coverage

    def compute_weights(self, window):
        """1/N over the permnos that survive Strategy.clean.

        >>> from rolling_backtester import example_returns
        >>> EqualWeightStrategy().compute_weights(example_returns()).tolist()
        [0.5, 0.5]
        """
        permnos = self.clean(window).columns
        if permnos.empty:
            raise ValueError(
                f"No permno has {self.min_coverage:.0%} coverage in the "
                "window."
            )
        return pd.Series(1 / len(permnos), index=permnos)


if __name__ == "__main__":
    import numpy as np

    from risk_parity import RiskParityStrategy
    from rolling_backtester import StrategyComparison
    from tangency import TangencyStrategy

    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2015-01-01", "2020-12-31")
    permnos = list(range(10001, 10031))
    returns = pd.DataFrame(
        rng.normal(0.0004, 0.015, (len(dates), len(permnos))),
        index=dates,
        columns=permnos,
    )
    returns.iloc[:400, 0] = np.nan  # a late IPO, dropped from early windows

    comparison = StrategyComparison({
        "Equal weight (1/N)": EqualWeightStrategy(),
        "Tangency": TangencyStrategy(),
        "Tangency, long only": TangencyStrategy(long_only=True),
        "Risk parity": RiskParityStrategy(),
    })
    for cost_bps in (0, 10):
        print(f"\nTransaction costs: {cost_bps} bp per unit traded")
        comparison.run(
            returns, lookback=252, rebalance_frequency="Q", cost_bps=cost_bps
        )
        comparison.print_results()
