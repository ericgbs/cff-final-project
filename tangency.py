"""Markowitz tangency portfolio for RollingBacktester.

Follows the lecture 16 conventions: annualize the mean and covariance with
* utils.DAYS_IN_YEAR (no compounding), subtract RISK_FREE_RATE, normalize the
weights to sum to one. Columns are CRSP permnos.

The engine passes only the trailing window up to the rebalance date, so every
estimate uses data available on that date and nothing later.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import utils
from rolling_backtester import Strategy

RISK_FREE_RATE = 0.04  # annual, as in lecture 16


class TangencyStrategy(Strategy):
    """w proportional to inv(Sigma) (mu - r_f), normalized to sum to one."""

    def __init__(self, risk_free_rate=RISK_FREE_RATE, long_only=False,
                 min_coverage=0.9, min_obs_per_asset=2):
        """Settings for one tangency strategy.

        >>> TangencyStrategy(risk_free_rate=0.02).risk_free_rate
        0.02
        """
        self.risk_free_rate = risk_free_rate
        self.long_only = long_only
        self.min_coverage = min_coverage
        self.min_obs_per_asset = min_obs_per_asset
        self.log = []  # one entry per rebalance, for the report

    def compute_weights(self, window):
        """Weights for one rebalance, logged for the report.

        >>> from rolling_backtester import example_returns
        >>> strategy = TangencyStrategy(risk_free_rate=0.0)
        >>> weights = strategy.compute_weights(example_returns())
        >>> round(float(weights.sum()), 6), len(strategy.log)
        (1.0, 1)
        """
        returns = self.clean(window)
        n_obs, n_assets = returns.shape
        if n_obs < self.min_obs_per_asset * n_assets:
            raise ValueError(
                f"{n_obs} observations for {n_assets} assets: the covariance "
                "matrix is "
                "singular or too noisy. Lengthen the lookback or shrink the "
                "universe."
            )

        annualized_mean_returns = returns.mean() * utils.DAYS_IN_YEAR
        annualized_covariance = returns.cov() * utils.DAYS_IN_YEAR
        excess_returns = (
            annualized_mean_returns.to_numpy() - self.risk_free_rate
        )
        covariance = annualized_covariance.to_numpy()

        if self.long_only:
            weights, note = self.long_only_weights(excess_returns, covariance)
        else:
            weights, note = self.unconstrained_weights(
                excess_returns, covariance
            )

        self.log.append({
            "date": returns.index[-1],
            "n_assets": n_assets,
            "cond_covariance": float(np.linalg.cond(covariance)),
            "gross_exposure": float(np.abs(weights).sum()),
            "short_exposure": float(weights[weights < 0].sum()),
            "note": note,
        })
        return pd.Series(weights, index=returns.columns)

    def clean(self, window):
        """Drop permnos with patchy history in the window, then incomplete
        days.

        >>> from rolling_backtester import example_returns
        >>> window = example_returns()
        >>> window.iloc[:5, 1] = float("nan")
        >>> TangencyStrategy().clean(window).columns.tolist()
        [1]
        """
        coverage = window.notna().mean()
        return window.loc[:, coverage >= self.min_coverage].dropna()

    @staticmethod
    def unconstrained_weights(excess_returns, covariance):
        """Closed-form tangency weights.

        >>> covariance = np.array([[0.04, 0.0], [0.0, 0.01]])
        >>> weights, note = TangencyStrategy.unconstrained_weights(
        ...     np.array([0.1, 0.05]), covariance)
        >>> weights.round(3).tolist(), note
        ([0.333, 0.667], 'ok')
        >>> losers = np.array([-0.1, -0.05])
        >>> TangencyStrategy.unconstrained_weights(losers, covariance)[1]
        'fallback_min_variance'
        """
        # Same as inv(covariance) @ excess_returns in the lecture solution,
        # but np.linalg.solve is more accurate when the matrix is
        # ill-conditioned.
        raw = np.linalg.solve(covariance, excess_returns)
        weight_sum = raw.sum()
        if weight_sum <= 0 or np.isclose(weight_sum, 0):
            # The lecture solution raises only when the sum is
            # close to zero. A negative
            # sum is also a problem: dividing by it flips every
            # sign, so the portfolio
            # shorts the stocks with the best estimated returns.
            # Fall back to minimum
            # variance and record it, so the report can say how
            # often this happened.
            ones = np.ones(len(excess_returns))
            min_var = np.linalg.solve(covariance, ones)
            return min_var / min_var.sum(), "fallback_min_variance"
        return raw / weight_sum, "ok"

    @staticmethod
    def long_only_weights(excess_returns, covariance):
        """Maximum Sharpe ratio with 0 <= w_i <= 1, by SLSQP.

        >>> weights, note = TangencyStrategy.long_only_weights(
        ...     np.array([0.1, 0.05]), np.array([[0.04, 0.0], [0.0, 0.01]]))
        >>> weights.round(2).tolist(), note
        ([0.33, 0.67], 'ok')
        """
        n = len(excess_returns)

        def negative_sharpe(w):
            return -(w @ excess_returns) / np.sqrt(w @ covariance @ w)

        result = minimize(
            negative_sharpe, np.full(n, 1 / n), method="SLSQP",
            bounds=[(0.0, 1.0)] * n,
            constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
        )
        if not result.success:
            return (
                np.full(n, 1 / n),
                f"fallback_equal_weight: {result.message}",
            )
        weights = np.clip(result.x, 0, None)
        return weights / weights.sum(), "ok"


if __name__ == "__main__":
    from rolling_backtester import RollingBacktester

    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2015-01-01", "2020-12-31")
    permnos = list(range(10001, 10031))
    returns = pd.DataFrame(
        rng.normal(0.0004, 0.015, (len(dates), len(permnos))),
        index=dates,
        columns=permnos,
    )
    returns.iloc[:400, 0] = np.nan  # a late IPO, dropped from early windows

    for long_only in (False, True):
        strategy = TangencyStrategy(long_only=long_only)
        backtester = RollingBacktester()
        backtester.set_returns(returns)
        backtester.set_strategy(strategy)
        backtester.set_windows(lookback=252, rebalance_frequency="Q")
        backtester.run()
        print(f"\nlong_only={long_only}")
        backtester.print_results()
        print(
            "Fallbacks:", sum(entry["note"] != "ok" for entry in strategy.log)
        )
