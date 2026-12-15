"""Equal-risk-contribution (true risk parity) portfolio for RollingBacktester.

Every stock contributes the same share of portfolio variance:

    w_i * (Sigma w)_i = (w' Sigma w) / N    for every i.

Inverse volatility (w_i proportional to 1/sigma_i) ignores correlations and
equals this portfolio only when every pairwise correlation is the same.
Here the correlations are used, and the inverse-volatility weights are
kept as the starting point and as a diagnostic: the log records how far the
two portfolios are apart at each rebalance, so the report can say whether
the correlations actually changed anything.

There is no closed form. We solve the convex problem of Spinu (2013)

    minimize 0.5 * y' Sigma y - (1/N) * sum(log y_i)   over y > 0,

whose minimizer satisfies y_i * (Sigma y)_i = 1/N, then set w = y / sum(y).
Cyclical coordinate descent (Griveau-Billion, Richard and Roncalli, 2013):
each coordinate has a closed-form update, the root of a quadratic.
Weights are positive by construction, so there is no long-only choice to make,
and mu is never estimated.

The engine passes only the trailing window up to the rebalance date, so every
estimate uses data available on that date and nothing later. Columns are
CRSP permnos.
"""
import numpy as np
import pandas as pd

import utils
from rolling_backtester import Strategy


class RiskParityStrategy(Strategy):
    """Equal risk contribution: w_i (Sigma w)_i equal for all i, weights sum to
    one."""

    def __init__(self, tolerance=1e-8, max_sweeps=10_000,
                 min_coverage=0.9, min_obs_per_asset=2):
        """Solver settings and data requirements.

        >>> RiskParityStrategy(max_sweeps=50).max_sweeps
        50
        """
        self.tolerance = tolerance
        self.max_sweeps = max_sweeps
        self.min_coverage = min_coverage
        self.min_obs_per_asset = min_obs_per_asset
        self.log = []  # one entry per rebalance, for the report

    def compute_weights(self, window):
        """Equal risk contribution weights for one rebalance.

        >>> from rolling_backtester import example_returns
        >>> strategy = RiskParityStrategy()
        >>> weights = strategy.compute_weights(example_returns())
        >>> round(float(weights.sum()), 6), strategy.log[-1]["note"]
        (1.0, 'ok')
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

        # The scale of Sigma does not change the normalized weights;
        # annualizing
        # only keeps the logged numbers comparable with tangency.py.
        covariance = (returns.cov() * utils.DAYS_IN_YEAR).to_numpy()
        inverse_vol = self.inverse_volatility_weights(covariance)
        weights, sweeps, converged = self.equal_risk_contribution_weights(
            covariance, inverse_vol)
        note = "ok"
        if not converged:
            weights, note = inverse_vol, "fallback_inverse_volatility"

        self.log.append(
            {
                "date": returns.index[-1],
                "n_assets": n_assets,
                "cond_covariance": float(np.linalg.cond(covariance)),
                "sweeps": sweeps,
                "max_risk_contribution_error": float(
                    self.max_risk_contribution_error(weights, covariance)
                ),
                # Share of the portfolio that would move if
                # correlations were ignored.
                "distance_from_inverse_vol": float(
                    0.5 * np.abs(weights - inverse_vol).sum()
                ),
                "max_weight": float(weights.max()),
                "note": note,
            }
        )
        return pd.Series(weights, index=returns.columns)

    def clean(self, window):
        """Drop permnos with patchy history in the window, then incomplete
        days.

        Same rule as TangencyStrategy.clean, plus dropping zero-variance
        columns
        (e.g. a trading halt), which would make 1/sigma infinite.

        >>> from rolling_backtester import example_returns
        >>> window = example_returns()
        >>> window[2] = 0.0
        >>> RiskParityStrategy().clean(window).columns.tolist()
        [1]
        """
        coverage = window.notna().mean()
        returns = window.loc[:, coverage >= self.min_coverage].dropna()
        return returns.loc[:, returns.std() > 0]

    @staticmethod
    def inverse_volatility_weights(covariance):
        """Weights proportional to 1 / volatility.

        >>> RiskParityStrategy.inverse_volatility_weights(
        ...     np.array([[0.04, 0.0], [0.0, 0.01]])).round(3).tolist()
        [0.333, 0.667]
        """
        inverse_vol = 1 / np.sqrt(np.diag(covariance))
        return inverse_vol / inverse_vol.sum()

    @staticmethod
    def risk_contributions(weights, covariance):
        """Each stock's share of portfolio variance; sums to one.

        >>> covariance = np.array([[0.04, 0.0], [0.0, 0.01]])
        >>> RiskParityStrategy.risk_contributions(
        ...     np.array([0.5, 0.5]), covariance).round(2).tolist()
        [0.8, 0.2]
        """
        marginal = covariance @ weights
        return weights * marginal / (weights @ marginal)

    @classmethod
    def max_risk_contribution_error(cls, weights, covariance):
        """Largest |N * share - 1|: zero when every share is exactly 1/N.

        >>> covariance = np.array([[0.04, 0.0], [0.0, 0.01]])
        >>> round(float(RiskParityStrategy.max_risk_contribution_error(
        ...     np.array([1 / 3, 2 / 3]), covariance)), 6)
        0.0
        """
        n = len(weights)
        return np.abs(
            n * cls.risk_contributions(weights, covariance) - 1
        ).max()

    def equal_risk_contribution_weights(self, covariance, initial_weights):
        """Cyclical coordinate descent; returns weights, sweeps, converged.

        >>> covariance = np.array([[0.04, 0.01], [0.01, 0.01]])
        >>> strategy = RiskParityStrategy()
        >>> solve = strategy.equal_risk_contribution_weights
        >>> start = np.array([0.5, 0.5])
        >>> weights, sweeps, converged = solve(covariance, start)
        >>> error = strategy.max_risk_contribution_error(weights, covariance)
        >>> converged, round(float(error), 6)
        (True, 0.0)
        """
        n = len(initial_weights)
        budget = 1 / n
        diagonal = np.diag(covariance)

        # At the solution sum_i y_i (Sigma y)_i = 1, so start on that scale.
        y = initial_weights / np.sqrt(
            initial_weights @ covariance @ initial_weights
        )
        sigma_y = covariance @ y

        for sweep in range(1, self.max_sweeps + 1):
            for i in range(n):
                # Minimize over y_i alone: Sigma_ii y_i^2 + c y_i - budget = 0,
                # where c is the part of (Sigma y)_i that
                # comes from the other stocks.
                c = sigma_y[i] - diagonal[i] * y[i]
                new_y = (-c + np.sqrt(c * c + 4 * diagonal[i] * budget)) / (
                    2 * diagonal[i]
                )
                sigma_y += covariance[:, i] * (new_y - y[i])
                y[i] = new_y
            if np.abs(n * y * sigma_y - 1).max() < self.tolerance:
                return y / y.sum(), sweep, True
        return y / y.sum(), self.max_sweeps, False


if __name__ == "__main__":
    from rolling_backtester import RollingBacktester

    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2015-01-01", "2020-12-31")
    permnos = list(range(10001, 10031))

    # One market factor plus noise, with different betas and noise
    # levels, so the
    # correlations differ across stocks and risk parity differs from
    # inverse vol.
    market = rng.normal(0.0003, 0.010, len(dates))
    betas = rng.uniform(0.5, 1.5, len(permnos))
    noise_vols = rng.uniform(0.005, 0.025, len(permnos))
    returns = pd.DataFrame(
        np.outer(market, betas)
        + rng.normal(0, noise_vols, (len(dates), len(permnos))),
        index=dates,
        columns=permnos,
    )
    returns.iloc[:400, 0] = np.nan  # a late IPO, dropped from early windows

    strategy = RiskParityStrategy()
    backtester = RollingBacktester()
    backtester.set_returns(returns)
    backtester.set_strategy(strategy)
    backtester.set_windows(lookback=252, rebalance_frequency="Q")
    backtester.run()
    backtester.print_results()

    log = pd.DataFrame(strategy.log).set_index("date")
    print("Fallbacks:", (log["note"] != "ok").sum())
    print(log[["n_assets", "sweeps", "max_risk_contribution_error",
               "distance_from_inverse_vol", "max_weight"]].describe().round(4))
