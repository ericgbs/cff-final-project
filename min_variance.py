import numpy as np
import pandas as pd
from scipy.optimize import minimize

import utils
from rolling_backtester import Strategy


class MinimumVarianceStrategy(Strategy):
    """w proportional to inv(Sigma) 1, normalized to sum to one.

    Derived from tangency (lecture 16, slide 17): w proportional to inv(Sigma)
    (mu - r_f).
    If every asset has the same expected return m, then mu - r_f = (m - r_f) 1,
    so
    w is proportional to inv(Sigma) 1 (the constant cancels when normalizing).
    With equal
    returns every portfolio has the same mean, so maximizing Sharpe =
    minimizing
    volatility. And since minimum variance does not depend on mu, assuming
    equal
    returns costs nothing.

    The leftmost point of the mean-variance frontier: it uses only the
    covariance
    matrix, so it avoids estimating expected returns, the noisiest input to
    Markowitz.
    """

    def __init__(self, long_only=False, min_coverage=0.9, min_obs_per_asset=2):
        """Settings for one minimum variance strategy.

        >>> MinimumVarianceStrategy(long_only=True).long_only
        True
        """
        self.long_only = long_only
        self.min_coverage = min_coverage
        self.min_obs_per_asset = min_obs_per_asset
        self.log = []  # one entry per rebalance, for the report

    def compute_weights(self, window):
        """Weights for one rebalance, logged for the report.

        >>> from rolling_backtester import example_returns
        >>> strategy = MinimumVarianceStrategy()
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

        # No mean returns here
        covariance = (returns.cov() * utils.DAYS_IN_YEAR).to_numpy()

        if self.long_only:
            weights, note = self.long_only_weights(covariance)
        else:
            weights, note = self.unconstrained_weights(covariance)

        self.log.append(
            {
                "date": returns.index[-1],
                "n_assets": n_assets,
                "cond_covariance": float(np.linalg.cond(covariance)),
                "expected_volatility": float(
                    np.sqrt(weights @ covariance @ weights)
                ),
                "gross_exposure": float(np.abs(weights).sum()),
                "note": note,
            }
        )
        return pd.Series(weights, index=returns.columns)

    @staticmethod
    def unconstrained_weights(covariance):
        """Closed-form minimum variance weights.

        >>> weights, note = MinimumVarianceStrategy.unconstrained_weights(
        ...     np.array([[0.04, 0.0], [0.0, 0.01]]))
        >>> weights.round(2).tolist(), note
        ([0.2, 0.8], 'ok')
        """
        # Closed form: w = inv(Sigma) 1 / (1' inv(Sigma) 1).
        # np.linalg.solve is more
        # accurate than np.linalg.inv when the matrix is not well conditioned.
        n = covariance.shape[0]
        try:
            raw = np.linalg.solve(covariance, np.ones(n))
        except np.linalg.LinAlgError:
            return (
                np.full(n, 1 / n),
                "fallback_equal_weight: singular covariance",
            )
        # Unlike tangency, the sum 1' inv(Sigma) 1 is always positive
        # when Sigma is
        # positive definite, so no sign flip is possible. Check
        # anyway for safety.
        weight_sum = raw.sum()
        if weight_sum <= 0 or np.isclose(weight_sum, 0):
            return (
                np.full(n, 1 / n),
                "fallback_equal_weight: bad normalization",
            )
        return raw / weight_sum, "ok"

    @staticmethod
    def long_only_weights(covariance):
        """Minimum variance with 0 <= w_i <= 1, by SLSQP.

        >>> weights, note = MinimumVarianceStrategy.long_only_weights(
        ...     np.array([[0.04, 0.0], [0.0, 0.01]]))
        >>> weights.round(2).tolist(), note
        ([0.2, 0.8], 'ok')
        """
        n = covariance.shape[0]

        def portfolio_variance(w):
            return w @ covariance @ w

        result = minimize(
            portfolio_variance, np.full(n, 1 / n), method="SLSQP",
            jac=lambda w: 2 * covariance @ w,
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
        strategy = MinimumVarianceStrategy(long_only=long_only)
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
        expected_vols = [
            entry["expected_volatility"] for entry in strategy.log
        ]
        print("Mean expected vol:", np.mean(expected_vols))
