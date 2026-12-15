"""Bootstrap confidence intervals for Sharpe ratios and Sharpe differences.

Sixty quarterly rebalances rarely separate two portfolios, so the report gives
each Sharpe ratio, and each difference against 1/N, with a 95% interval.
"""
import numpy as np
import pandas as pd

import utils
from rolling_backtester import RISK_FREE_RATE

CONFIDENCE_LEVEL = 0.95


def per_period_sharpe(returns):
    """Mean over standard deviation, not annualized, rf = 0 (as in assignment
    8).

    >>> print(f"{per_period_sharpe(np.array([0.01, 0.03])):.3f}")
    1.414
    """
    returns = np.asarray(returns, dtype=float)
    st_dev = returns.std(ddof=1)
    assert 0 < st_dev, "Sharpe ratio undefined: zero standard deviation"
    return returns.mean() / st_dev


def bootstrap_sharpe_interval(
    returns, num_samples, confidence_level=CONFIDENCE_LEVEL, block_size=1
):
    """Percentile bootstrap interval for one portfolio's per-period Sharpe
    ratio.

    Assignment 8's method, copied here so the project does not import the
    assignment file: resample the returns with replacement, seeding sample i
    with i, and take the central quantiles of the resampled Sharpe ratios.

    >>> rng = np.random.default_rng(0)
    >>> returns = rng.normal(0.001, 0.01, 1000)
    >>> low, high = bootstrap_sharpe_interval(returns, 500)
    >>> bool(low < per_period_sharpe(returns) < high)
    True
    """
    returns = np.asarray(returns, dtype=float)
    sharpes = []
    for i in range(num_samples):
        rng = np.random.default_rng(i)
        sample = returns[block_bootstrap_rows(len(returns), block_size, rng)]
        sharpes.append(per_period_sharpe(sample))
    tail = (1 - confidence_level) / 2
    return float(np.quantile(sharpes, tail)), float(
        np.quantile(sharpes, 1 - tail)
    )


def annualized_sharpe(returns, risk_free_rate=RISK_FREE_RATE):
    """Annualized Sharpe ratio of daily returns (no compounding, as in lecture
    16).

    Same formula as RollingMetrics.sharpe, but works on numpy arrays too.
    Columns of a 2-D array are treated as separate portfolios.

    >>> returns = np.array([0.01, 0.03])
    >>> round(float(annualized_sharpe(returns, risk_free_rate=0.0)), 2)
    22.45
    """
    returns = np.asarray(returns, dtype=float)
    excess = returns.mean(axis=0) * utils.DAYS_IN_YEAR - risk_free_rate
    return excess / (returns.std(axis=0, ddof=1) * np.sqrt(utils.DAYS_IN_YEAR))


def block_bootstrap_rows(n_days, block_size, rng):
    """Row numbers for one resample: random blocks of consecutive days.

    The index wraps around at the end, so every day is equally likely to be
    drawn.

    >>> rows = block_bootstrap_rows(10, 3, np.random.default_rng(0))
    >>> len(rows), bool(rows.max() < 10)
    (10, True)
    """
    n_blocks = int(np.ceil(n_days / block_size))
    starts = rng.integers(0, n_days, size=n_blocks)
    rows = (starts[:, None] + np.arange(block_size)) % n_days
    return rows.ravel()[:n_days]


def bootstrap_sharpe_difference(returns_a, returns_b, num_samples=5000,
                                risk_free_rate=RISK_FREE_RATE, block_size=1):
    """95% bootstrap interval for Sharpe(A) - Sharpe(B), resampling days in
    pairs.

    Pairing matters: both portfolios hold the same stocks, so their returns
    move
    together. Resampling the same days for both keeps that correlation, which
    makes the interval much narrower than comparing two separate intervals.

    block_size = 1 is the i.i.d. bootstrap from assignment 8. A larger
    block_size
    (e.g. 21, one month) resamples runs of consecutive days, which keeps
    volatility
    clustering and gives a more honest interval for daily data.

    >>> rng = np.random.default_rng(0)
    >>> a = pd.Series(rng.normal(0.001, 0.01, 500))
    >>> result = bootstrap_sharpe_difference(a, a, num_samples=50)
    >>> result["observed"], result["p_value"]
    (0.0, 1.0)
    """
    paired = pd.concat([returns_a, returns_b], axis=1, join="inner").dropna()
    values = paired.to_numpy()
    n_days = len(values)

    def sharpe_difference(sample):
        sharpe_a, sharpe_b = annualized_sharpe(sample, risk_free_rate)
        return sharpe_a - sharpe_b

    observed = sharpe_difference(values)
    differences = []
    for i in range(num_samples):
        rng = np.random.default_rng(i)  # same seeding idea as assignment 8
        rows = block_bootstrap_rows(n_days, block_size, rng)
        differences.append(sharpe_difference(values[rows]))

    differences = np.array(differences)
    tail = (1 - CONFIDENCE_LEVEL) / 2
    return {
        "observed": float(observed),
        "lower": float(np.quantile(differences, tail)),
        "upper": float(np.quantile(differences, 1 - tail)),
        # Share of bootstrapped differences on the other side of
        # zero, two-sided.
        "p_value": float(min(1.0, 2 * min((differences <= 0).mean(),
                                          (differences >= 0).mean()))),
        "n_days": n_days,
    }


def compare_strategies(
    returns_by_strategy, benchmark, num_samples=5000, block_size=21
):
    """One row per strategy: its Sharpe, its own CI, and its difference vs
    benchmark.

    >>> rng = np.random.default_rng(0)
    >>> a = pd.Series(rng.normal(0.001, 0.01, 300))
    >>> table = compare_strategies({"a": a, "b": a * 2}, "b", num_samples=20)
    >>> table.index.tolist(), bool(table.loc["b"].isna()["p_value"])
    (['a', 'b'], True)
    """
    rows = []
    for name, returns in returns_by_strategy.items():
        returns = returns.dropna()
        # Assignment 8 assumes rf = 0, so give it excess returns.
        excess = returns - RISK_FREE_RATE / utils.DAYS_IN_YEAR
        low, high = bootstrap_sharpe_interval(
            excess, num_samples, block_size=block_size
        )
        row = {
            "sharpe": float(annualized_sharpe(returns)),
            "sharpe_low": low * np.sqrt(utils.DAYS_IN_YEAR),
            "sharpe_high": high * np.sqrt(utils.DAYS_IN_YEAR),
            # A strategy wiped out mid-sample has a shorter
            # series than the rest,
            # so its interval covers a different period. Show the length.
            "n_days": len(returns),
        }
        if name != benchmark:
            diff = bootstrap_sharpe_difference(
                returns,
                returns_by_strategy[benchmark],
                num_samples,
                block_size=block_size,
            )
            row.update({
                f"diff_vs_{benchmark}": diff["observed"],
                "diff_low": diff["lower"],
                "diff_high": diff["upper"],
                "p_value": diff["p_value"],
            })
        rows.append(pd.Series(row, name=name))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Synthetic check: B is A plus noise, so they are strongly correlated.
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2011-01-01", "2025-12-31")  # about 60 quarters
    a = pd.Series(rng.normal(0.0005, 0.010, len(dates)), index=dates)
    b = a + pd.Series(rng.normal(-0.0001, 0.004, len(dates)), index=dates)

    table = compare_strategies({"min_variance": a, "equal_weight": b},
                               benchmark="equal_weight", num_samples=1000)
    print(table.round(3).T)
