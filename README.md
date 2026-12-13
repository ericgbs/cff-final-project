[README.md](https://github.com/user-attachments/files/36293655/README.md)
# Computing for Finance: final project

A rolling-window backtester that hands each strategy only the data available at
the time, used to compare Markowitz tangency, minimum variance and risk parity
against equal weight (1/N) on the S&P 500 using CRSP data.

## Setup

1. Install the dependencies:

   ```bash
   pip install python-dotenv sqlalchemy psycopg2-binary pyarrow scipy pandas numpy
   ```

2. Create a file called `.env` next to `wrds.py`, with your own WRDS login:

   ```
   WRDS_USER='your-username'
   WRDS_PASSWORD='your-password'
   ```

3. Run it:

   ```bash
   python project.py
   ```

The first run downloads about 3.1 million rows from WRDS and needs two DUO
approvals. It caches to `cache/`, so every run after that takes seconds and
needs no connection. Tables are written to `results/`.

**Do not commit `.env` or `cache/`.** CRSP data is licensed per WRDS user and
cannot be redistributed, so each person pulls their own copy. Both are already
in `.gitignore`.

## Specification

| Setting | Main run | Sensitivities |
|---|---|---|
| Universe | Top 50 S&P 500 members by market cap, point-in-time | Top 25 |
| Lookback | 252 trading days | 1260 days |
| Rebalance | Quarterly | |
| Shorts | Allowed, with long-only as a comparison | |
| Risk-free rate | 4% a year, as in lecture 16 | |
| Costs | 10 bp per unit traded | 0, 25, 50 bp |
| Out of sample | 2014-01-02 to 2025-12-31 | |

Every run starts investing on the same date, so all specifications cover
exactly the same days.

## Results

Nothing beats 1/N. Over 2014 to 2025, equal weight returns 10.9% a year at a
Sharpe ratio of 0.46, which matches the S&P 500 index over the same period
(11.0%, 0.46). Bootstrap differences against 1/N, using 2000 samples and 21-day
blocks, are not significant for tangency (p = 0.95), long-only tangency
(p = 0.99) or risk parity (p = 0.23). Minimum variance is significantly
**worse** (p = 0.051). This reproduces DeMiguel, Garlappi and Uppal (2009),
*Review of Financial Studies* 22(5), 1915-1953, on our own data.

Unconstrained tangency is wiped out in every specification, reaching 19,828x
gross exposure. Its Sharpe ratio stays positive because the arithmetic mean of
a heavily leveraged book is positive while compounding destroys the capital.
The metrics stop at the wipeout date, and the `Wiped out` and `Max gross`
columns make this visible in every table.

## Files

| File | Purpose |
|---|---|
| `project.py` | Runs everything: main specification, bootstrap, sensitivities |
| `rolling_backtester.py` | Engine, metrics, strategy comparison |
| `equal_weight.py` | 1/N benchmark |
| `tangency.py` | Markowitz tangency, with and without shorts |
| `min_variance.py` | Minimum variance, with and without shorts |
| `risk_parity.py` | Equal risk contribution, solved by coordinate descent |
| `BootstrapCI.py` | Bootstrap confidence intervals for Sharpe ratios |
| `cheating_demo.py` | Look-ahead bias demonstration |
| `wrds.py` `utils.py` `backtester15.py` | Course-provided support code |

## Look-ahead bias

`RollingBacktester.compute_positions` writes each day's weights before it
checks whether today is a rebalance date, so a strategy can never act on a
return from the day it is trading. `cheating_demo.py` shows what that prevents:
a strategy holding each quarter's best stocks posts a 7.25 Sharpe ratio under
the lecture 15 engine, cannot run at all under the rolling engine, and drops to
0.50 once rewritten to use only last quarter's data.
