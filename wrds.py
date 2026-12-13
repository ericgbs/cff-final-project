import hashlib
import os
import pathlib

import pandas as pd

THIS_DIR = pathlib.Path(__file__).resolve().parent
ENV_PATH = THIS_DIR / ".env"
CACHE_DIR = THIS_DIR / "cache"

PERMNO = "permno"
MEMBERSHIP_START_DATE = "mbrstartdt"
MEMBERSHIP_END_DATE = "mbrenddt"
DAILY_RETURN = "dlyretx"  # price change only, excludes dividends (dlyret includes them)
DATE = "dlycaldt"

SP500_HISTORY_SQL = f"""
    SELECT {PERMNO}, {MEMBERSHIP_START_DATE}, {MEMBERSHIP_END_DATE}
    FROM crsp_a_indexes.dsp500list_v2
    ORDER BY {MEMBERSHIP_START_DATE}
"""

# Each :name placeholder is filled by the params_dict key with the same name
# in load_daily_stock_data ("permnos", "start", "end").
# If you rename or add a placeholder, change that key to match.
# permnos must be a tuple of plain ints so that IN :permnos becomes IN (1, 2, ...).
DAILY_STOCK_DATA_SQL = f"""
    SELECT {PERMNO}, {DATE}, {DAILY_RETURN}
    FROM crsp.dsf_v2
    WHERE {PERMNO} IN :permnos
      AND {DATE} BETWEEN :start AND :end
    ORDER BY {PERMNO}, {DATE}
"""


def create_engine():

    # To access WRDS data, create a file with name .env in this directory
    # with the two lines, that the module dotenv can load into Python

    # WRDS_USER='<your-user-name>'
    # WRDS_PASSWORD='<your-WRDS-password>'

    from dotenv import load_dotenv
    import sqlalchemy

    load_dotenv(ENV_PATH)
    connection_url = sqlalchemy.URL.create(
        drivername="postgresql+psycopg2",
        username=os.getenv("WRDS_USER"),
        password=os.getenv("WRDS_PASSWORD"),
        host="wrds-pgdata.wharton.upenn.edu",
        port=9737,
        database="wrds",
    )
    return sqlalchemy.create_engine(connection_url, pool_pre_ping=True)


def cached_query(name, sql, date_columns_to_parse, params_dict=None, force_refresh=False):
    from sqlalchemy import text

    path = CACHE_DIR / f"{name}.parquet"
    if path.exists() and not force_refresh:
        print(f"Loading from cache: {path}")
        return pd.read_parquet(path)

    print(f"Downloading {name} from WRDS...")
    data = pd.read_sql(text(sql), create_engine(), params=params_dict, parse_dates=date_columns_to_parse)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    data.to_parquet(path)
    print(f"Saved {len(data):,} rows to cache: {path}")
    return data


def load_sp500_history(force_refresh=False):
    return cached_query(
        "sp500_historical_constituents",
        SP500_HISTORY_SQL,
        date_columns_to_parse=[MEMBERSHIP_START_DATE, MEMBERSHIP_END_DATE],
        force_refresh=force_refresh,
    )


def load_daily_stock_data(permnos, start, end, force_refresh=False):
    permnos = tuple(sorted({int(permno) for permno in permnos}))
    start = pd.Timestamp(start).date()
    end = pd.Timestamp(end).date()
    legacy_cache_path = CACHE_DIR / f"sp500_daily_stock_data_{start}_{end}.parquet"
    if legacy_cache_path.exists() and not force_refresh:
        legacy_data = pd.read_parquet(legacy_cache_path)
        cached_permnos = {int(permno) for permno in legacy_data[PERMNO].unique()}
        if set(permnos).issubset(cached_permnos):
            print(f"Loading from cache: {legacy_cache_path}")
            return legacy_data.loc[legacy_data[PERMNO].isin(permnos)]

    permno_hash = hashlib.sha256(
        ",".join(str(permno) for permno in permnos).encode()
    ).hexdigest()[:12]
    return cached_query(
        f"daily_stock_data_{start}_{end}_{permno_hash}",
        DAILY_STOCK_DATA_SQL,
        date_columns_to_parse=[DATE],
        params_dict={
            "permnos": permnos,
            "start": start,
            "end": end,
        },
        force_refresh=force_refresh,
    )
