from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf


# ============================================================
# Paths
# ============================================================

UNIVERSE_PATH = Path("data/processed/universe/current_price_available_universe.csv")

INCOME_STATEMENT_DIR = Path(
    "data/processed/fundamentals_clean/income_statement_quarter_csv"
)

OUT_DIR = Path("data/raw/fundamentals/market_cap_history_csv")
LOG_DIR = Path("data/processed/logs")
LOG_PATH = LOG_DIR / "current_market_cap_build_log.csv"


# ============================================================
# Config
# ============================================================

SHARE_COL_CANDIDATES = [
    "weightedAverageShsOut",
    "weightedAverageShsOutDil",
]

DATE_COL_CANDIDATES = [
    "acceptedDate",
    "fillingDate",
    "filingDate",
    "date",
]

PRICE_LOOKBACK_PERIOD = "10d"


# ============================================================
# Helpers
# ============================================================

def normalize_ticker(ticker: object) -> Optional[str]:
    if pd.isna(ticker):
        return None

    ticker = str(ticker).strip().upper()

    if ticker == "":
        return None

    return ticker


def yahoo_ticker_candidates(ticker: str) -> list[str]:
    """
    Conservative Yahoo ticker candidates.

    Most normal tickers work directly.
    Some class-share tickers may need '.' -> '-'.
    Some preferred-share tickers may fail; we log those rather than forcing bad mappings.
    """
    candidates = [ticker]

    if "." in ticker:
        candidates.append(ticker.replace(".", "-"))

    # Handle some preferred-share style symbols, e.g. ALL$B -> ALL-PB.
    # This is not perfect, but useful for common Yahoo convention.
    if "$" in ticker:
        candidates.append(ticker.replace("$", "-P"))

    # Deduplicate while preserving order
    seen = set()
    out = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            out.append(c)

    return out


def find_date_column(df: pd.DataFrame) -> Optional[str]:
    for col in DATE_COL_CANDIDATES:
        if col in df.columns:
            return col
    return None


def get_latest_shares_from_income_statement(
    ticker: str,
    income_statement_dir: Path,
) -> tuple[Optional[float], Optional[str], Optional[pd.Timestamp], str]:
    """
    Return:
    - shares outstanding
    - source column
    - availability date
    - status message
    """
    path = income_statement_dir / f"{ticker}.csv"

    if not path.exists():
        return None, None, None, "missing_income_statement_file"

    df = pd.read_csv(path)

    date_col = find_date_column(df)
    if date_col is None:
        return None, None, None, "missing_date_column"

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    available_share_cols = [c for c in SHARE_COL_CANDIDATES if c in df.columns]
    if not available_share_cols:
        return None, None, None, "missing_share_columns"

    keep_cols = [date_col] + available_share_cols
    tmp = df[keep_cols].copy()

    for col in available_share_cols:
        tmp[col] = pd.to_numeric(tmp[col], errors="coerce")

    tmp = tmp.dropna(subset=[date_col]).sort_values(date_col)

    if tmp.empty:
        return None, None, None, "no_valid_dated_rows"

    # Search from latest row backward.
    # First try weightedAverageShsOut; if empty/invalid, try weightedAverageShsOutDil.
    for _, row in tmp.iloc[::-1].iterrows():
        availability_date = pd.Timestamp(row[date_col])

        for share_col in SHARE_COL_CANDIDATES:
            if share_col not in tmp.columns:
                continue

            shares = row[share_col]

            if pd.notna(shares) and float(shares) > 0:
                return float(shares), share_col, availability_date, "ok"

    return None, None, None, "no_valid_shares_outstanding"


def download_latest_yahoo_price(ticker: str) -> tuple[Optional[float], Optional[pd.Timestamp], Optional[str], str]:
    """
    Try to download latest Yahoo adjusted close / close price.

    Return:
    - price
    - price date
    - yahoo ticker used
    - status
    """
    for yahoo_ticker in yahoo_ticker_candidates(ticker):
        try:
            px = yf.download(
                yahoo_ticker,
                period=PRICE_LOOKBACK_PERIOD,
                auto_adjust=False,
                progress=False,
                threads=False,
            )
        except Exception as e:
            last_error = f"yahoo_exception:{type(e).__name__}"
            continue

        if px is None or px.empty:
            last_error = "empty_yahoo_price"
            continue

        # yfinance can return MultiIndex columns in some cases.
        if isinstance(px.columns, pd.MultiIndex):
            # Try common structures
            if ("Adj Close", yahoo_ticker) in px.columns:
                price_series = px[("Adj Close", yahoo_ticker)]
            elif ("Close", yahoo_ticker) in px.columns:
                price_series = px[("Close", yahoo_ticker)]
            elif (yahoo_ticker, "Adj Close") in px.columns:
                price_series = px[(yahoo_ticker, "Adj Close")]
            elif (yahoo_ticker, "Close") in px.columns:
                price_series = px[(yahoo_ticker, "Close")]
            else:
                last_error = "missing_price_column_multiindex"
                continue
        else:
            if "Adj Close" in px.columns:
                price_series = px["Adj Close"]
            elif "Close" in px.columns:
                price_series = px["Close"]
            else:
                last_error = "missing_price_column"
                continue

        price_series = pd.to_numeric(price_series, errors="coerce").dropna()

        if price_series.empty:
            last_error = "no_valid_price"
            continue

        price_date = pd.Timestamp(price_series.index[-1])
        price = float(price_series.iloc[-1])

        if price <= 0:
            last_error = "nonpositive_price"
            continue

        return price, price_date, yahoo_ticker, "ok"

    return None, None, None, last_error if "last_error" in locals() else "price_download_failed"


def build_market_cap_for_ticker(ticker: str) -> dict:
    shares, shares_source, shares_date, shares_status = get_latest_shares_from_income_statement(
        ticker=ticker,
        income_statement_dir=INCOME_STATEMENT_DIR,
    )

    if shares_status != "ok":
        return {
            "ticker": ticker,
            "status": shares_status,
            "marketCap": None,
            "price": None,
            "price_date": None,
            "yahoo_ticker": None,
            "shares_outstanding": shares,
            "shares_source": shares_source,
            "shares_availability_date": shares_date,
            "output_file": None,
        }

    price, price_date, yahoo_ticker, price_status = download_latest_yahoo_price(ticker)

    if price_status != "ok":
        return {
            "ticker": ticker,
            "status": price_status,
            "marketCap": None,
            "price": price,
            "price_date": price_date,
            "yahoo_ticker": yahoo_ticker,
            "shares_outstanding": shares,
            "shares_source": shares_source,
            "shares_availability_date": shares_date,
            "output_file": None,
        }

    market_cap = price * shares

    out = pd.DataFrame(
        {
            "date": [price_date.normalize()],
            "marketCap": [market_cap],
            "price": [price],
            "price_date": [price_date.normalize()],
            "yahoo_ticker": [yahoo_ticker],
            "shares_outstanding": [shares],
            "shares_source": [shares_source],
            "shares_availability_date": [shares_date.normalize()],
        }
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUT_DIR / f"{ticker}.csv"
    out.to_csv(output_file, index=False)

    return {
        "ticker": ticker,
        "status": "ok",
        "marketCap": market_cap,
        "price": price,
        "price_date": price_date,
        "yahoo_ticker": yahoo_ticker,
        "shares_outstanding": shares,
        "shares_source": shares_source,
        "shares_availability_date": shares_date,
        "output_file": str(output_file),
    }


def main() -> None:
    if not UNIVERSE_PATH.exists():
        raise FileNotFoundError(f"Universe file not found: {UNIVERSE_PATH}")

    if not INCOME_STATEMENT_DIR.exists():
        raise FileNotFoundError(f"Income statement directory not found: {INCOME_STATEMENT_DIR}")

    universe = pd.read_csv(UNIVERSE_PATH)

    if "ticker" not in universe.columns:
        raise ValueError(f"Universe file must contain a 'ticker' column: {UNIVERSE_PATH}")

    tickers = (
        universe["ticker"]
        .map(normalize_ticker)
        .dropna()
        .drop_duplicates()
        .sort_values()
        .tolist()
    )

    print(f"Universe tickers: {len(tickers):,}")
    print(f"Income statement dir: {INCOME_STATEMENT_DIR}")
    print(f"Output dir: {OUT_DIR}")
    print()

    logs = []

    for i, ticker in enumerate(tickers, start=1):
        result = build_market_cap_for_ticker(ticker)
        logs.append(result)

        if result["status"] == "ok":
            print(
                f"[{i:,}/{len(tickers):,}] {ticker}: OK | "
                f"marketCap={result['marketCap']:,.0f} | "
                f"price={result['price']:.2f} | "
                f"shares={result['shares_outstanding']:,.0f} "
                f"({result['shares_source']})"
            )
        else:
            print(f"[{i:,}/{len(tickers):,}] {ticker}: SKIP | {result['status']}")

    log_df = pd.DataFrame(logs)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_df.to_csv(LOG_PATH, index=False)

    print()
    print("Done.")
    print(f"Successful market cap files: {(log_df['status'] == 'ok').sum():,}")
    print(f"Skipped / failed: {(log_df['status'] != 'ok').sum():,}")
    print(f"Log saved to: {LOG_PATH}")

    if (log_df["status"] != "ok").any():
        print()
        print("Failure summary:")
        print(log_df["status"].value_counts().to_string())


if __name__ == "__main__":
    main()