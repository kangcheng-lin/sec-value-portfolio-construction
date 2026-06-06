from __future__ import annotations

from pathlib import Path
import pandas as pd


INPUT_DIR = Path("data/universe_snapshots")
OUTPUT_DIR = Path("data/processed/universe")
OUTPUT_FILE = OUTPUT_DIR / "current_price_available_universe.csv"


def find_latest_snapshot(input_dir: Path) -> Path:
    """
    Find the latest SEC universe snapshot file.

    Expected examples:
    - sec_download_universe_final_20260524_174906.csv
    - sec_download_universe_final.csv
    """
    files = sorted(input_dir.glob("sec_download_universe_final*.csv"))

    if not files:
        raise FileNotFoundError(
            f"No SEC universe snapshot found in {input_dir}. "
            "Expected file pattern: sec_download_universe_final*.csv"
        )

    # Sort by modified time, newest first
    files = sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0]


def normalize_ticker(ticker: object) -> str | None:
    """
    Normalize ticker for internal use.

    Keep this conservative. Do not aggressively convert class-share symbols here,
    because SEC ticker format and Yahoo ticker format may differ. We can handle
    Yahoo mapping later in the price/market-cap script.
    """
    if pd.isna(ticker):
        return None

    ticker = str(ticker).strip().upper()

    if ticker == "":
        return None

    return ticker


def build_current_universe(input_file: Path, output_file: Path) -> pd.DataFrame:
    df = pd.read_csv(input_file)

    if "ticker" not in df.columns:
        raise ValueError(f"Input file must contain a 'ticker' column: {input_file}")

    out = pd.DataFrame()

    out["ticker"] = df["ticker"].map(normalize_ticker)

    # Keep useful metadata if available
    if "raw_ticker" in df.columns:
        out["raw_ticker"] = df["raw_ticker"]

    if "company_name_final" in df.columns:
        out["company_name"] = df["company_name_final"]
    elif "company_name" in df.columns:
        out["company_name"] = df["company_name"]

    if "exchange_source" in df.columns:
        out["exchange_source"] = df["exchange_source"]

    # For current-time portfolio construction, all tickers are treated as active.
    # These are not historical lifecycle dates.
    out["entry_date"] = "1900-01-01"
    out["exit_date"] = "2099-12-31"

    # Clean
    out = out.dropna(subset=["ticker"]).copy()
    out = out.drop_duplicates(subset=["ticker"], keep="first").copy()
    out = out.sort_values("ticker").reset_index(drop=True)

    # Reorder core columns first
    core_cols = ["ticker", "entry_date", "exit_date"]
    other_cols = [c for c in out.columns if c not in core_cols]
    out = out[core_cols + other_cols]

    output_file.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_file, index=False)

    return out


def main() -> None:
    input_file = find_latest_snapshot(INPUT_DIR)

    print(f"Using input file: {input_file}")

    out = build_current_universe(
        input_file=input_file,
        output_file=OUTPUT_FILE,
    )

    print(f"Saved current universe to: {OUTPUT_FILE}")
    print(f"Rows: {len(out):,}")
    print(f"Unique tickers: {out['ticker'].nunique():,}")
    print()
    print("Preview:")
    print(out.head(10).to_string(index=False))


if __name__ == "__main__":
    main()