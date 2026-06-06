from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.strategies.base.cross_sectional_base import (
    CrossSectionalBacktestBase,
    CrossSectionalConfig,
)
from src.strategies.cross_sectional.value import ValueStrategy


def main() -> None:
    config = CrossSectionalConfig(
        lifecycle_path="data/processed/universe/current_price_available_universe.csv",

        balance_sheet_dir="data/processed/fundamentals_clean/balance_sheet_quarter_csv",
        income_statement_dir="data/processed/fundamentals_clean/income_statement_quarter_csv",
        cash_flow_dir="data/processed/fundamentals_clean/cash_flow_quarter_csv",
        market_cap_dir="data/raw/fundamentals/market_cap_history_csv",

        price_cache_path="data/raw/prices/current_yahoo_adjusted_close.parquet",
        calendar_path="data/processed/calendar/trading_calendar.csv",
        output_dir="results/tables/debug_current_value",

        rebalance_frequency="monthly",

        portfolio_mode="long_only",
        selection_mode="top_n",
        selection_n=50,

        min_ttm_quarters=4,
        price_batch_size=50,

        start_date="2025-01-01",
        end_date=None,

        fmp_price_dir=None,
        prefer_fmp_prices=False,
        use_yahoo_fallback=True,

        min_price=5.0,
        min_market_cap=1e6,
        min_book_equity=1e6,
        allow_negative_earnings=True,

        use_top_n_universe=True,
        top_n=1000,
        universe_sort_field="market_cap",
    )

    strategy = ValueStrategy()
    base = CrossSectionalBacktestBase(config=config, strategy=strategy)

    tickers = base.universe_tickers_from_lifecycle()
    print(f"Universe tickers: {len(tickers):,}")

    base.load_or_download_price_panel(tickers)

    signal_date = pd.Timestamp(base._price_panel.index.max())
    print(f"Signal date: {signal_date.date()}")

    print("\nBuilding raw snapshot...")
    raw = base.build_raw_snapshot_for_date(signal_date)
    print("Raw snapshot:", raw.shape)

    print("\nRaw missing counts:")
    cols = [
        "adj_close_t",
        "market_cap",
        "book_equity",
        "ttm_net_income",
        "revenue",
        "operatingIncome",
        "ttm_common_dividends_paid",
        "ttm_free_cash_flow",
    ]
    for c in cols:
        if c in raw.columns:
            print(f"{c}: non-null={raw[c].notna().sum():,} / {len(raw):,}")

    enriched = strategy.enrich_raw_snapshot(
        base=base,
        raw_df=raw.copy(),
        signal_date=signal_date,
    )
    print("\nEnriched snapshot:", enriched.shape)

    print("\nEnriched missing counts:")
    cols2 = cols + ["mom_1m", "dividend_yield_proxy"]
    for c in cols2:
        if c in enriched.columns:
            print(f"{c}: non-null={enriched[c].notna().sum():,} / {len(enriched):,}")

    generic = base.apply_signal_filters(enriched)
    print("\nAfter generic filters:", generic.shape)

    topn = base.apply_top_n_universe_filter(generic)
    print("After top-N universe filter:", topn.shape)

    signals = strategy.build_signals(topn.copy())
    print("After ValueStrategy build_signals:", signals.shape)

    out_dir = Path("results/tables/debug_current_value")
    out_dir.mkdir(parents=True, exist_ok=True)

    raw.to_csv(out_dir / "debug_raw_snapshot.csv", index=False)
    enriched.to_csv(out_dir / "debug_enriched_snapshot.csv", index=False)
    generic.to_csv(out_dir / "debug_after_generic_filters.csv", index=False)
    topn.to_csv(out_dir / "debug_after_topn.csv", index=False)
    signals.to_csv(out_dir / "debug_signals.csv", index=False)

    print(f"\nSaved debug files to: {out_dir}")

    if signals.empty:
        print("\nLikely bottleneck columns in top-N universe:")
        required = [
            "market_cap",
            "book_equity",
            "ttm_free_cash_flow",
            "ttm_common_dividends_paid",
            "mom_1m",
            "dividend_yield_proxy",
        ]
        for c in required:
            if c in topn.columns:
                print(f"{c}: non-null={topn[c].notna().sum():,} / {len(topn):,}")
            else:
                print(f"{c}: COLUMN MISSING")


if __name__ == "__main__":
    main()