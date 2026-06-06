from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.strategies.base.cross_sectional_base import (
    CrossSectionalBacktestBase,
    CrossSectionalConfig,
)
from src.strategies.cross_sectional.value import ValueStrategy


def main() -> None:
    # ============================================================
    # Current portfolio settings
    # ============================================================

    use_top_n = True
    universe_top_n = 1000
    sort_field = "market_cap"

    portfolio_mode = "long_only"
    selection_n = 50

    universe_tag = f"top{universe_top_n}_{sort_field}" if use_top_n else "full_universe"
    selection_tag = f"top{selection_n}_long_only"

    output_dir = Path(f"results/tables/current_value_{universe_tag}_{selection_tag}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Price window:
    # Needs to include at least the previous two completed months.
    # Keeping one year makes the price panel stable and useful for diagnostics.
    config = CrossSectionalConfig(
        lifecycle_path="data/processed/universe/current_price_available_universe.csv",

        balance_sheet_dir="data/processed/fundamentals_clean/balance_sheet_quarter_csv",
        income_statement_dir="data/processed/fundamentals_clean/income_statement_quarter_csv",
        cash_flow_dir="data/processed/fundamentals_clean/cash_flow_quarter_csv",
        market_cap_dir="data/raw/fundamentals/market_cap_history_csv",

        price_cache_path="data/raw/prices/current_yahoo_adjusted_close.parquet",
        calendar_path="data/processed/calendar/trading_calendar.csv",
        output_dir=str(output_dir),

        rebalance_frequency="monthly",

        portfolio_mode=portfolio_mode,
        selection_mode="top_n",
        selection_n=selection_n,

        long_quantile=0.20,
        short_quantile=0.20,
        selection_quantile=0.20,

        long_n=50,
        short_n=50,

        long_gross=0.50,
        short_gross=0.50,

        min_ttm_quarters=4,
        price_batch_size=50,

        # For current screening, use enough recent history to compute
        # last completed month return.
        start_date="2025-01-01",
        end_date=None,

        fmp_price_dir=None,
        prefer_fmp_prices=False,
        use_yahoo_fallback=True,

        # Generic tradability filters
        min_price=5.0,
        min_market_cap=1e6,
        min_book_equity=1e6,
        allow_negative_earnings=True,

        # Current investability universe filter
        use_top_n_universe=use_top_n,
        top_n=universe_top_n,
        universe_sort_field=sort_field,
    )

    strategy = ValueStrategy()
    base = CrossSectionalBacktestBase(config=config, strategy=strategy)

    # ============================================================
    # Load / download price panel
    # ============================================================

    tickers = base.universe_tickers_from_lifecycle()

    print(f"Universe tickers from lifecycle/current universe: {len(tickers):,}")
    print("Loading/downloading Yahoo price panel...")

    base.load_or_download_price_panel(tickers)

    if base._price_panel is None or base._price_panel.empty:
        raise ValueError("Price panel is empty.")

    signal_date = pd.Timestamp(base._price_panel.index.max())

    print(f"Using current signal date: {signal_date.date()}")
    print()

    # ============================================================
    # Build current signals
    # ============================================================

    print("Building current Value signals...")
    signals = base.build_signals_for_date(signal_date)

    if signals.empty:
        raise ValueError(
            "No signals generated. Check market cap files, fundamentals, prices, "
            "and required Value strategy fields."
        )

    # ============================================================
    # Form current portfolio
    # ============================================================

    print("Forming current portfolio...")
    membership = base.form_portfolio_membership(
        signals_at_t=signals,
        signal_date=signal_date,
        execution_date=signal_date,
    )

    if membership.empty:
        raise ValueError("Portfolio membership is empty.")

    weights = base.assign_weights(membership)

    if weights.empty:
        raise ValueError("Portfolio weights are empty.")

    # ============================================================
    # Save outputs
    # ============================================================

    raw_snapshot = base.build_raw_snapshot_for_date(signal_date)
    enriched_snapshot = strategy.enrich_raw_snapshot(
        base=base,
        raw_df=raw_snapshot.copy(),
        signal_date=signal_date,
    )
    filtered_snapshot = base.apply_signal_filters(enriched_snapshot)
    topn_snapshot = base.apply_top_n_universe_filter(filtered_snapshot)

    raw_snapshot.to_csv(output_dir / "current_raw_snapshot.csv", index=False)
    enriched_snapshot.to_csv(output_dir / "current_enriched_snapshot.csv", index=False)
    filtered_snapshot.to_csv(output_dir / "current_after_generic_filters.csv", index=False)
    topn_snapshot.to_csv(output_dir / "current_after_topn_universe_filter.csv", index=False)

    signals.to_csv(output_dir / "current_signals.csv", index=False)
    membership.to_csv(output_dir / "current_portfolio_membership.csv", index=False)
    weights.to_csv(output_dir / "current_portfolio_weights.csv", index=False)

    # Compact final portfolio file
    final_cols = [
        "signal_date",
        "execution_date",
        "ticker",
        "side",
        "weight",
        "adj_close_t",
        "adj_close_e",
        "market_cap",
        "book_equity",
        "pb",
        "fcf_yield",
        "dividend_yield_proxy",
        "mom_1m",
        "value_score",
        "rank_dividend",
        "rank_pb",
        "rank_fcf",
        "rank_reversal",
    ]

    final_cols = [c for c in final_cols if c in weights.columns]
    final_portfolio = weights[final_cols].copy()
    final_portfolio.to_csv(output_dir / "current_final_portfolio.csv", index=False)

    print()
    print("Done.")
    print(f"Output dir: {output_dir}")
    print()
    print(f"Raw snapshot: {raw_snapshot.shape}")
    print(f"After generic filters: {filtered_snapshot.shape}")
    print(f"After top-N universe filter: {topn_snapshot.shape}")
    print(f"Signals: {signals.shape}")
    print(f"Portfolio membership: {membership.shape}")
    print(f"Weights: {weights.shape}")
    print()
    print("Top portfolio names:")
    show_cols = ["ticker", "weight", "market_cap", "pb", "fcf_yield", "mom_1m", "value_score"]
    show_cols = [c for c in show_cols if c in final_portfolio.columns]
    print(final_portfolio[show_cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()