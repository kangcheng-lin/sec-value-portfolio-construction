from __future__ import annotations

import numpy as np
import pandas as pd

from src.strategies.base.cross_sectional_base import CrossSectionalBacktestBase
from src.strategies.base.strategy_interface import BaseCrossSectionalStrategy


class ValueStrategy(BaseCrossSectionalStrategy):
    """
    Value strategy for current portfolio construction.

    Signals:
    - higher dividend yield proxy
    - lower price-to-book
    - higher free cash flow yield
    - more negative last completed monthly return, for mean reversion

    For current portfolio construction, the reversal component uses the
    last completed calendar-month return.

    Example:
    If running in June 2026:

        mom_1m = May month-end price / April month-end price - 1
        reversal_signal = -mom_1m
    """

    @property
    def name(self) -> str:
        return "value"

    @property
    def score_column(self) -> str:
        return "value_score"

    @property
    def sort_ascending(self) -> bool:
        return True

    def enrich_raw_snapshot(
        self,
        base: CrossSectionalBacktestBase,
        raw_df: pd.DataFrame,
        signal_date: pd.Timestamp,
    ) -> pd.DataFrame:
        df = raw_df.copy()

        # Current-portfolio reversal:
        # use last completed month return, not partial current-month return.
        df["mom_1m"] = df["ticker"].map(
            lambda t: base.get_last_completed_month_return(
                ticker=t,
                signal_date=signal_date,
            )
        )

        # Dividend yield proxy:
        # commonDividendsPaid is usually a negative cash outflow,
        # so take absolute value.
        df["dividend_yield_proxy"] = (
            df["ttm_common_dividends_paid"].abs()
            / df["market_cap"].replace(0, np.nan)
        )

        return df

    def build_signals(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        df = raw_df.copy()

        required = [
            "market_cap",
            "book_equity",
            "ttm_free_cash_flow",
            "ttm_common_dividends_paid",
            "mom_1m",
            "dividend_yield_proxy",
        ]

        df = df.dropna(subset=required).copy()

        if df.empty:
            df[self.score_column] = pd.Series(dtype=float)
            return df

        # ------------------------------------------------------------
        # Core ratios / signals
        # ------------------------------------------------------------

        # Lower price-to-book is better.
        df["pb"] = df["market_cap"] / df["book_equity"]
        df["pb_signal"] = -df["pb"]

        # Higher free cash flow yield is better.
        df["fcf_yield"] = df["ttm_free_cash_flow"] / df["market_cap"]
        df["fcf_yield_signal"] = df["fcf_yield"]

        # Higher dividend yield proxy is better.
        df["dividend_signal"] = df["dividend_yield_proxy"]

        # More negative past monthly return is preferred for mean reversion.
        df["reversal_signal"] = -df["mom_1m"]

        # ------------------------------------------------------------
        # Ranks
        # ------------------------------------------------------------

        df["rank_dividend"] = df["dividend_signal"].rank(
            method="first",
            ascending=False,
        )

        df["rank_pb"] = df["pb_signal"].rank(
            method="first",
            ascending=False,
        )

        df["rank_fcf"] = df["fcf_yield_signal"].rank(
            method="first",
            ascending=False,
        )

        df["rank_reversal"] = df["reversal_signal"].rank(
            method="first",
            ascending=False,
        )

        df[self.score_column] = (
            df["rank_dividend"]
            + df["rank_pb"]
            + df["rank_fcf"]
            + df["rank_reversal"]
        )

        return (
            df.sort_values(
                [self.score_column, "ticker"],
                ascending=[True, True],
            )
            .reset_index(drop=True)
        )