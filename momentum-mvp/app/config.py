"""All tunable parameters live here so variations can be tested without code changes."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict, replace
from typing import Any


@dataclass(frozen=True)
class StrategyConfig:
    # Universe
    min_avg_traded_value: float = 10e7      # ₹10 Cr average daily traded value
    liquidity_window: int = 63              # ~3 months of trading days
    min_price: float = 50.0
    series: tuple[str, ...] = ("EQ",)

    # Ranking
    momentum_lookback: int = 252            # ~12 months
    momentum_skip: int = 10                 # skip the most recent ~2 weeks
    vol_window: int = 252
    stock_dma: int = 200                    # stock must close above its own 200 DMA
    use_smoothness: bool = False            # v2: add % positive days rank

    # Portfolio
    top_n: int = 10
    buffer_rank: int = 25                   # keep a holding while it ranks within top 25

    # Regime filter
    use_regime_filter: bool = True
    regime_index: str = "Nifty 50"
    regime_dma: int = 200

    # Risk
    stop_loss_pct: float = 0.20             # hard stop from entry, checked daily

    # Costs (fractions of trade value) and slippage
    buy_cost_pct: float = 0.00125           # STT 0.1% + stamp duty + exchange/GST (approx.)
    sell_cost_pct: float = 0.00110          # STT 0.1% + exchange/GST (approx.)
    slippage_pct: float = 0.0015            # adverse fill vs open price
    dp_charge_per_sell: float = 16.0        # depository charge per scrip sold (approx.)

    # Backtest
    initial_capital: float = 200_000.0
    benchmark_index: str = "Nifty200 Momentum 30"

    def with_overrides(self, overrides: dict[str, Any] | None) -> "StrategyConfig":
        if not overrides:
            return self
        unknown = set(overrides) - set(asdict(self))
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        clean = {k: (tuple(v) if k == "series" else v) for k, v in overrides.items()}
        return replace(self, **clean)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def min_history(self) -> int:
        return max(self.momentum_lookback + self.momentum_skip, self.vol_window, self.stock_dma) + 1


@dataclass(frozen=True)
class Settings:
    db_path: str = field(default_factory=lambda: os.environ.get("MOMENTUM_DB", "data/momentum.db"))
    reports_dir: str = field(default_factory=lambda: os.environ.get("MOMENTUM_REPORTS", "reports"))
    telegram_bot_token: str | None = field(default_factory=lambda: os.environ.get("TELEGRAM_BOT_TOKEN"))
    telegram_chat_id: str | None = field(default_factory=lambda: os.environ.get("TELEGRAM_CHAT_ID"))


DEFAULT_CONFIG = StrategyConfig()


def get_settings() -> Settings:
    return Settings()
