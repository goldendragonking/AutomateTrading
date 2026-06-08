"""
Realistic Indian trading costs.

This is what separates a fantasy backtest from an honest one. Every simulated
trade pays brokerage, taxes, and exchange charges — just like the real thing.
Numbers are approximate, typical-discount-broker values; adjust to match your
actual broker's rate card.

Two product types:
  - DELIVERY (CNC): you hold shares overnight. Higher STT, no brokerage at some
    brokers, but DP charges on sell.
  - INTRADAY (MIS): buy & sell same day. Lower STT, small brokerage per leg.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Product(str, Enum):
    DELIVERY = "DELIVERY"
    INTRADAY = "INTRADAY"


@dataclass
class CostModel:
    product: Product = Product.DELIVERY

    # Brokerage: min(flat_per_order, pct_of_turnover). Typical discount broker.
    brokerage_flat: float = 20.0          # Rs per executed order
    brokerage_pct: float = 0.0003         # 0.03% of turnover

    # Slippage: the price moves against you between decision and fill.
    slippage_pct: float = 0.0005          # 0.05% per trade

    def _brokerage(self, turnover: float) -> float:
        if self.product == Product.DELIVERY:
            # Many discount brokers charge zero brokerage on delivery.
            return 0.0
        return min(self.brokerage_flat, turnover * self.brokerage_pct)

    def _stt(self, turnover: float, is_sell: bool) -> float:
        # Securities Transaction Tax.
        if self.product == Product.DELIVERY:
            return turnover * 0.001            # 0.1% on both buy and sell
        return turnover * 0.00025 if is_sell else 0.0  # 0.025% on sell only

    def charges(self, price: float, qty: int, is_sell: bool) -> float:
        """Total charges for ONE leg (a buy or a sell) of `qty` shares at `price`."""
        turnover = price * qty
        brokerage = self._brokerage(turnover)
        stt = self._stt(turnover, is_sell)
        exchange_txn = turnover * 0.0000345    # NSE transaction charge
        sebi = turnover * 0.000001             # SEBI turnover fee
        stamp = turnover * 0.00015 if not is_sell else 0.0  # stamp duty on buy
        gst = (brokerage + exchange_txn + sebi) * 0.18      # 18% GST

        return brokerage + stt + exchange_txn + sebi + stamp + gst

    def fill_price(self, price: float, is_buy: bool) -> float:
        """Apply slippage: you buy a touch higher and sell a touch lower."""
        adj = 1 + self.slippage_pct if is_buy else 1 - self.slippage_pct
        return price * adj


class ZeroCostModel(CostModel):
    """No brokerage, taxes, or slippage. For measuring a strategy's GROSS edge —
    i.e. whether the raw signal predicts anything before costs eat it."""

    def charges(self, price: float, qty: int, is_sell: bool) -> float:
        return 0.0

    def fill_price(self, price: float, is_buy: bool) -> float:
        return price
