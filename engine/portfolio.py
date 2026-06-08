"""
The virtual portfolio. Tracks fake cash, holdings and profit & loss.

This is the ONLY place "money" lives, and it's all imaginary — there is no link
to any real account balance or order system.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Position:
    quantity: int = 0
    avg_price: float = 0.0


@dataclass
class Portfolio:
    starting_cash: float
    cash: float = field(init=False)
    realized_pnl: float = 0.0
    positions: dict[str, Position] = field(default_factory=dict)
    last_price: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        self.cash = self.starting_cash

    def mark(self, symbol: str, price: float) -> None:
        self.last_price[symbol] = price

    def position(self, symbol: str) -> Position:
        return self.positions.setdefault(symbol, Position())

    def buy(self, symbol: str, qty: int, price: float, charges: float) -> None:
        pos = self.position(symbol)
        cost = price * qty + charges
        self.cash -= cost
        new_qty = pos.quantity + qty
        pos.avg_price = (pos.avg_price * pos.quantity + price * qty) / new_qty if new_qty else 0.0
        pos.quantity = new_qty

    def sell(self, symbol: str, qty: int, price: float, charges: float) -> float:
        """Returns realized P&L for this sale (net of charges)."""
        pos = self.position(symbol)
        proceeds = price * qty - charges
        cost_basis = pos.avg_price * qty
        pnl = proceeds - cost_basis
        self.cash += proceeds
        pos.quantity -= qty
        if pos.quantity == 0:
            pos.avg_price = 0.0
        self.realized_pnl += pnl
        return pnl

    def holdings_value(self) -> float:
        return sum(p.quantity * self.last_price.get(s, p.avg_price)
                   for s, p in self.positions.items())

    def equity(self) -> float:
        return self.cash + self.holdings_value()

    def unrealized_pnl(self) -> float:
        total = 0.0
        for s, p in self.positions.items():
            if p.quantity:
                total += (self.last_price.get(s, p.avg_price) - p.avg_price) * p.quantity
        return total
