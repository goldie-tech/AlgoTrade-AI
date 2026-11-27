
from pydantic import BaseModel, Field


class Portfolio(BaseModel):
    trader_id: str
    cash_balance: float = Field(default=100000.0, ge=0)
    holdings: dict[str, int] = Field(default_factory=dict)

    def get_stock_value(self, stock_prices: dict[str, float]) -> float:
        return sum(
            quantity * stock_prices.get(symbol, 0.0)
            for symbol, quantity in self.holdings.items()
        )

    def get_total_value(self, stock_prices: dict[str, float]) -> float:
        return round(
            self.cash_balance + self.get_stock_value(stock_prices),
            2
        )
