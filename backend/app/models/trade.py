
from pydantic import BaseModel, Field
from datetime import datetime, timezone


class Trade(BaseModel):
    trade_id: str
    stock_symbol: str
    buyer_id: str
    seller_id: str
    quantity: int = Field(..., gt=0)
    execution_price: float = Field(..., gt=0)
    executed_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    @property
    def total_value(self) -> float:
        return round(self.quantity * self.execution_price, 2)
