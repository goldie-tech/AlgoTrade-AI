
from pydantic import BaseModel, Field
from typing import Literal
from datetime import datetime, timezone


class Order(BaseModel):
    order_id: str
    trader_id: str
    stock_symbol: str
    order_type: Literal["buy", "sell"]
    quantity: int = Field(..., gt=0)
    price: float = Field(..., gt=0)
    status: Literal["pending", "filled", "cancelled"] = "pending"
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
