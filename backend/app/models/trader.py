
from pydantic import BaseModel, Field
from typing import Literal


class Trader(BaseModel):
    trader_id: str
    name: str
    trader_type: Literal["buyer", "seller", "bot"]
    balance: float = Field(default=100000.0, ge=0)
