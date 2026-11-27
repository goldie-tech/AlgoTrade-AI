
from pydantic import BaseModel, Field


class Stock(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=10)
    company_name: str
    current_price: float = Field(..., gt=0)
    available_shares: int = Field(default=10000, ge=0)
