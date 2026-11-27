
from app.models.portfolio import Portfolio
from app.models.order import Order
from app.models.trade import Trade


class PortfolioManager:

    def __init__(self):
        self.portfolios: dict[str, Portfolio] = {}
        self.reservations: dict[str, dict] = {}

    def create_portfolio(
        self,
        trader_id: str,
        initial_balance: float = 100000.0
    ) -> Portfolio:

        if trader_id in self.portfolios:
            raise ValueError("Portfolio already exists for this trader.")

        if initial_balance < 0:
            raise ValueError("Initial balance cannot be negative.")

        portfolio = Portfolio(
            trader_id=trader_id,
            cash_balance=initial_balance
        )

        self.portfolios[trader_id] = portfolio
        return portfolio

    def get_portfolio(self, trader_id: str) -> Portfolio:

        portfolio = self.portfolios.get(trader_id)

        if portfolio is None:
            raise ValueError(f"Portfolio not found for trader: {trader_id}")

        return portfolio

    def reserve_order(self, order: Order) -> None:

        if order.order_id in self.reservations:
            raise ValueError("Order already has a reservation.")

        portfolio = self.get_portfolio(order.trader_id)

        if order.order_type == "buy":

            reserved_amount = order.price * order.quantity

            already_reserved = sum(
                reservation["remaining_cash"]
                for reservation in self.reservations.values()
                if reservation["trader_id"] == order.trader_id
                and reservation["type"] == "buy"
            )

            available_cash = portfolio.cash_balance - already_reserved

            if available_cash < reserved_amount:
                raise ValueError("Insufficient available cash for order.")

            self.reservations[order.order_id] = {
                "trader_id": order.trader_id,
                "type": "buy",
                "symbol": order.stock_symbol,
                "remaining_cash": reserved_amount,
                "remaining_quantity": order.quantity
            }

        elif order.order_type == "sell":

            already_reserved = sum(
                reservation["remaining_quantity"]
                for reservation in self.reservations.values()
                if reservation["trader_id"] == order.trader_id
                and reservation["type"] == "sell"
                and reservation["symbol"] == order.stock_symbol
            )

            available_shares = (
                portfolio.holdings.get(order.stock_symbol, 0)
                - already_reserved
            )

            if available_shares < order.quantity:
                raise ValueError("Insufficient available shares for order.")

            self.reservations[order.order_id] = {
                "trader_id": order.trader_id,
                "type": "sell",
                "symbol": order.stock_symbol,
                "remaining_cash": 0.0,
                "remaining_quantity": order.quantity
            }

    def execute_trade(
        self,
        trade: Trade,
        buy_order: Order,
        sell_order: Order
    ) -> None:

        buyer = self.get_portfolio(trade.buyer_id)
        seller = self.get_portfolio(trade.seller_id)

        buy_reservation = self.reservations.get(buy_order.order_id)
        sell_reservation = self.reservations.get(sell_order.order_id)

        if not buy_reservation or not sell_reservation:
            raise ValueError("Both orders must have valid reservations.")

        if buy_reservation["type"] != "buy":
            raise ValueError("Invalid buyer reservation.")

        if sell_reservation["type"] != "sell":
            raise ValueError("Invalid seller reservation.")

        if trade.buyer_id == trade.seller_id:
            raise ValueError("A trader cannot trade with themselves.")

        if buy_reservation["remaining_quantity"] < trade.quantity:
            raise ValueError("Buyer reservation quantity exceeded.")

        if sell_reservation["remaining_quantity"] < trade.quantity:
            raise ValueError("Seller reservation quantity exceeded.")

        total_value = trade.total_value
        symbol = trade.stock_symbol

        if buyer.cash_balance < total_value:
            raise ValueError("Buyer has insufficient cash.")

        if seller.holdings.get(symbol, 0) < trade.quantity:
            raise ValueError("Seller has insufficient shares.")

        # Transfer cash and shares
        buyer.cash_balance = round(
            buyer.cash_balance - total_value, 2
        )

        buyer.holdings[symbol] = (
            buyer.holdings.get(symbol, 0) + trade.quantity
        )

        seller.cash_balance = round(
            seller.cash_balance + total_value, 2
        )

        remaining_shares = seller.holdings[symbol] - trade.quantity

        if remaining_shares == 0:
            seller.holdings.pop(symbol)
        else:
            seller.holdings[symbol] = remaining_shares

        # Reduce reserved resources
        buy_reservation["remaining_cash"] = round(
            buy_reservation["remaining_cash"]
            - buy_order.price * trade.quantity,
            2
        )

        buy_reservation["remaining_quantity"] -= trade.quantity
        sell_reservation["remaining_quantity"] -= trade.quantity

        # Remove completed reservations
        if buy_reservation["remaining_quantity"] == 0:
            self.reservations.pop(buy_order.order_id)

        if sell_reservation["remaining_quantity"] == 0:
            self.reservations.pop(sell_order.order_id)

    def release_order(self, order_id: str) -> None:

        if order_id not in self.reservations:
            raise ValueError("No reservation found for this order.")

        self.reservations.pop(order_id)
