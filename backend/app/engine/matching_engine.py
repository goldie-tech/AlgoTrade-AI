
from app.engine.order_book import OrderBook
from app.engine.portfolio_manager import PortfolioManager
from app.models.order import Order
from app.models.trade import Trade


class MatchingEngine:

    def __init__(self):
        self.order_book = OrderBook()
        self.portfolio_manager = PortfolioManager()
        self.trades: list[Trade] = []
        self.trade_counter = 1

    def find_match(self):

        symbols = dict.fromkeys(
            order.stock_symbol
            for order in (
                self.order_book.buy_orders
                + self.order_book.sell_orders
            )
        )

        for symbol in symbols:

            buys = [
                order for order in self.order_book.buy_orders
                if order.stock_symbol == symbol
            ]

            sells = [
                order for order in self.order_book.sell_orders
                if order.stock_symbol == symbol
            ]

            if not buys or not sells:
                continue

            # Both lists already follow price-time priority
            best_buy = buys[0]
            best_sell = sells[0]

            if best_buy.price < best_sell.price:
                continue

            # Do not allow lower-priority orders to bypass
            # a self-trading best order.
            if best_buy.trader_id == best_sell.trader_id:
                continue

            return best_buy, best_sell

        return None

    def process_order(self, order: Order):

        # Reserve resources before accepting the order
        self.portfolio_manager.reserve_order(order)

        self.order_book.add_order(order)

        while True:

            matched_pair = self.find_match()

            if matched_pair is None:
                break

            buy_order, sell_order = matched_pair

            quantity = min(
                buy_order.quantity,
                sell_order.quantity
            )

            trade = Trade(
                trade_id=f"TR{self.trade_counter:04d}",
                stock_symbol=buy_order.stock_symbol,
                buyer_id=buy_order.trader_id,
                seller_id=sell_order.trader_id,
                quantity=quantity,
                execution_price=sell_order.price
            )

            self.portfolio_manager.execute_trade(
                trade,
                buy_order,
                sell_order
            )

            self.trades.append(trade)
            self.trade_counter += 1

            buy_order.quantity -= quantity
            sell_order.quantity -= quantity

            if buy_order.quantity == 0:
                self.order_book.remove_order(buy_order)
                buy_order.status = "filled"

            if sell_order.quantity == 0:
                self.order_book.remove_order(sell_order)
                sell_order.status = "filled"

            if buy_order.quantity > 0:
                buy_order.status = "pending"

            if sell_order.quantity > 0:
                sell_order.status = "pending"

        return self.trades

    def cancel_order(self, order_id: str):

        for order in (
            self.order_book.buy_orders
            + self.order_book.sell_orders
        ):

            if order.order_id == order_id:

                self.portfolio_manager.release_order(order_id)

                self.order_book.remove_order(order)

                order.status = "cancelled"

                return order

        raise ValueError("Pending order not found.")
