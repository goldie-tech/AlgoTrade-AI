
from app.models.order import Order


class OrderBook:

    def __init__(self):
        self.buy_orders: list[Order] = []
        self.sell_orders: list[Order] = []

    def add_order(self, order: Order):

        if order.order_type == "buy":
            self.buy_orders.append(order)

            self.buy_orders.sort(
                key=lambda x: x.price,
                reverse=True
            )

        elif order.order_type == "sell":
            self.sell_orders.append(order)

            self.sell_orders.sort(
                key=lambda x: x.price
            )

    def remove_order(self, order: Order):

        if order.order_type == "buy":
            self.buy_orders.remove(order)

        elif order.order_type == "sell":
            self.sell_orders.remove(order)

    def get_order_book(self):

        return {
            "buy_orders": self.buy_orders,
            "sell_orders": self.sell_orders
        }
