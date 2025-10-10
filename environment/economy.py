class Economy:
    """Класс для управления экономической симуляцией"""

    def __init__(self):
        self.goods = ["food", "wood"]  # Доступные товары
        self.prices = {"food": 10.0, "wood": 5.0}  # Базовые цены
        self.transaction_history = []

    def calculate_price(self, good: str, supply: int, demand: int) -> float:
        """Рассчитать цену товара на основе спроса и предложения"""
        base_price = self.prices[good]
        # Простая модель: цена растет при высоком спросе, падает при высоком предложении
        price_factor = demand / (supply + 1)  # +1 чтобы избежать деления на 0
        return base_price * price_factor

    def process_transaction(
        self, buyer, seller, good: str, quantity: int, price: float
    ):
        """Обработать транзакцию между покупателем и продавцом"""
        total_cost = quantity * price

        # Проверяем возможность транзакции
        if buyer.money >= total_cost and seller.inventory.get(good, 0) >= quantity:
            # Обновляем инвентари
            buyer.update_inventory({good: quantity}, -total_cost)
            seller.update_inventory({good: -quantity}, total_cost)

            # Записываем в историю
            self.transaction_history.append(
                {
                    "buyer": buyer.agent_id,
                    "seller": seller.agent_id,
                    "good": good,
                    "quantity": quantity,
                    "price": price,
                    "total": total_cost,
                }
            )
            return True
        return False

    def get_market_state(self) -> dict:
        """Возвращает текущее состояние рынка"""
        return {
            "prices": self.prices.copy(),
            "available_goods": self.goods.copy(),
            "recent_transactions": self.transaction_history[
                -10:
            ],  # Последние 10 транзакций
        }
