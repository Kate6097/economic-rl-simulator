import sys
import os
import pytest

# Добавляем родительскую директорию в path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.economy import Economy
from environment.agents.bot_agent import RandomBot


def reset_setup_before_test(func):
    """Декоратор для вызова setup_method перед каждым тестом"""

    def wrapper(self):
        if hasattr(self, "setup_method"):
            self.setup_method()
        return func(self)

    return wrapper


class TestEconomy:
    """Тесты для экономической системы"""

    def test_economy_initialization(self):
        """Тест инициализации экономики"""
        economy = Economy()

        assert economy.goods == ["food", "wood"]
        assert "food" in economy.base_prices
        assert "wood" in economy.base_prices
        assert len(economy.transaction_history) == 0
        assert economy.supply["food"] == 0
        assert economy.demand["wood"] == 0

    def test_price_calculation(self):
        """Тест расчета цен"""
        economy = Economy()

        # Тестируем базовые цены
        economy.supply = {"food": 10, "wood": 5}
        economy.demand = {"food": 10, "wood": 5}
        economy.update_market([])  # Пустой список агентов

        # Цены должны быть близки к базовым
        assert economy.current_prices["food"] > 0
        assert economy.current_prices["wood"] > 0

    def test_market_state(self):
        """Тест получения состояния рынка"""
        economy = Economy()
        market_state = economy.get_market_state()

        assert "prices" in market_state
        assert "supply" in market_state
        assert "demand" in market_state
        assert "recent_transactions" in market_state
        assert isinstance(market_state["recent_transactions"], list)


class TestTransactions:
    """Тесты транзакций"""

    def setup_method(self):
        """Настройка перед каждым тестом"""
        self.economy = Economy()
        self.buyer = RandomBot("buyer", 100, {"food": 0, "wood": 0})
        self.seller = RandomBot("seller", 50, {"food": 10, "wood": 5})

    @reset_setup_before_test
    def test_successful_transaction(self):
        """Тест успешной транзакции"""
        # Начальные состояния
        initial_buyer_money = self.buyer.money
        initial_seller_money = self.seller.money
        initial_seller_food = self.seller.inventory["food"]

        # Выполняем транзакцию
        success = self.economy.process_transaction(self.buyer, self.seller, "food", 2)

        assert success == True
        assert self.buyer.money == initial_buyer_money - (
            2 * self.economy.current_prices["food"]
        )
        assert self.seller.money == initial_seller_money + (
            2 * self.economy.current_prices["food"]
        )
        assert self.buyer.inventory["food"] == 2
        assert self.seller.inventory["food"] == initial_seller_food - 2
        assert len(self.economy.transaction_history) == 1

    @reset_setup_before_test
    def test_failed_transaction_insufficient_money(self):
        self.seller.inventory["food"] = 10
        self.economy.current_prices["food"] = 100.0

        poor_buyer = RandomBot("poor_buyer", 1, {})
        success = self.economy.process_transaction(poor_buyer, self.seller, "food", 1)

        assert success == False
        assert len(self.economy.transaction_history) == 0

    @reset_setup_before_test
    def test_failed_transaction_insufficient_goods(self):
        """Тест неудачной транзакции из-за нехватки товара"""
        success = self.economy.process_transaction(
            self.buyer, self.seller, "food", 100  # Слишком много
        )

        assert success == False
        assert len(self.economy.transaction_history) == 0

    @reset_setup_before_test
    def test_self_transaction_prevention(self):
        """Тест предотвращения транзакции с самим собой"""
        agent = RandomBot("self_agent", 100, {"food": 5})

        success = self.economy.process_transaction(agent, agent, "food", 2)

        assert success == False
        assert len(self.economy.transaction_history) == 0


class TestMarketMechanics:
    """Тесты рыночной механики"""

    def test_find_trading_partner_buy(self):
        """Тест поиска партнера для покупки"""
        economy = Economy()

        buyer = RandomBot("buyer", 100, {"food": 0})
        seller = RandomBot("seller", 50, {"food": 5})
        other_agent = RandomBot("other", 50, {"food": 0})

        agents = [buyer, seller, other_agent]

        # Покупатель ищет продавца еды
        action = {"type": "buy", "good": "food", "quantity": 2}
        partner = economy.find_trading_partner(buyer, action, agents)

        assert partner == seller

    def test_find_trading_partner_sell(self):
        """Тест поиска партнера для продажи"""
        economy = Economy()

        seller = RandomBot("seller", 50, {"food": 5})
        buyer = RandomBot("buyer", 100, {"food": 0})
        poor_agent = RandomBot("poor", 1, {"food": 0})  # Нет денег

        agents = [seller, buyer, poor_agent]

        # Продавец ищет покупателя еды
        action = {"type": "sell", "good": "food", "quantity": 2}
        partner = economy.find_trading_partner(seller, action, agents)

        assert partner == buyer  # Должен найти покупателя с деньгами

    def test_find_trading_partner_no_match(self):
        """Тест когда партнер не найден"""
        economy = Economy()

        buyer = RandomBot("buyer", 100, {"food": 0})
        agents_without_food = [
            RandomBot("agent1", 50, {"wood": 5}),  # Нет еды
            RandomBot("agent2", 50, {"food": 0}),  # Нет еды
        ]

        action = {"type": "buy", "good": "food", "quantity": 2}
        partner = economy.find_trading_partner(buyer, action, agents_without_food)

        assert partner is None


if __name__ == "__main__":
    # Запуск тестов вручную
    test_class = TestEconomy()
    test_class.test_economy_initialization()
    print("✅ test_economy_initialization passed")

    test_class.test_price_calculation()
    print("✅ test_price_calculation passed")

    test_class.test_market_state()
    print("✅ test_market_state passed")

    transaction_test = TestTransactions()
    transaction_test.setup_method()
    transaction_test.test_successful_transaction()
    print("✅ test_successful_transaction passed")

    print("\n🎉 Все тесты прошли успешно!")
