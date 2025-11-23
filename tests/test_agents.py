import sys
import os

# Добавляем родительскую директорию в path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.economy import Economy
from environment.agents.bot_agent import RandomBot, FarmerBot, TraderBot
from environment.agents.base_agent import BaseAgent
from tests.test_economy import TestEconomy, TestTransactions

class TestBaseAgent:
    """Тесты базового агента"""
    
    def test_agent_initialization(self):
        """Тест инициализации агента"""
        agent = BaseAgent("test_agent", 100, {'food': 5, 'wood': 3})
        
        assert agent.agent_id == "test_agent"
        assert agent.money == 100
        assert agent.inventory['food'] == 5
        assert agent.inventory['wood'] == 3
        
    def test_agent_state(self):
        """Тест получения состояния агента"""
        agent = BaseAgent("test_agent", 100, {'food': 5, 'wood': 3})
        state = agent.get_state()
        
        assert state['agent_id'] == "test_agent"
        assert state['money'] == 100
        assert state['inventory']['food'] == 5
        assert state['inventory']['wood'] == 3
        
    def test_update_inventory(self):
        """Тест обновления инвентаря"""
        agent = BaseAgent("test_agent", 100, {'food': 5, 'wood': 3})
        
        # Добавляем товары и деньги
        agent.update_inventory({'food': 2, 'wood': 1}, -30)
        
        assert agent.inventory['food'] == 7
        assert agent.inventory['wood'] == 4
        assert agent.money == 70
        
    def test_decide_action_not_implemented(self):
        """Тест что decide_action требует реализации"""
        agent = BaseAgent("test_agent", 100, {'food': 5})
        economy = Economy()
        
        try:
            agent.decide_action(economy.get_market_state())
            assert False, "Should have raised NotImplementedError"
        except NotImplementedError:
            assert True

class TestRandomBot:
    """Тесты RandomBot"""
    
    def test_random_bot_initialization(self):
        """Тест инициализации RandomBot"""
        bot = RandomBot("random_bot", 100, {'food': 5, 'wood': 3})
        
        assert isinstance(bot, BaseAgent)
        assert bot.agent_id == "random_bot"
        
    def test_random_bot_actions(self):
        """Тест что RandomBot возвращает валидные действия"""
        bot = RandomBot("random_bot", 100, {'food': 5, 'wood': 3})
        economy = Economy()
        market_state = economy.get_market_state()
        
        # Тестируем несколько действий
        for _ in range(10):
            action = bot.decide_action(market_state)
            
            assert 'type' in action
            assert action['type'] in ['buy', 'sell', 'nothing']
            
            if action['type'] != 'nothing':
                assert 'good' in action
                assert 'quantity' in action
                assert action['good'] in ['food', 'wood']
                assert action['quantity'] > 0

class TestFarmerBot:
    """Тесты FarmerBot"""
    
    def test_farmer_production(self):
        """Тест что фермер производит еду"""
        farmer = FarmerBot("farmer", 100, {'food': 5, 'wood': 3})
        economy = Economy()
        market_state = economy.get_market_state()
        
        initial_food = farmer.inventory['food']
        
        # Фермер должен произвести еду при принятии решения
        farmer.decide_action(market_state)
        
        assert farmer.inventory['food'] > initial_food
        
    def test_farmer_sell_behavior(self):
        """Тест поведения продажи фермера"""
        # Фермер с большим запасом еды
        farmer = FarmerBot("farmer", 100, {'food': 10, 'wood': 3})
        economy = Economy()
        market_state = economy.get_market_state()
        
        action = farmer.decide_action(market_state)
        
        # Должен продавать когда есть излишки
        if farmer.inventory['food'] > 5:
            assert action['type'] == 'sell'
            assert action['good'] == 'food'
            assert action['quantity'] > 0

class TestTraderBot:
    """Тесты TraderBot"""
    
    def test_trader_price_memory(self):
        """Тест что трейдер запоминает цены"""
        trader = TraderBot("trader", 100, {'food': 5, 'wood': 3})
        economy = Economy()
        
        # Симулируем несколько изменений цен
        for price in [4.0, 5.0, 6.0]:
            economy.current_prices['food'] = price
            market_state = economy.get_market_state()
            trader.decide_action(market_state)
        
        # Должен запомнить цены
        assert len(trader.price_memory['food']) > 0
        
    def test_trader_analyzes_trends(self):
        """Тест что трейдер анализирует тренды"""
        trader = TraderBot("trader", 100, {'food': 5, 'wood': 3})
        economy = Economy()
        
        # Создаем восходящий тренд
        for price in [3.0, 4.0, 5.0, 6.0, 7.0]:
            economy.current_prices['food'] = price
            market_state = economy.get_market_state()
            action = trader.decide_action(market_state)
            
            # При высокой цене может продавать
            if price > 5.0 and trader.inventory['food'] > 0:
                if action['type'] == 'sell':
                    assert action['good'] == 'food'

def run_all_tests():
    """Запуск всех тестов"""
    print("=== Запуск тестов экономики ===")
    
    # Тесты экономики
    economy_test = TestEconomy()
    economy_test.test_economy_initialization()
    print("✅ test_economy_initialization passed")
    
    economy_test.test_price_calculation()
    print("✅ test_price_calculation passed")
    
    economy_test.test_market_state()
    print("✅ test_market_state passed")
    
    # Тесты транзакций
    transaction_test = TestTransactions()
    transaction_test.setup_method()
    transaction_test.test_successful_transaction()
    print("✅ test_successful_transaction passed")
    
    transaction_test.test_failed_transaction_insufficient_money()
    print("✅ test_failed_transaction_insufficient_money passed")
    
    # Тесты агентов
    base_agent_test = TestBaseAgent()
    base_agent_test.test_agent_initialization()
    print("✅ test_agent_initialization passed")
    
    base_agent_test.test_agent_state()
    print("✅ test_agent_state passed")
    
    random_bot_test = TestRandomBot()
    random_bot_test.test_random_bot_actions()
    print("✅ test_random_bot_actions passed")
    
    print("\n🎉 Все тесты прошли успешно!")

if __name__ == "__main__":
    run_all_tests()