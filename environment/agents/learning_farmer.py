from stable_baselines3 import PPO
import numpy as np

import numpy as np

import numpy as np
from stable_baselines3 import PPO
from gymnasium import spaces


class LearningFarmer:
    """RL фермер - учится устанавливать прибыльные цены"""

    def __init__(self, agent_id: str, production_cost: dict):
        self.agent_id = agent_id
        self.production_cost = production_cost

        self.money = 50
        self.inventory = {"food": 15, "wood": 5}
        self.initial_capital = 50

        self.total_sales = 0
        self.total_profit = 0
        self.unsold_inventory = 0

        self.production_rate = {"food": 2, "wood": 1} 
        self.last_production_step = 0
        self.model = None

    def init_model(self, env):
        """Инициализирует модель после создания среды"""
        self.model = PPO(
            "MlpPolicy",
            env,
            learning_rate=0.003,
            n_steps=1024,
            batch_size=64,
            n_epochs=10,
            gamma=0.95,
            verbose=0,
        )

    def _get_observation_space(self):
        """Пространство наблюдений для ценообразования"""
        return spaces.Box(
            low=0,
            high=np.inf,
            shape=(15,), 
            dtype=np.float32,
        )

    def _get_action_space(self):
        """Пространство действий - коэффициент цены относительно себестоимости"""
        return spaces.Box(
            low=np.array([0.5]), high=np.array([2.5]), shape=(1,), dtype=np.float32
        ) 

    def set_price(self, market_state: dict, good: str = "food") -> float:
        """Цена определяется RL моделью"""
        observation = self._get_observation(market_state, opponent_action=None)

        action, _ = self.model.predict(observation, deterministic=False)

        price_coefficient = float(action[0])
        
        return self._decode_price(price_coefficient, good)

    def _encode_opponent_action(self, opponent_action: dict) -> list:
        """Кодирует действие оппонента"""
        action_types = ["buy", "sell", "nothing"]
        goods = ["food", "wood"]
        encoded = [0.0] * (len(action_types) + len(goods))

        if opponent_action and 'type' in opponent_action:
            if opponent_action["type"] in action_types:
                encoded[action_types.index(opponent_action["type"])] = 1.0
            if opponent_action.get("good") in goods:
                encoded[len(action_types) + goods.index(opponent_action["good"])] = 1.0
        return encoded
    
    def _get_observation(self, market_state: dict, opponent_action: dict) -> np.ndarray:
        """Расширенное наблюдение для RL с информацией о потребителе"""
        opponent_encoded = self._encode_opponent_action(opponent_action) 
        
        consumer_demand_bonus = 0.0
        if (self.inventory.get("food", 0) > 5 or self.inventory.get("wood", 0) > 5):
            consumer_demand_bonus = 0.5

        return np.array(
            [
                self.money / 1000.0,
                self.inventory.get("food", 0) / 20.0,
                self.inventory.get("wood", 0) / 20.0,
                market_state["prices"]["food"] / 20.0,
                market_state["prices"]["wood"] / 20.0,
                market_state.get("supply", {}).get("food", 0) / 50.0,
                market_state.get("demand", {}).get("food", 0) / 50.0,
                market_state.get("supply", {}).get("wood", 0) / 50.0,
                market_state.get("demand", {}).get("wood", 0) / 50.0,
                *opponent_encoded,
                consumer_demand_bonus,
            ],
            dtype=np.float32,
        )
    def _decode_price(self, price_coefficient: float, good: str) -> float:
        """Декодирует коэффициент модели в цену, на основе СЕБЕСТОИМОСТИ"""
        production_cost = self.production_cost.get(good, 2.0)
        inventory = self.inventory.get(good, 0)

        base_price = production_cost * price_coefficient
        
        if inventory > 20:
            base_price *= 0.8
        elif inventory < 5:
            base_price *= 1.2

        final_price = max(production_cost * 0.5, base_price)
        
        return final_price

    def calculate_profit(self, sold_quantity: int, price: float, good: str):
        """Обновляет total_profit и total_sales после успешной продажи"""

        cost_of_goods_sold = self.production_cost.get(good, 0) * sold_quantity

        revenue = price * sold_quantity

        net_profit = revenue - cost_of_goods_sold 
        
        self.total_profit += net_profit
        self.total_sales += sold_quantity

    def calculate_reward(self, previous_money: float, previous_inventory: dict, market_state: dict) -> float:

        profit_bonus = self.total_profit * 5.0 

        total_inventory = sum(self.inventory.values())
        inventory_penalty = -total_inventory * 0.001 

        volume_bonus = self.total_sales * 0.1 

        no_sales_penalty = 0.0 if self.total_sales == 0 else 0.0
        
        reward = profit_bonus + inventory_penalty + volume_bonus + no_sales_penalty
        
        return reward

    def produce_goods(self, current_step: int):
        """Производство товаров"""
        if current_step - self.last_production_step >= 3: 
            for good in ["food", "wood"]:
                production = self.production_rate.get(good, 7)
                self.inventory[good] = self.inventory.get(good, 0) + production
            self.last_production_step = current_step

    def record_trade(self, current_step: int):
        """Отмечает успешную продажу"""
        pass

    def get_performance_metrics(self) -> dict:
        """Метрики эффективности фермера"""
        profit_margin = (
            self.total_profit / (self.total_profit + abs(self.total_profit) + 1)
        ) * 100
        avg_sale_size = self.total_sales / max(1, self.total_sales)

        return {
            "total_sales": self.total_sales,
            "total_profit": self.total_profit,
            "profit_margin": profit_margin,
            "avg_sale_size": avg_sale_size,
            "current_money": self.money,
            "inventory": self.inventory.copy(),
        }

    def save_model(self, path: str):
        """Сохраняет обученную модель"""
        self.model.save(path)

    def load_model(self, path: str):
        """Загружает обученную модель"""
        self.model = PPO.load(path)
