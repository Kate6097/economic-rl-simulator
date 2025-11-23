import numpy as np

import numpy as np
from stable_baselines3 import PPO
from gymnasium import spaces


class LearningTrader:
    """Настоящий RL трейдер - учится максимизировать капитал"""

    def __init__(self, agent_id: str):
        self.agent_id = agent_id

        self.money = 200
        self.inventory = {"food": 3, "wood": 3}
        self.initial_wealth = 200

        self.last_trade_step = 0

        self.total_trades = 0
        self.profitable_trades = 0
        
        self.initial_trade_bonus = 5.0 
        self.trade_bonus_decay = 0.98

        self.model = None

    def init_model(self, env):
        """Инициализирует модель после создания среды"""
        self.model = PPO(
            "MlpPolicy",
            env,
            learning_rate=0.03,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            verbose=0,
        )

    def _get_observation_space(self):
        """Пространство наблюдений для RL"""
        return spaces.Box(
            low=0, high=np.inf, shape=(15,), dtype=np.float32  
        )

    def _get_action_space(self):
        """Пространство действий для RL"""
        return spaces.Discrete(13)


    def record_trade(self, current_step: int):
        """Отмечает успешную сделку и уменьшает бонус"""
        self.last_trade_step = current_step
        self.total_trades += 1

        self.initial_trade_bonus *= self.trade_bonus_decay

    def decide_action(self, market_state: dict, opponent_action: dict) -> dict:
        """Действие определяется ИСКЛЮЧИТЕЛЬНО моделью RL"""
        observation = self._get_observation(market_state, opponent_action)

        action, _ = self.model.predict(
            observation, deterministic=False
        )

        return self._decode_action(int(action))

    def _get_observation(self, market_state: dict, opponent_action: dict) -> np.ndarray:
        """Расширенное наблюдение для RL"""
        opponent_encoded = self._encode_opponent_action(opponent_action)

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
                0.0, 
            ],
            dtype=np.float32,
        )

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

    def _decode_action(self, action: int) -> dict:
        """Декодирует действие модели, используя доступные ресурсы"""
        
        actions_map = {
            # Buy Food (0-2)
            0: {"type": "buy", "good": "food", "quantity_factor": 0.1}, # 10% денег
            1: {"type": "buy", "good": "food", "quantity_factor": 0.25}, # 25% денег
            2: {"type": "buy", "good": "food", "quantity_factor": 0.5}, # 50% денег
            # Buy Wood (3-5)
            3: {"type": "buy", "good": "wood", "quantity_factor": 0.1},
            4: {"type": "buy", "good": "wood", "quantity_factor": 0.25},
            5: {"type": "buy", "good": "wood", "quantity_factor": 0.5},
            # Sell Food (6-8)
            6: {"type": "sell", "good": "food", "quantity_factor": 0.1}, # 10% запасов
            7: {"type": "sell", "good": "food", "quantity_factor": 0.25}, 
            8: {"type": "sell", "good": "food", "quantity_factor": 0.5},
            # Sell Wood (9-11)
            9: {"type": "sell", "good": "wood", "quantity_factor": 0.1},
            10: {"type": "sell", "good": "wood", "quantity_factor": 0.25},
            11: {"type": "sell", "good": "wood", "quantity_factor": 0.5},
            # Nothing
            12: {"type": "nothing"},
        }
        
        base_action = actions_map.get(action, {"type": "nothing"})

        if base_action["type"] == "nothing":
            return base_action
        
        factor = base_action["quantity_factor"]
        good = base_action["good"]
        
        if base_action["type"] == "buy":
            base_action["quantity"] = int(round(3 * factor / 0.1)) # 3, 7, 15

        elif base_action["type"] == "sell":
            max_qty = self.inventory.get(good, 0)
            target_qty = int(max_qty * factor)
            base_action["quantity"] = max(1, target_qty) if target_qty > 0 else 0
        
        return base_action

    def calculate_reward(self, previous_money: float, previous_inventory: dict, market_state: dict) -> float:

        previous_wealth = previous_money + previous_inventory.get("food", 0) * 1.0 + previous_inventory.get("wood", 0) * 1.0

        current_wealth = self.money + self.inventory.get("food", 0) * 1.0 + self.inventory.get("wood", 0) * 1.0

        wealth_change = current_wealth - previous_wealth

        reward = wealth_change * 5.0

        if abs(wealth_change) < 0.01:
            inactivity_penalty = -20.0 
            reward += inactivity_penalty
            
        return reward
    def learn_from_experience(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
    ):
        """Обучение на основе опыта (упрощенное)"""
        pass

    def get_performance_metrics(self) -> dict:
        """Метрики эффективности трейдера"""
        success_rate = (
            (self.profitable_trades / self.total_trades * 100)
            if self.total_trades > 0
            else 0
        )
        wealth_growth = (self.money - self.initial_wealth) / self.initial_wealth * 100

        return {
            "total_trades": self.total_trades,
            "success_rate": success_rate,
            "wealth_growth": wealth_growth,
            "current_money": self.money,
            "inventory": self.inventory.copy(),
        }

    def save_model(self, path: str):
        """Сохраняет обученную модель"""
        if self.model is not None:
            self.model.save(path)

    def load_model(self, path: str):
        """Загружает обученную модель"""
        if self.model is not None:
            self.model = PPO.load(path)
