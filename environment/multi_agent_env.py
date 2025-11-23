import gymnasium as gym
import numpy as np
from typing import Dict, List, Any, Tuple
import random
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.competitive_economy import CompetitiveEconomy
from environment.agents.learning_farmer import LearningFarmer
from environment.agents.learning_trader import LearningTrader
from environment.agents.consumer import Consumer


class MultiAgentEconomyEnv(gym.Env):
    """Multi-Agent экономическая среда с поочередным обучением агентов"""

    @property
    def action_space(self):
        agent = self.agents[self.current_agent_name]
        if hasattr(agent, "_get_action_space"):
            return agent._get_action_space()
        return gym.spaces.Discrete(5)
    
    @property
    def observation_space(self):
        agent = self.agents[self.current_agent_name]
        if hasattr(agent, "_get_observation_space"):
            return agent._get_observation_space()
        return gym.spaces.Box(0, np.inf, (14,), dtype=np.float32)
    def __init__(self):
        super().__init__()

        self.economy = CompetitiveEconomy()

        self.agents = {
            "rl_trader": LearningTrader("rl_trader"),
            "competing_trader": LearningTrader("competing_trader"),
            "farmer": LearningFarmer("farmer", {"food": 3.0}),
            "farmer2": LearningFarmer("farmer2", {"food": 3.5}),
            "consumer": Consumer("consumer", population_size=100),
        }

        self.learning_agents = ["rl_trader", "competing_trader", "farmer", "farmer2"]
        self.current_agent_index = 0
        self.current_agent_name = self.learning_agents[0]

        self.current_step = 0
        self.max_steps = 100
        self.models_initialized = False

        self.action_history = {
            name: {"type": "nothing", "good": None} for name in self.learning_agents
        }

        self.current_observation = None

    def init_models(self):
        """Инициализирует RL модели всех агентов"""
        if self.models_initialized:
            return

        for agent_name, agent in self.agents.items():
            if hasattr(agent, "init_model"):
                
                self.current_agent_name = agent_name
                
                agent.init_model(self) 
                
                if hasattr(self.action_space, 'n'):
                    act_shape = self.action_space.n
                else:
                    act_shape = self.action_space.shape

        self.current_agent_name = self.learning_agents[0]
        self.models_initialized = True

    def reset(self, seed=None, options=None):
        """Сброс среды"""
        super().reset(seed=seed)

        if not self.models_initialized:
            self.init_models()

        self.current_step = 0
        self.economy = CompetitiveEconomy()
        self.current_agent_index = 0
        self.current_agent_name = self.learning_agents[0]
        self.action_history = {
            name: {"type": "nothing", "good": None} for name in self.learning_agents
        }
        self._reset_agents()

        self.current_observation = self._get_current_agent_observation()
        info = self._get_info()

        return self.current_observation, info

    def _reset_agents(self):
        """Сброс состояний всех агентов"""
        self.agents["rl_trader"].money = 200
        self.agents["rl_trader"].inventory = {"food": 3, "wood": 3}
        self.agents["rl_trader"].last_trade_step = 0
        self.agents["rl_trader"].total_trades = 0
        self.agents["rl_trader"].profitable_trades = 0

        self.agents["competing_trader"].money = 200
        self.agents["competing_trader"].inventory = {"food": 3, "wood": 3}
        self.agents["competing_trader"].last_trade_step = 0
        self.agents["competing_trader"].total_trades = 0
        self.agents["competing_trader"].profitable_trades = 0

        self.agents["farmer"].money = 50
        self.agents["farmer"].inventory = {"food": 15, "wood": 5}
        self.agents["farmer"].total_sales = 0
        self.agents["farmer"].total_profit = 0

        self.agents["farmer2"].money = 50
        self.agents["farmer2"].inventory = {"food": 15, "wood": 5}
        self.agents["farmer2"].total_sales = 0
        self.agents["farmer2"].total_profit = 0

        self.agents["consumer"].money = 500
        self.agents["consumer"].inventory = {"food": 20, "wood": 10}
        self.agents["consumer"].urgency_levels = {"food": 0, "wood": 0}
        self.agents["consumer"].time_since_last_purchase = {"food": 0, "wood": 0}
    def reset(self, seed=None, options=None):
        """Сброс среды"""
        super().reset(seed=seed)

        if not self.models_initialized:
            self.init_models()

        self.current_step = 0
        self.economy = CompetitiveEconomy()
        self.current_agent_index = 0
        self.current_agent_name = self.learning_agents[0]

        self.action_history = {}
        for name in self.learning_agents:
            self.action_history[name] = {'type': 'nothing', 'good': None}

        self._reset_agents()

        self.current_observation = self._get_current_agent_observation()
        info = self._get_info()

        return self.current_observation, info

    def step(self, action):
        """Выполняет шаг для текущего агента"""
        self.current_step += 1
        current_agent_name = self.current_agent_name
        current_agent = self.agents[current_agent_name]

        previous_state = {
            "money": current_agent.money,
            "inventory": current_agent.inventory.copy(),
        }

        self._handle_production_consumption()

        market_state = self.economy.get_market_state()
        agent_action = self._decode_agent_action(
            action, current_agent_name, market_state
        )

        self.action_history[current_agent_name] = agent_action

        reward = self._process_agent_action(
            current_agent_name, agent_action, previous_state, market_state
        )

        all_agents = list(self.agents.values())
        self.economy.update_market(all_agents)

        self.current_agent_index = (self.current_agent_index + 1) % len(
            self.learning_agents
        )
        self.current_agent_name = self.learning_agents[self.current_agent_index]

        self.current_observation = self._get_current_agent_observation()

        terminated = self.current_step >= self.max_steps
        truncated = False

        info = self._get_info()
        info.update(
            {
                "current_agent": current_agent_name,
                "action_taken": agent_action,
                "reward": reward,
                "next_agent": self.current_agent_name,
            }
        )

        return self.current_observation, reward, terminated, truncated, info

    def _handle_production_consumption(self):
        """Обрабатывает производство и потребление"""
        self.agents["consumer"].consume_goods(self.current_step)
        self.agents["consumer"].update_needs(self.current_step)

        for farmer_name in ["farmer", "farmer2"]:
            farmer = self.agents[farmer_name]
            if hasattr(farmer, "produce_goods"):
                farmer.produce_goods(self.current_step)
            elif self.current_step % 20 == 0:
                if farmer_name == "farmer":
                    farmer.inventory["food"] = farmer.inventory.get(
                        "food", 0
                    ) + random.randint(3, 6)
                    farmer.inventory["wood"] = farmer.inventory.get(
                        "wood", 0
                    ) + random.randint(1, 2)
                else:
                    farmer.inventory["food"] = farmer.inventory.get(
                        "food", 0
                    ) + random.randint(1, 3)
                    farmer.inventory["wood"] = farmer.inventory.get(
                        "wood", 0
                    ) + random.randint(2, 5)

    def _decode_agent_action(
        self, action: int, agent_name: str, market_state: dict
    ) -> dict:
        """Декодирует числовое действие в действие агента"""
        if isinstance(action, np.ndarray):
            action = int(action.item())
        elif not isinstance(action, int):
            action = int(action)
        if agent_name in ["rl_trader", "competing_trader"]:
            actions_map = {
                0: {"type": "buy", "good": "food", "quantity": 1},
                1: {"type": "buy", "good": "food", "quantity": 2},
                2: {"type": "buy", "good": "food", "quantity": 3},
                3: {"type": "buy", "good": "wood", "quantity": 1},
                4: {"type": "buy", "good": "wood", "quantity": 2},
                5: {"type": "buy", "good": "wood", "quantity": 3},
                6: {"type": "sell", "good": "food", "quantity": 1},
                7: {"type": "sell", "good": "food", "quantity": 2},
                8: {"type": "sell", "good": "food", "quantity": 3},
                9: {"type": "sell", "good": "wood", "quantity": 1},
                10: {"type": "sell", "good": "wood", "quantity": 2},
                11: {"type": "sell", "good": "wood", "quantity": 3},
                12: {"type": "nothing"},
            }
            return actions_map.get(action, {"type": "nothing"})

        else:
            good = "food" if action % 2 == 0 else "wood"
            price_strategies = [0.7, 0.85, 0.95, 1.0, 1.1, 1.25, 1.5]
            strategy_index = min(action, len(price_strategies) - 1)
            price = market_state["prices"][good] * price_strategies[strategy_index]

            return {"type": "set_price", "good": good, "price": price}

    def _process_agent_action(
        self, agent_name: str, action: dict, previous_state: dict, market_state: dict
    ) -> float:
        """Обрабатывает действие агента и возвращает награду"""
        if action["type"] == "nothing":
            return 0.0

        buyers = []
        sellers = []

        for name, agent in self.agents.items():
            if name == "consumer":
                continue

            current_action = None
            if name == agent_name:
                current_action = action
            else:
                current_action = self.action_history.get(name)
                if not current_action or 'good' not in current_action:
                     current_action = {'type': 'nothing', 'good': None}

            if name in ["rl_trader", "competing_trader"]:
                if current_action["type"] == "buy":
                    max_price = market_state["prices"][current_action["good"]] * 0.9
                    buyers.append(
                        {
                            "agent": agent,
                            "max_price": max_price,
                            "good": current_action["good"],
                            "quantity": current_action.get("quantity", 1),
                        }
                    )
                elif (
                    current_action["type"] == "sell"
                    and agent.inventory.get(current_action["good"], 0) > 0
                ):
                    price = market_state["prices"][current_action["good"]] * 1.1 
                    sellers.append(
                        {
                            "agent": agent,
                            "price": price,
                            "good": current_action["good"],
                            "quantity": current_action.get("quantity", 1),
                        }
                    )
            
            elif name in ["farmer", "farmer2"]:
                 if current_action["type"] == "set_price":
                    if agent.inventory.get(current_action["good"], 0) > 0:
                        sellers.append(
                            {
                                "agent": agent,
                                "price": current_action["price"],
                                "good": current_action["good"],
                                "quantity": agent.inventory.get(current_action["good"], 0)
                            }
                        )
            else:
                hist_action = self.action_history[name]
                if hist_action["type"] == "buy":
                    max_price = market_state["prices"][hist_action["good"]] * 1.2
                    buyers.append(
                        {
                            "agent": agent,
                            "max_price": max_price,
                            "good": hist_action["good"],
                        }
                    )
                elif (
                    hist_action["type"] == "sell"
                    and agent.inventory.get(hist_action["good"], 0) > 0
                ):
                    price = market_state["prices"][hist_action["good"]] * 0.9
                    sellers.append(
                        {"agent": agent, "price": price, "good": hist_action["good"]}
                    )

        consumer_action = self.agents["consumer"].decide_purchase(market_state)
        if consumer_action["type"] == "buy":
            buyers.append(
                {
                    "agent": self.agents["consumer"],
                    "max_price": consumer_action["max_price"],
                    "good": consumer_action["good"],
                    "quantity": consumer_action.get("quantity", 1),
                }
            )

        successful_trades = set()
        for good in ["food", "wood"]:
            good_buyers = [b for b in buyers if b["good"] == good]
            good_sellers = [s for s in sellers if s["good"] == good]

            if good_buyers and good_sellers:
                transactions = self.economy.process_competitive_transaction(
                    good_buyers, good_sellers, good
                )

                for transaction in transactions:
                    buyer_id = transaction["buyer"]
                    seller_id = transaction["seller"]
                    successful_trades.add(buyer_id)
                    successful_trades.add(seller_id)

                    if buyer_id in self.agents:
                        self.agents[buyer_id].record_trade(self.current_step)
                    if seller_id in self.agents:
                        seller_agent = self.agents[seller_id]

                        if hasattr(seller_agent, 'calculate_profit'):
                            seller_agent.calculate_profit(
                                sold_quantity=transaction["quantity"], 
                                price=transaction["price"], 
                                good=transaction["good"]
                            )
                        
                        seller_agent.record_trade(self.current_step)

        current_agent = self.agents[agent_name]
        if hasattr(current_agent, "calculate_reward"):
            reward = current_agent.calculate_reward(
                previous_state["money"], previous_state["inventory"], market_state
            )
        else:
            current_wealth = current_agent.money + sum(
                current_agent.inventory.get(good, 0) * market_state["prices"][good]
                for good in ["food", "wood"]
            )
            previous_wealth = previous_state["money"] + sum(
                previous_state["inventory"].get(good, 0) * market_state["prices"][good]
                for good in ["food", "wood"]
            )
            reward = current_wealth - previous_wealth

        return reward

    def _get_current_agent_observation(self) -> np.ndarray:
        """Возвращает наблюдение для текущего активного агента"""
        market_state = self.economy.get_market_state()
        current_agent = self.agents[self.current_agent_name]

        if hasattr(current_agent, "_get_observation"):
            other_actions = self._get_other_agents_actions()
            return current_agent._get_observation(market_state, other_actions)
        else:
            return self._get_generic_observation(market_state, current_agent)

    def _get_other_agents_actions(self) -> dict:
        """Возвращает действия других агентов для наблюдения"""
        other_actions = {}
        for name in self.learning_agents:
            if name != self.current_agent_name:
                action = self.action_history.get(name, {})
                if not action or 'type' not in action:
                    action = {'type': 'nothing', 'good': None}
                other_actions[name] = action
        return other_actions

    def _get_generic_observation(self, market_state: dict, agent) -> np.ndarray:
        """Стандартное наблюдение для агента"""
        return np.array(
            [
                agent.money / 1000.0,
                agent.inventory.get("food", 0) / 20.0,
                agent.inventory.get("wood", 0) / 20.0,
                market_state["prices"]["food"] / 20.0,
                market_state["prices"]["wood"] / 20.0,
                market_state.get("supply", {}).get("food", 0) / 50.0,
                market_state.get("demand", {}).get("food", 0) / 50.0,
                market_state.get("supply", {}).get("wood", 0) / 50.0,
                market_state.get("demand", {}).get("wood", 0) / 50.0,
                self.current_step / self.max_steps,
                len(market_state.get("recent_transactions", [])) / 20.0,
                random.random(),
            ],
            dtype=np.float32,
        )

    def _get_info(self) -> Dict[str, Any]:
        """Возвращает дополнительную информацию"""
        market_state = self.economy.get_market_state()

        return {
            "step": self.current_step,
            "current_agent": self.current_agent_name,
            "market_prices": market_state["prices"].copy(),
            "total_transactions": len(self.economy.transaction_history),
            "agents_state": {
                name: {"money": agent.money, "inventory": agent.inventory.copy()}
                for name, agent in self.agents.items()
            },
        }

    def render(self):
        """Визуализация состояния среды"""
        print(f"\n=== Multi-Agent Step {self.current_step} ===")
        print(f"Текущий агент: {self.current_agent_name}")

        for name, agent in self.agents.items():
            print(
                f"{name}: ${agent.money:.1f}, Food: {agent.inventory.get('food', 0)}, Wood: {agent.inventory.get('wood', 0)}"
            )

        market_state = self.economy.get_market_state()
        print(
            f"Market: Food=${market_state['prices']['food']:.1f}, Wood=${market_state['prices']['wood']:.1f}"
        )
        print(f"Transactions: {len(market_state['recent_transactions'])}")

