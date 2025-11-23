import os
import sys
import numpy as np
from stable_baselines3 import PPO

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.multi_agent_env import MultiAgentEconomyEnv


def load_multi_agent_models():
    """Загружаем обученные multi-agent модели"""
    models_dir = "../models/multi_agent"
    models = {}
    env = MultiAgentEconomyEnv()
    print(f"Создана среда с агентами: {list(env.agents.keys())}")


    print(f" Проверяем модели в {models_dir}:")
    if os.path.exists(models_dir):
        for file in os.listdir(models_dir):
            if file.endswith(".zip"):
                print(f"   - {file}")

    for agent_name in ["rl_trader", "competing_trader", "farmer", "farmer2"]:
        model_path = os.path.join(models_dir, f"{agent_name}_model")
        full_path = model_path + ".zip"
        print(f"🔍 Пытаемся загрузить: {full_path}")

        if not os.path.exists(full_path):
            print(f" Модель {agent_name} не найдена!")
            return None

        try:
            if agent_name in env.agents:
                env.current_agent_name = agent_name
                print(f"   Установка env.current_agent_name = {agent_name}")
                
            print(f" Загружаем {agent_name}...")
            models[agent_name] = PPO.load(model_path, env=env)
            print(f" Модель {agent_name} загружена успешно!")

        except Exception as e:
            print(f" Ошибка загрузки {agent_name}: {e}")
            print(f"Попробуем загрузить без env...")
            try:
                model_temp = PPO.load(model_path)
                print(f"🔍 Модель {agent_name} имеет observation_space: {model_temp.observation_space}")
            except Exception as e2:
                print(f" Не удалось даже проанализировать модель: {e2}")
            return None

    return models, env


def analyze_multi_agent_strategy(models, env):
    """Анализируем стратегии всех агентов в multi-agent системе"""
    print("\n🔍 Анализ стратегий multi-agent системы...")

    observation, info = env.reset()
    current_agent = info["current_agent"]

    action_stats = {
        "rl_trader": {"buy_food": 0, "buy_wood": 0, "sell_food": 0, "sell_wood": 0, "nothing": 0},
        "competing_trader": {"buy_food": 0, "buy_wood": 0, "sell_food": 0, "sell_wood": 0, "nothing": 0},
        "farmer": {"low_price": 0, "medium_price": 0, "high_price": 0, "very_high_price": 0},
        "farmer2": {"low_price": 0, "medium_price": 0, "high_price": 0, "very_high_price": 0},
    }

    market_data = []
    agent_actions_history = []

    for step in range(100):
        current_agent_name = env.current_agent_name
        current_model = models.get(current_agent_name)
        
        if current_model is None:
            print(f"⚠️ Модель для {current_agent_name} не найдена, пропускаем")
            action = 0
        else:
            action, _ = current_model.predict(observation, deterministic=True)
            action = int(action)

        agent_action = {
            "step": step,
            "agent": current_agent_name,
            "action": action,
            "observation_shape": observation.shape
        }
        agent_actions_history.append(agent_action)

        if current_agent_name in ["rl_trader", "competing_trader"]:
            action_map = {0: "buy_food", 1: "buy_wood", 2: "sell_food", 3: "sell_wood", 4: "nothing"}
            action_type = action_map.get(action, "nothing")
            action_stats[current_agent_name][action_type] += 1
        else:
            action_map = {0: "low_price", 1: "medium_price", 2: "high_price", 3: "very_high_price"}
            price_strategy = action_map.get(action, "low_price") # Используем low_price как дефолт
            action_stats[current_agent_name][price_strategy] += 1

        market_state = env.economy.get_market_state()
        current_state = {
            "step": step,
            "current_agent": current_agent_name,
            "prices": market_state["prices"].copy(),
            "supply": market_state.get("supply", {}).copy(),
            "demand": market_state.get("demand", {}).copy(),
            "transactions": len(market_state.get("recent_transactions", [])),
            "agents": {
                name: {
                    "money": agent.money,
                    "inventory": agent.inventory.copy(),
                    "total_trades": getattr(agent, 'total_trades', 0),
                    "total_sales": getattr(agent, 'total_sales', 0),
                    "total_profit": getattr(agent, 'total_profit', 0),
                }
                for name, agent in env.agents.items()
            }
        }
        market_data.append(current_state)

        observation, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            print(f" Эпизод завершен на шаге {step}")
            break

    print("\n СТАТИСТИКА ДЕЙСТВИЙ АГЕНТОВ:")

    print(f"\n RL ТРЕЙДЕР:")
    total_rl = sum(action_stats["rl_trader"].values())
    for action_type, count in action_stats["rl_trader"].items():
        percentage = count / total_rl * 100 if total_rl > 0 else 0
        print(f"   {action_type}: {count} раз ({percentage:.1f}%)")

    print(f"\n КОНКУРИРУЮЩИЙ ТРЕЙДЕР:")
    total_comp = sum(action_stats["competing_trader"].values())
    for action_type, count in action_stats["competing_trader"].items():
        percentage = count / total_comp * 100 if total_comp > 0 else 0
        print(f"   {action_type}: {count} раз ({percentage:.1f}%)")

    for farmer_name in ["farmer", "farmer2"]:
        print(f"\n👨‍🌾 {farmer_name.upper()}:")
        total_farmer = sum(action_stats[farmer_name].values())
        for strategy, count in action_stats[farmer_name].items():
            percentage = count / total_farmer * 100 if total_farmer > 0 else 0
            print(f"   {strategy}: {count} раз ({percentage:.1f}%)")

    print(f"\n ЭФФЕКТИВНОСТЬ АГЕНТОВ:")
    initial_market = market_data[0]
    final_market = market_data[-1]
    initial_state = initial_market["agents"]
    final_state = final_market["agents"]
    final_prices = final_market["prices"]

    for agent_name in ["rl_trader", "competing_trader", "farmer", "farmer2", "consumer"]:
        if agent_name in initial_state and agent_name in final_state:
            initial_money = initial_state[agent_name]["money"]
            final_money = final_state[agent_name]["money"]
            money_earned = final_money - initial_money
            
            final_inventory_value = sum(
                final_state[agent_name]["inventory"].get(good, 0) * final_prices[good]
                for good in ["food", "wood"]
            )
            total_wealth = final_money + final_inventory_value
            
            print(f"\n   {agent_name.upper()}:")
            print(f"     Начальные деньги: {initial_money:.1f}")
            print(f"     Финальные деньги: {final_money:.1f}")
            print(f"     Заработано: {money_earned:.1f}")
            print(f"     Общее богатство: {total_wealth:.1f}")
            
            if agent_name in ["rl_trader", "competing_trader"]:
                trades = final_state[agent_name].get("total_trades", 0)
                print(f"     Всего сделок: {trades}")
            elif agent_name in ["farmer", "farmer2"]:
                sales = final_state[agent_name].get("total_sales", 0)
                profit = final_state[agent_name].get("total_profit", 0)
                print(f"     Продаж: {sales}, Прибыль: {profit:.1f}")

    price_changes_food = [data["prices"]["food"] for data in market_data]
    price_changes_wood = [data["prices"]["wood"] for data in market_data]
    
    total_transactions = sum(data["transactions"] for data in market_data)
    avg_food_price = np.mean(price_changes_food)
    avg_wood_price = np.mean(price_changes_wood)

    print(f"   Цена еды: от {price_changes_food[0]:.1f} до {price_changes_food[-1]:.1f}")
    print(f"   Цена дерева: от {price_changes_wood[0]:.1f} до {price_changes_wood[-1]:.1f}")
    print(f"   Средняя цена еды: {avg_food_price:.1f}")
    print(f"   Средняя цена дерева: {avg_wood_price:.1f}")
    print(f"   Всего транзакций за эпизод: {total_transactions}")

    price_volatility_food = np.std(price_changes_food)
    price_volatility_wood = np.std(price_changes_wood)
    print(f"   Волатильность цен еды: {price_volatility_food:.2f}")
    print(f"   Волатильность цен дерева: {price_volatility_wood:.2f}")

    print(f"\n ФИНАЛЬНЫЙ ИНВЕНТАРЬ:")
    for agent_name, agent_data in final_state.items():
        inventory = agent_data["inventory"]
        if sum(inventory.values()) > 0:
            print(f"   {agent_name}: еда={inventory.get('food', 0)}, дерево={inventory.get('wood', 0)}")

    print(f"\n АКТИВНОСТЬ АГЕНТОВ:")
    agent_steps = {}
    for action_data in agent_actions_history:
        agent_name = action_data["agent"]
        agent_steps[agent_name] = agent_steps.get(agent_name, 0) + 1
    
    for agent_name, steps in agent_steps.items():
        percentage = steps / len(agent_actions_history) * 100
        print(f"   {agent_name}: {steps} шагов ({percentage:.1f}%)")


def run_multi_agent_analysis():
    """Запуск комплексного анализа multi-agent системы"""
    print("ЗАПУСК КОМПЛЕКСНОГО АНАЛИЗА MULTI-AGENT СИСТЕМЫ")

    models, env = load_multi_agent_models()
    if models is None:
        print(" Не удалось загрузить модели. Сначала обучите агентов!")
        return

    analyze_multi_agent_strategy(models, env)

    print("\n🎉 MULTI-AGENT АНАЛИЗ ЗАВЕРШЕН!")


if __name__ == "__main__":
    run_multi_agent_analysis()