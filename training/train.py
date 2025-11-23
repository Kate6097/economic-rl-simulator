import os
import sys
import numpy as np
import shutil

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.multi_agent_env import MultiAgentEconomyEnv
from stable_baselines3 import PPO


def cleanup_old_models():
    """Удаляем старые модели чтобы избежать конфликтов"""
    models_dir = "../models/multi_agent"
    if os.path.exists(models_dir):
        print(" Удаляем старые модели...")
        shutil.rmtree(models_dir)
        print(" Старые модели удалены")
    else:
        print(" Папка с моделями не найдена, создаем новую")


cleanup_old_models()


def train_sequential_agents():
    """Последовательно обучаем каждого агента в multi-agent среде"""
    print(" Запуск Sequential Multi-Agent обучения...")

    env = MultiAgentEconomyEnv()
    print(" Multi-Agent среда создана")

    env.init_models()
    print(" Все RL модели инициализированы")

    models = {
        "rl_trader": env.agents["rl_trader"].model,
        "competing_trader": env.agents["competing_trader"].model,
        "farmer": env.agents["farmer"].model,
        "farmer2": env.agents["farmer2"].model,
    }

    agents_order = ["rl_trader", "competing_trader", "farmer", "farmer2"]

    for iteration in range(3):
        print(f"\n Глобальная итерация {iteration + 1}/3")

        for agent_to_train in agents_order:
            print(f"\n Обучаем {agent_to_train}...")

            train_env = MultiAgentEconomyEnv()
            train_env.init_models()

            for agent_name in agents_order:
                if agent_name != agent_to_train and models[agent_name] is not None:
                    
                    train_env.current_agent_name = agent_name 
                    
                    train_env.agents[agent_name].model = models[agent_name]
                    train_env.agents[agent_name].model.set_env(train_env) 
                    train_env.agents[agent_name].model.training = False

            train_env.current_agent_name = agent_to_train 
            current_model = train_env.agents[agent_to_train].model

            if current_model is not None:
                current_model.set_env(train_env)
                current_model.learn(
                    total_timesteps=10000,
                    tb_log_name=f"{agent_to_train}_iter_{iteration}",
                    reset_num_timesteps=False,
                )

                models[agent_to_train] = current_model
                print(f" {agent_to_train} обучен")
            else:
                print(f" Модель {agent_to_train} не инициализирована")

            train_env.close()

    models_dir = "../models/multi_agent"
    os.makedirs(models_dir, exist_ok=True)

    for agent_name, model in models.items():
        if model is not None:
            model_path = os.path.join(models_dir, f"{agent_name}_model")
            model.save(model_path)
            print(f" Модель {agent_name} сохранена: {model_path}")

    print("\n Sequential Multi-Agent обучение завершено!")
    return models, env


def test_multi_agent_system(models, env):
    """Тестируем всю multi-agent систему"""
    print("\n Тестируем Multi-Agent систему...")

    for episode in range(2):
        obs, info = env.reset()
        total_rewards = {name: 0 for name in models.keys()}
        steps = 0
        current_agent = info["current_agent"]

        print(f"\n--- Multi-Agent Тест Эпизод {episode + 1} ---")

        while True:
            env.current_agent_name = current_agent
            
            action, _ = models[current_agent].predict(obs, deterministic=True)
            
            obs, reward, terminated, truncated, info = env.step(int(action))

            total_rewards[current_agent] += reward

            steps += 1
            current_agent = info["next_agent"]

            if steps % 10 == 0:
                print(f"   Шаг {steps}: текущий агент {current_agent}")

            if terminated or truncated:
                break

        print(f" Эпизод завершен за {steps} шагов")
        print(f"   Награды по агентам:")
        for agent_name, reward in total_rewards.items():
            print(f"      {agent_name}: {reward:.1f}")

        print(f"   Финальное состояние:")
        for agent_name, agent in env.agents.items():
            if hasattr(agent, "money"):
                wealth = agent.money + sum(
                    agent.inventory.get(good, 0) * env.economy.current_prices[good]
                    for good in ["food", "wood"]
                )
                print(
                    f"      {agent_name}: ${agent.money:.1f}, богатство: {wealth:.1f}"
                )


def analyze_agent_performance(models, env):
    """Анализ производительности агентов"""
    print("\nАнализ производительности агентов...")

    for agent_name, agent in env.agents.items():
        if hasattr(agent, "get_performance_metrics"):
            metrics = agent.get_performance_metrics()
            print(f"\n   {agent_name}:")
            for metric, value in metrics.items():
                if metric != "inventory":
                    print(f"      {metric}: {value}")


if __name__ == "__main__":
    print(" Начало Multi-Agent RL обучения с поочередными ходами")
    print("=" * 60)

    cleanup_old_models()

    try:
        print("\n1. Sequential обучение...")
        models, env = train_sequential_agents()
  
        test_multi_agent_system(models, env)

        analyze_agent_performance(models, env)

        print("\n Multi-Agent система успешно обучена и протестирована!")

    except Exception as e:
        print(f" Ошибка: {e}")
        import traceback

        traceback.print_exc()
