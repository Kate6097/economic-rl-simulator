import sys
import os
import unittest
import numpy as np

# Добавляем путь для импортов
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.economy_env import EconomyEnv

class TestGymEnvironment(unittest.TestCase):
    """Тесты для среды Gymnasium"""
    
    def setUp(self):
        """Создаем среду перед каждым тестом"""
        self.env = EconomyEnv()
    
    def test_environment_creation(self):
        """Тест создания среды"""
        print("🧪 Тест создания среды...")
        
        # Проверяем что среда создается
        self.assertIsNotNone(self.env)
        self.assertIsNotNone(self.env.action_space)
        self.assertIsNotNone(self.env.observation_space)
        
        print("✅ Среда создана успешно")
        print(f"   Action space: {self.env.action_space}")
        print(f"   Observation space: {self.env.observation_space}")
    
    def test_reset_method(self):
        """Тест метода reset"""
        print("🧪 Тест reset метода...")
        
        observation, info = self.env.reset()
        
        # Проверяем возвращаемые значения
        self.assertIsNotNone(observation)
        self.assertIsNotNone(info)
        self.assertEqual(len(observation), 6)  # Наше пространство наблюдений
        
        # Проверяем что среда инициализирована
        self.assertIsNotNone(self.env.economy)
        self.assertIsNotNone(self.env.rl_agent)
        self.assertIsNotNone(self.env.bot_agents)
        self.assertEqual(len(self.env.bot_agents), 3)
        
        print("✅ Reset работает корректно")
        print(f"   Observation: {observation}")
        print(f"   RL Agent money: {self.env.rl_agent.money}")
    
    def test_step_method(self):
        """Тест метода step"""
        print("🧪 Тест step метода...")
        
        self.env.reset()
        
        # Выполняем случайное действие
        action = self.env.action_space.sample()
        observation, reward, terminated, truncated, info = self.env.step(action)
        
        # Проверяем возвращаемые значения
        self.assertIsNotNone(observation)
        self.assertIsInstance(reward, float)
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)
        self.assertIsNotNone(info)
        
        print("✅ Step работает корректно")
        print(f"   Action: {action}")
        print(f"   Reward: {reward}")
        print(f"   Terminated: {terminated}")
    
    def test_multiple_steps(self):
        """Тест нескольких шагов подряд"""
        print("🧪 Тест нескольких шагов...")
        
        observation, info = self.env.reset()
        initial_money = self.env.rl_agent.money
        
        rewards = []
        for step in range(5):
            action = self.env.action_space.sample()
            observation, reward, terminated, truncated, info = self.env.step(action)
            rewards.append(reward)
            
            print(f"   Step {step}: reward={reward:.2f}, money={self.env.rl_agent.money:.1f}")
            
            # Убеждаемся что эпизод не завершился рано
            if step < 4:
                self.assertFalse(terminated)
        
        # Проверяем что что-то изменилось
        self.assertNotEqual(initial_money, self.env.rl_agent.money)
        self.assertTrue(any(reward != 0 for reward in rewards))
        
        print("✅ Множественные шаги работают")
    
    def test_episode_termination(self):
        """Тест завершения эпизода"""
        print("🧪 Тест завершения эпизода...")
        
        self.env.reset()
        self.env.max_steps = 3  # Уменьшаем для теста
        
        terminated = False
        steps = 0
        
        while not terminated:
            action = self.env.action_space.sample()
            observation, reward, terminated, truncated, info = self.env.step(action)
            steps += 1
        
        self.assertTrue(terminated)
        self.assertEqual(steps, 3)
        
        print("✅ Завершение эпизода работает")
        print(f"   Эпизод завершился на шаге {steps}")
    
def test_observation_space(self):
    """Тест пространства наблюдений"""
    print("🧪 Тест пространства наблюдений...")
    
    observation, _ = self.env.reset()
    
    # Проверяем структуру наблюдения
    self.assertEqual(len(observation), 6)
    self.assertIsInstance(observation[0], (float, np.floating))  # деньги
    self.assertIsInstance(observation[1], (float, np.floating))  # еда
    self.assertIsInstance(observation[2], (float, np.floating))  # дерево
    self.assertIsInstance(observation[3], (float, np.floating))  # цена еды
    self.assertIsInstance(observation[4], (float, np.floating))  # цена дерева
    self.assertIsInstance(observation[5], (float, np.floating))  # шаг
    
    # Проверяем что значения разумные
    self.assertGreaterEqual(observation[0], 0)  # деньги не отрицательные
    self.assertGreaterEqual(observation[1], 0)  # инвентарь не отрицательный
    self.assertGreaterEqual(observation[2], 0)
    self.assertGreater(observation[3], 0)       # цены положительные
    self.assertGreater(observation[4], 0)
    
    # Дополнительно: проверяем что это numpy array правильного типа
    self.assertIsInstance(observation, np.ndarray)
    self.assertEqual(observation.dtype, np.float32)
    
    print("✅ Пространство наблюдений корректно")
    print(f"   Observation: {observation}")
    print(f"   Type: {type(observation[0])}, dtype: {observation.dtype}")

def run_gym_tests():
    """Запуск всех тестов среды"""
    print("🚀 Запуск тестов Gymnasium среды...\n")
    
    # Создаем test suite
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestGymEnvironment)
    
    # Запускаем тесты
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    if result.wasSuccessful():
        print("\n🎉 Все тесты среды прошли успешно!")
        return True
    else:
        print("\n❌ Некоторые тесты не прошли")
        return False

if __name__ == "__main__":
    run_gym_tests()