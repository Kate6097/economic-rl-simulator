from .base_agent import BaseAgent


class RLAgent(BaseAgent):
    """RL агент, который будет обучаться"""

    def decide_action(self, economy_state: dict) -> dict:
        # Действие будет определяться RL моделью
        # Пока заглушка
        return {"type": "nothing"}
