class BaseAgent:
    """Базовый класс для всех агентов в экономической симуляции"""

    def __init__(self, agent_id: str, initial_money: float, initial_goods: dict):
        self.agent_id = agent_id
        self.money = initial_money
        self.inventory = initial_goods.copy()

    def decide_action(self, economy_state: dict) -> dict:
        """
        Принять решение о действии на основе состояния экономики
        Возвращает словарь с действием
        """
        raise NotImplementedError("Subclasses must implement decide_action")

    def update_inventory(self, goods: dict, money_change: float):
        """Обновить инвентарь и деньги после транзакции"""
        for good, quantity in goods.items():
            self.inventory[good] = self.inventory.get(good, 0) + quantity
        self.money += money_change

    def get_state(self) -> dict:
        """Возвращает текущее состояние агента"""
        return {
            "agent_id": self.agent_id,
            "money": self.money,
            "inventory": self.inventory.copy(),
        }
