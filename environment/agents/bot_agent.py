from .base_agent import BaseAgent
import random


class RandomBot(BaseAgent):
    """Бот со случайным поведением"""

    def decide_action(self, economy_state: dict) -> dict:
        action_type = random.choice(["buy", "sell", "nothing"])
        good = random.choice(["food", "wood"])
        quantity = random.randint(1, 5)

        return {"type": action_type, "good": good, "quantity": quantity}


class FarmerBot(BaseAgent):
    """Бот-фермер, который производит и продает еду"""

    def decide_action(self, economy_state: dict) -> dict:
        # Фермер всегда пытается продать еду если она есть
        if self.inventory.get("food", 0) > 0:
            return {
                "type": "sell",
                "good": "food",
                "quantity": min(2, self.inventory["food"]),
            }
        return {"type": "nothing"}


class TraderBot(BaseAgent):
    """Бот-трейдер, который пытается покупать дешево и продавать дорого"""

    def decide_action(self, economy_state: dict) -> dict:
        # TODO: Реализовать простую торговую стратегию
        return {"type": "nothing"}
