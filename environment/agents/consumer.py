import numpy as np

import numpy as np

import numpy as np

class Consumer:
    """Потребитель-общество с постоянными потребностями и бюджетом"""
    
    def __init__(self, agent_id: str, population_size: int = 100):
        self.agent_id = agent_id
        self.population_size = population_size
        
        self.daily_budget = 100
        self.money = 500

        self.base_food_need = population_size * 0.15
        self.base_wood_need = population_size * 0.14

        self.inventory = {'food': 10, 'wood': 5}

        self.urgency_levels = {'food': 0, 'wood': 0}
        self.time_since_last_purchase = {'food': 0, 'wood': 0}
    
    def update_needs(self, current_step: int):
        """Обновляет потребности общества и генерирует бюджет"""
        if current_step % 5 == 0:
            self.money += self.daily_budget

        for good in ['food', 'wood']:
            self.time_since_last_purchase[good] += 1

            base_need = self.base_food_need if good == 'food' else self.base_wood_need
            current_inventory = self.inventory.get(good, 0)

            shortage_ratio = max(0, (base_need - current_inventory) / base_need)
            self.urgency_levels[good] = min(1.0, shortage_ratio + self.time_since_last_purchase[good] * 0.1)
    
    def decide_purchase(self, market_state: dict) -> dict:
        """Решает что покупать на основе потребностей и цен"""
        decisions = []
        
        for good in ['food', 'wood']:
            if self.urgency_levels[good] > 0.2:
                base_need = self.base_food_need if good == 'food' else self.base_wood_need
                current_inventory = self.inventory.get(good, 0)
                needed_amount = max(1, int(base_need - current_inventory))
                
                if needed_amount > 0 and self.money > market_state['prices'][good]:

                    max_price_multiplier = 1.0 + self.urgency_levels[good] * 2.0
                    max_price = market_state['prices'][good] * max_price_multiplier
                    
                    
                    quantity = min(needed_amount, int(self.money / max_price))
                    
                    if quantity > 0:
                        decisions.append({
                            'type': 'buy',
                            'good': good,
                            'max_price': max_price,
                            'quantity': quantity,
                            'urgency': self.urgency_levels[good]
                        })
        
        if decisions:
            most_urgent = max(decisions, key=lambda x: x['urgency'])
            return most_urgent
        
        return {'type': 'nothing'}
    
    def record_trade(self, current_step: int):
        """Отмечает успешную покупку"""
        pass

    def consume_goods(self, current_step: int):
        """Общество потребляет товары (уменьшает запасы)"""
        if current_step % 2 == 0:  
            
            food_consumption = min(self.inventory.get('food', 0), int(self.base_food_need * 0.5))
            if food_consumption > 0:
                self.inventory['food'] = self.inventory.get('food', 0) - food_consumption
                self.time_since_last_purchase['food'] = 0
              
            wood_consumption = min(self.inventory.get('wood', 0), int(self.base_wood_need * 0.5)) 
            if wood_consumption > 0:
                self.inventory['wood'] = self.inventory.get('wood', 0) - wood_consumption
                self.time_since_last_purchase['wood'] = 0
            