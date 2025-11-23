class CompetitiveEconomy:
    """Экономика с конкуренцией и аукционами"""
    
    def __init__(self):
        self.goods = ['food', 'wood']
        self.base_prices = {'food': 5.0, 'wood': 3.0}
        self.current_prices = self.base_prices.copy()
        self.transaction_history = []
        self.supply = {'food': 0, 'wood': 0}
        self.demand = {'food': 0, 'wood': 0}
    
    def get_market_state(self) -> dict:
        """Возвращает текущее состояние рынка (совместимо с Economy)"""
        return {
            'prices': self.current_prices.copy(),
            'supply': self.supply.copy(),
            'demand': self.demand.copy(),
            'recent_transactions': self.transaction_history[-5:] if self.transaction_history else []
        }
    
    def update_market(self, agents):
        """Обновить состояние рынка на основе агентов"""
        self.supply = {'food': 0, 'wood': 0}
        self.demand = {'food': 0, 'wood': 0}
        
        for agent in agents:
            for good in self.goods:
                if hasattr(agent, 'inventory') and agent.inventory.get(good, 0) > 0:
                    self.supply[good] += agent.inventory[good] * 0.1

                if hasattr(agent, 'inventory'):
                    demand_factor = 1.0 / (agent.inventory.get(good, 0) + 1)
                    self.demand[good] += demand_factor

        for good in self.goods:
            price_factor = self.demand[good] / (self.supply[good] + 0.1)
            self.current_prices[good] = max(1.0, self.base_prices[good] * price_factor)
    
    def _execute_transaction(self, buyer, seller, good: str, quantity: int, price: float) -> bool:
        """Вспомогательный метод для выполнения транзакции с ОТЛАДКОЙ"""
        total_cost = quantity * price
        
        if (hasattr(buyer, 'money') and hasattr(seller, 'inventory') and
            buyer.money >= total_cost and 
            seller.inventory.get(good, 0) >= quantity and
            buyer != seller):

            buyer.money -= total_cost
            seller.money += total_cost
            buyer.inventory[good] = buyer.inventory.get(good, 0) + quantity
            seller.inventory[good] = seller.inventory.get(good, 0) - quantity

            self.transaction_history.append({
                'step': len(self.transaction_history),
                'buyer': buyer.agent_id if hasattr(buyer, 'agent_id') else 'unknown',
                'seller': seller.agent_id if hasattr(seller, 'agent_id') else 'unknown',
                'good': good,
                'quantity': quantity,
                'price': price,
                'total': total_cost
            })
            return True

        return False
    
    def process_competitive_transaction(self, buyers: list, sellers: list, good: str):
        """Обрабатывает транзакцию в условиях конкуренции (Двойной Аукцион)"""
        
        if not buyers or not sellers:
            return []

        buyers.sort(key=lambda x: x['max_price'], reverse=True)
        sellers.sort(key=lambda x: x['price'])
        
        transactions = []
        buyer_idx = 0
        seller_idx = 0

        while buyer_idx < len(buyers) and seller_idx < len(sellers):
            buyer = buyers[buyer_idx]
            seller = sellers[seller_idx]

            if buyer['max_price'] >= seller['price']:

                quantity_wanted = buyer.get('quantity', 1)
                quantity_offered = seller.get('quantity', 1)

                actual_quantity = min(quantity_wanted, quantity_offered)

                if actual_quantity <= 0:
                    if quantity_wanted == 0: buyer_idx += 1
                    if quantity_offered == 0: seller_idx += 1
                    continue

                if self._execute_transaction(buyer['agent'], seller['agent'], good, actual_quantity, seller['price']):
                    transactions.append({
                        'buyer': buyer['agent'].agent_id,
                        'seller': seller['agent'].agent_id,
                        'price': seller['price'],
                        'good': good,
                        'quantity': actual_quantity
                    })

                    buyer['quantity'] = quantity_wanted - actual_quantity
                    seller['quantity'] = quantity_offered - actual_quantity
                    if buyer['quantity'] == 0:
                        buyer_idx += 1
                    if seller['quantity'] == 0:
                        seller_idx += 1
                        
                else:
                    seller_idx += 1
            
            else:
                buyer_idx += 1 
        return transactions