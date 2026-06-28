# all_agents.py

# ==========================================================
# Explicit Package Exports
# ==========================================================
__all__ = [
    "BaseAgent",
    "SupervisorAgent",
    "ProductResearchAgent",
    "CompetitorAnalysisAgent",
    "ReviewIntelligenceAgent",
    "PricingOptimizationAgent",
    "InventoryForecastAgent",
    "SEOAgent",
    "MarketingAgent",
    "CustomerSupportRAGAgent",
    "RecommendationAgent",
    "AnalyticsAgent",
    "ReportingAgent",
    "TrendDetectionAgent",
    "MarketIntelligenceAgent",
    "MemoryAgent"
]

# ==========================================================
# Base Agent
# ==========================================================
class BaseAgent:
    def __init__(self, name):
        self.name = name


# ==========================================================
# 1. Supervisor Agent
# ==========================================================
class SupervisorAgent(BaseAgent):
    def __init__(self):
        super().__init__("Supervisor Agent")

    def execute(self, query, *args, **kwargs):
        # Clean and lower the string safely
        query = str(query).strip().lower()
        
        # --- FIXED: Returning normalized string keys that match system requirements ---
        if "product" in query:
            return "product_agent"
        elif "competitor" in query or "rival" in query:
            return "competitor_agent"
        elif "review" in query or "sentiment" in query:
            return "review_agent"
        elif "price" in query or "pricing" in query:
            return "pricing_agent"
        elif "inventory" in query or "stock" in query:
            return "inventory_agent"
        elif "seo" in query or "title" in query:
            return "seo_agent"
        elif "marketing" in query or "campaign" in query:
            return "marketing_agent"
        elif "support" in query or "help" in query or "policy" in query:
            return "support_agent"
        elif "recommend" in query:
            return "recommendation_agent"
        elif "report" in query:
            return "reporting_agent"
        elif "trend" in query:
            return "trend_agent"
        elif "market" in query:
            return "market_agent"
        elif "memory" in query:
            return "memory_agent"
            
        return "analytics_agent"


# ==========================================================
# 2. Product Research Agent
# ==========================================================
class ProductResearchAgent(BaseAgent):
    def __init__(self):
        super().__init__("Product Research Agent")

    def execute(self, keyword, *args, **kwargs):
        return {
            "product": keyword,
            "demand_score": 92,
            "competition": "Medium",
            "margin": "58%"
        }


# ==========================================================
# 3. Competitor Analysis Agent
# ==========================================================
class CompetitorAnalysisAgent(BaseAgent):
    def __init__(self):
        super().__init__("Competitor Analysis Agent")

    def execute(self, product, *args, **kwargs):
        return {
            "top_competitor": "boAt",
            "price": 799,
            "rating": 4.3
        }


# ==========================================================
# 4. Review Intelligence Agent
# ==========================================================
class ReviewIntelligenceAgent(BaseAgent):
    def __init__(self):
        super().__init__("Review Intelligence Agent")

    def execute(self, review, *args, **kwargs):
        return {
            "sentiment": "Negative",
            "issue": "Battery",
            "confidence": 0.97
        }


# ==========================================================
# 5. Pricing Optimization Agent
# ==========================================================
class PricingOptimizationAgent(BaseAgent):
    def __init__(self):
        super().__init__("Pricing Optimization Agent")

    def execute(self, current_price, competitor_price, *args, **kwargs):
        return {
            "recommended_price": round((float(current_price) + float(competitor_price)) / 2, 2)
        }


# ==========================================================
# 6. Inventory Forecast Agent
# ==========================================================
class InventoryForecastAgent(BaseAgent):
    def __init__(self):
        super().__init__("Inventory Forecast Agent")

    def execute(self, *args, **kwargs):
        return {
            "forecast": 1250,
            "stockout_risk": "Low"
        }


# ==========================================================
# 7. SEO Agent
# ==========================================================
class SEOAgent(BaseAgent):
    def __init__(self):
        super().__init__("SEO Agent")

    def execute(self, title, *args, **kwargs):
        return {
            "seo_title": f"{title} | Best Seller India"
        }


# ==========================================================
# 8. Marketing Agent
# ==========================================================
class MarketingAgent(BaseAgent):
    def __init__(self):
        super().__init__("Marketing Agent")

    def execute(self, *args, **kwargs):
        return {
            "campaign": "Festival Sale Campaign",
            "expected_ctr": 6.2
        }


# ==========================================================
# 9. Customer Support Agent
# ==========================================================
class CustomerSupportRAGAgent(BaseAgent):
    def __init__(self):
        super().__init__("Customer Support Agent")

    def execute(self, query, *args, **kwargs):
        return {
            "answer": "Replacement available within 7 days."
        }


# ==========================================================
# 10. Recommendation Agent
# ==========================================================
class RecommendationAgent(BaseAgent):
    def __init__(self):
        super().__init__("Recommendation Agent")

    def execute(self, *args, **kwargs):
        return {
            "recommended_products": ["Power Bank", "Earbuds", "Smart Watch"]
        }


# ==========================================================
# 11. Analytics Agent
# ==========================================================
class AnalyticsAgent(BaseAgent):
    def __init__(self):
        super().__init__("Analytics Agent")

    def execute(self, *args, **kwargs):
        return {
            "revenue": 320000,
            "orders": 842
        }


# ==========================================================
# 12. Reporting Agent
# ==========================================================
class ReportingAgent(BaseAgent):
    def __init__(self):
        super().__init__("Reporting Agent")

    def execute(self, *args, **kwargs):
        return {
            "weekly_report": "Generated"
        }


# ==========================================================
# 13. Trend Detection Agent
# ==========================================================
class TrendDetectionAgent(BaseAgent):
    def __init__(self):
        super().__init__("Trend Detection Agent")

    def execute(self, *args, **kwargs):
        return {
            "trending_category": "Electronics"
        }


# ==========================================================
# 14. Market Intelligence Agent
# ==========================================================
class MarketIntelligenceAgent(BaseAgent):
    def __init__(self):
        super().__init__("Market Intelligence Agent")

    def execute(self, *args, **kwargs):
        return {
            "market_growth": "18%"
        }


# ==========================================================
# 15. Memory Agent
# ==========================================================
class MemoryAgent(BaseAgent):
    def __init__(self):
        super().__init__("Memory Agent")
        self.memory = []

    def execute(self, data, *args, **kwargs):
        self.memory.append(data)
        return {
            "stored_items": len(self.memory)
        }


# ==========================================================
# Main Runtime Verification block
# ==========================================================
if __name__ == "__main__":
    supervisor_agent = SupervisorAgent()
    product_agent = ProductResearchAgent()
    competitor_agent = CompetitorAnalysisAgent()
    review_agent = ReviewIntelligenceAgent()
    pricing_agent = PricingOptimizationAgent()
    inventory_agent = InventoryForecastAgent()
    seo_agent = SEOAgent()
    marketing_agent = MarketingAgent()
    support_agent = CustomerSupportRAGAgent()
    recommendation_agent = RecommendationAgent()
    analytics_agent = AnalyticsAgent()
    reporting_agent = ReportingAgent()
    trend_agent = TrendDetectionAgent()
    market_agent = MarketIntelligenceAgent()
    memory_agent = MemoryAgent()

    print("\n========== ALL AGENTS ==========\n")
    print("Supervisor:", supervisor_agent.execute("product analysis"))
    print("\nProduct:", product_agent.execute("Wireless Earbuds"))
    print("\nCompetitor:", competitor_agent.execute("Wireless Earbuds"))
    print("\nReview:", review_agent.execute("Battery drains quickly"))
    print("\nPricing:", pricing_agent.execute(799, 749))
    print("\nInventory:", inventory_agent.execute())
    print("\nSEO:", seo_agent.execute("Wireless Earbuds"))
    print("\nMarketing:", marketing_agent.execute())
    print("\nCustomer Support:", support_agent.execute("Replacement policy?"))
    print("\nRecommendation:", recommendation_agent.execute())
    print("\nAnalytics:", analytics_agent.execute())
    print("\nReporting:", reporting_agent.execute())
    print("\nTrend Detection:", trend_agent.execute())
    print("\nMarket Intelligence:", market_agent.execute())
    print("\nMemory:", memory_agent.execute("User searched earbuds"))
    print("\nAll agents executed successfully.")