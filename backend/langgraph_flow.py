# workflows/langgraph_flow.py

from langgraph.graph import StateGraph, END
from typing import TypedDict

from all_agents import (
    SupervisorAgent,
    ProductResearchAgent,
    ReviewIntelligenceAgent,
    AnalyticsAgent
)

# State
class AgentState(TypedDict):
    query: str
    result: dict


# Initialize agents
supervisor = SupervisorAgent()
product_agent = ProductResearchAgent()
review_agent = ReviewIntelligenceAgent()
analytics_agent = AnalyticsAgent()


# Nodes
def supervisor_node(state):
    route = supervisor.execute(state["query"])
    return {"query": state["query"], "result": {"route": route}}


def product_node(state):
    return {"query": state["query"],
            "result": product_agent.execute(state["query"])}


def review_node(state):
    return {"query": state["query"],
            "result": review_agent.execute(state["query"])}


def analytics_node(state):
    return {"query": state["query"],
            "result": analytics_agent.execute()}


# Build graph
graph = StateGraph(AgentState)

graph.add_node("supervisor", supervisor_node)
graph.add_node("product", product_node)
graph.add_node("review", review_node)
graph.add_node("analytics", analytics_node)

graph.set_entry_point("supervisor")

# Conditional routing
graph.add_conditional_edges(
    "supervisor",
    lambda state: state["result"]["route"],
    {
        "Product Research Agent": "product",
        "Review Intelligence Agent": "review",
        "Analytics Agent": "analytics"
    }
)

graph.add_edge("product", END)
graph.add_edge("review", END)
graph.add_edge("analytics", END)

app_graph = graph.compile()
if __name__ == "__main__":
    result = app_graph.invoke(
        {"query": "product analysis"}
    )

    print(result) 