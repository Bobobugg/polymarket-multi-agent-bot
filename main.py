from langgraph.graph import StateGraph, END
from pydantic import BaseModel
from typing import Dict
from langchain_anthropic import ChatAnthropic

class MarketState(BaseModel):
    market_id: str
    question: str
    yes_price: float
    volume: int
    agent1: Dict = {}
    agent2: Dict = {}
    agent3: Dict = {}
    decision: str = "SKIP"
    confidence: float = 0.0

llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0.1)

def analyst_agent(state: MarketState):
    state.agent1 = {"recommendation": "BUY_YES", "confidence": 0.78}
    return state

def technical_agent(state: MarketState):
    state.agent2 = {"recommendation": "BUY_YES", "confidence": 0.65}
    return state

def risk_agent(state: MarketState):
    state.agent3 = {"recommendation": "BUY_YES", "confidence": 0.82}
    return state

def supervisor(state: MarketState):
    agents = [state.agent1, state.agent2, state.agent3]
    buy_votes = sum(1 for a in agents if a.get('recommendation') == 'BUY_YES')
    avg_conf = sum(a.get('confidence', 0) for a in agents) / 3
    
    if buy_votes >= 2 and avg_conf > 0.70:
        state.decision = "FULL"
    elif buy_votes >= 1 and avg_conf > 0.78:
        state.decision = "HALF"
    else:
        state.decision = "SKIP"
    state.confidence = avg_conf
    print(f"[SUPERVISOR] Решение: {state.decision} | Confidence: {state.confidence:.2f}")
    return state

graph = StateGraph(MarketState)
graph.add_node("analyst", analyst_agent)
graph.add_node("technical", technical_agent)
graph.add_node("risk", risk_agent)
graph.add_node("supervisor", supervisor)

graph.set_entry_point("analyst")
for node in ["analyst", "technical", "risk"]:
    graph.add_edge(node, "supervisor")
graph.add_edge("supervisor", END)

app = graph.compile()

if __name__ == "__main__":
    test = MarketState(market_id="test", question="Test market", yes_price=0.65, volume=500000)
    result = app.invoke(test)
    print(result)