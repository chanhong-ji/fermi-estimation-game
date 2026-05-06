"""LangGraph StateGraph 정의 및 컴파일.

Step 2 범위: 분기 없는 직선형 그래프 (validator → state_updater).
조건부 분기는 다음 단계에서 추가한다.
"""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.nodes.functions import state_updater_node
from src.nodes.validator import validator_node
from src.state import GameState


def build_graph() -> CompiledStateGraph:
    """노드와 엣지를 등록하고 컴파일된 그래프를 반환한다."""
    workflow = StateGraph(GameState)
    workflow.add_node("validator", validator_node)
    workflow.add_node("state_updater", state_updater_node)

    workflow.add_edge(START, "validator")
    workflow.add_edge("validator", "state_updater")
    workflow.add_edge("state_updater", END)

    return workflow.compile()


graph = build_graph()
