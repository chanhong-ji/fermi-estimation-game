"""LangGraph StateGraph 정의 및 컴파일."""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.nodes.functions import state_updater_node
from src.nodes.responders import (
    fact_generator_node,
    guide_generator_node,
    hint_generator_node,
)
from src.nodes.validator import validator_node
from src.state import GameState
from src.tools.statistics import lookup_statistic


def _route_by_grade(state: GameState) -> str:
    """검증 등급에 따라 응답 노드를 선택한다."""
    validation_result = state["validation_result"]
    # validator_node가 항상 ValidationResult를 채운다는 그래프 계약을 신뢰한다.
    grade = validation_result.grade if validation_result is not None else "YELLOW"
    routing_map = {
        "GREEN": "fact_generator",
        "YELLOW": "hint_generator",
        "RED": "guide_generator",
    }
    return routing_map[grade]


def build_graph() -> CompiledStateGraph:
    """노드와 엣지를 등록하고 컴파일된 그래프를 반환한다."""
    workflow = StateGraph(GameState)

    # 노드 등록
    workflow.add_node("validator", validator_node)
    workflow.add_node("fact_generator", fact_generator_node)
    workflow.add_node("hint_generator", hint_generator_node)
    workflow.add_node("guide_generator", guide_generator_node)
    workflow.add_node("state_updater", state_updater_node)
    workflow.add_node("tool_node", ToolNode([lookup_statistic]))

    # 진입
    workflow.add_edge(START, "validator")

    # 등급 분기
    workflow.add_conditional_edges(
        "validator",
        _route_by_grade,
        {
            "fact_generator": "fact_generator",
            "hint_generator": "hint_generator",
            "guide_generator": "guide_generator",
        },
    )

    # fact_generator → tools_condition → tool_node 또는 state_updater
    # tools_condition은 마지막 메시지에 tool_calls가 있으면 "tools" 반환, 없으면 END 반환.
    workflow.add_conditional_edges(
        "fact_generator",
        tools_condition,
        {
            "tools": "tool_node",
            END: "state_updater",
        },
    )
    workflow.add_edge("tool_node", "fact_generator")

    # 다른 응답 노드는 곧장 state_updater로 수렴
    workflow.add_edge("hint_generator", "state_updater")
    workflow.add_edge("guide_generator", "state_updater")

    # 한 턴 끝 → END (멀티 턴은 외부 while 루프가 담당)
    workflow.add_edge("state_updater", END)

    return workflow.compile()


graph = build_graph()
