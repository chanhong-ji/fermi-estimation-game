from langchain_core.messages import ToolMessage
from langgraph.graph.state import CompiledStateGraph

from src.helpers.print_turn_result import print_turn_result
from src.state import GameState


# ---------------------------------------------------------------------------
# Initial State
# 시나리오 테스트를 위한 초기 State를 반환한다.
# ---------------------------------------------------------------------------
def initial_state(user_question: str = "") -> GameState:
    """초기 GameState를 반환한다.

    호출자가 매 턴 새 입력으로 user_question 필드를 채워서 사용한다.
    messages는 한 턴 내부용 (ToolNode와 LLM 간 메시지 교환).
    """
    return {
        "current_problem": "서울에 있는 카페는 몇 개일까?",
        "user_question": user_question,
        "validation_result": None,
        "tokens_remaining": 7,
        "turn_count": 0,
        "decomposition_tree": [],
        "assistant_message": "",
        "messages": [],
    }


# ---------------------------------------------------------------------------
# Run Scenarios
# 등급별 시나리오 + 도구 fallback 시나리오를 자동 실행한다.
# ---------------------------------------------------------------------------
def run_scenarios(graph: CompiledStateGraph) -> None:
    """등급별(GREEN/YELLOW/RED) + 사전에 없는 키 fallback 시나리오를 자동 실행한다."""
    scenarios = [
        {
            "name": "GREEN 케이스",
            "question": "서울 인구는 얼마인가요?",
            "expected_grade": "GREEN",
        },
        {
            "name": "YELLOW 케이스",
            "question": "카페 메뉴와 가격대는?",
            "expected_grade": "YELLOW",
        },
        {
            "name": "RED 케이스",
            "question": "서울에 카페가 몇 개인가요?",
            "expected_grade": "RED",
        },
        {
            "name": "GREEN 케이스 (사전에 없는 키)",
            "question": "서울 카페의 평균 객단가는?",
            "expected_grade": "GREEN",
        },
    ]

    for scenario in scenarios:
        print("\n" + "=" * 60)
        print(f"시나리오: {scenario['name']}")
        print(f"질문: {scenario['question']}")

        state = initial_state(user_question=scenario["question"])
        result = graph.invoke(state)

        validation_result = result["validation_result"]
        actual_grade = validation_result.grade if validation_result is not None else "?"
        passed = actual_grade == scenario["expected_grade"]
        print(
            f"등급: {actual_grade} (예상: {scenario['expected_grade']}) {'✅' if passed else '❌'}"
        )

        # GREEN 시나리오에서만 도구 호출 흔적을 추가 검증한다.
        if scenario["expected_grade"] == "GREEN":
            messages = result.get("messages", [])
            has_tool_call = any(getattr(m, "tool_calls", None) for m in messages)
            has_tool_result = any(isinstance(m, ToolMessage) for m in messages)
            print(f"도구 호출: {'✅' if has_tool_call else '❌'}")
            print(f"도구 결과: {'✅' if has_tool_result else '❌'}")

        print_turn_result(result)
