"""사용자 질문을 3단계 기준으로 검증하는 LLM 노드.

검증 순서: 원자성 → 목표 분리 → 사실 기반. 단락 평가로 첫 실패 시 즉시 종료한다.
등급 매핑: 모두 통과→GREEN, 원자성 실패→YELLOW, 그 외 실패→RED.
"""

import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain.chat_models import init_chat_model


from src.state import GameState, ValidationResult

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """당신은 페르미 추정 게임의 질문 검증자입니다.

사용자가 페르미 문제(예: "서울에 카페는 몇 개일까?")를 풀기 위해 던진 질문을 다음 3가지 기준으로 검증합니다.

[검증 기준]
1. 원자성 (atomicity): 단일 사실로 답할 수 있는가? 여러 항목을 동시에 묻고 있다면 원자성 실패.
2. 목표 분리 (goal_separation): 최종 답을 직접 묻고 있지 않은가? 게임의 목표 자체를 그대로 묻는다면 목표 분리 실패.
3. 사실 기반 (fact_based): 통계나 객관적 사실로 답할 수 있는가? 주관적/감정적 질문이라면 사실 기반 실패.

[검증 순서 — 반드시 준수]
원자성 → 목표 분리 → 사실 기반 순서로 검사하고, **첫 번째로 실패한 항목에서 즉시 멈추세요(단락 평가)**. 이후 항목은 검증하지 마세요.

[등급 매핑]
- 모두 통과 → GREEN
- 원자성 실패 → YELLOW
- 목표 분리 실패 또는 사실 기반 실패 → RED

[Few-shot 예시]

예시 1 (GREEN)
최종 목표: 서울에 있는 카페는 몇 개일까?
사용자 질문: 서울 인구는 얼마인가요?
판정: grade=GREEN, failed_check=None, reasoning="단일 통계값을 묻고 있고 최종 목표를 직접 묻지 않으며 사실로 답할 수 있습니다."

예시 2 (YELLOW)
최종 목표: 서울에 있는 카페는 몇 개일까?
사용자 질문: 카페 메뉴와 가격대는 어떻게 되나요?
판정: grade=YELLOW, failed_check=atomicity, reasoning="메뉴와 가격이라는 두 항목을 동시에 묻고 있어 원자성 기준을 위반합니다."

예시 3 (RED)
최종 목표: 서울에 있는 카페는 몇 개일까?
사용자 질문: 서울에 카페가 몇 개인가요?
판정: grade=RED, failed_check=goal_separation, reasoning="최종 목표 그 자체를 직접 묻고 있어 목표 분리 기준을 위반합니다."
"""


# 첫 호출 시 1회만 인스턴스화하여 노드 호출마다 재사용한다.
# 모듈 import 시점이 아니라 첫 invoke 시점에 만들어 .env 로드 순서에 영향받지 않게 한다.


def validator_node(state: GameState) -> GameState:
    """사용자 질문을 검증하여 등급과 근거를 반환한다.

    입력: GameState (current_problem, user_question 사용)
    출력: GameState (validation_result, messages 업데이트)
    """
    llm = init_chat_model(model="gpt-5.4-mini")
    structured_llm = llm.with_structured_output(ValidationResult)
    current_problem = state["current_problem"]
    user_question = state["user_question"]

    user_prompt = (
        f"최종 목표: {current_problem}\n"
        f"사용자 질문: {user_question}\n\n"
        "위 질문을 검증하세요."
    )

    logger.debug(
        "validator_node 호출: problem=%s, question=%s", current_problem, user_question
    )

    validation_result = structured_llm.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
    )

    logger.debug("validator_node 결과: %s", validation_result)

    return {
        "validation_result": validation_result,
        "messages": [AIMessage(content=validation_result.model_dump_json())],
    }
