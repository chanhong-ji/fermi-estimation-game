"""검증 등급별로 사용자에게 보낼 응답을 생성하는 LLM 노드 모음.

GREEN→fact_generator (사실 답변 + lookup_statistic 도구 사용),
YELLOW→hint_generator (쪼개기 힌트), RED→guide_generator (재시도 가이드).

세 노드 모두 Pydantic으로 출력을 강제한다 (fact_generator는 두 번째 호출에서만).
"""

import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field

from src.constant import MODEL
from src.nodes.prompt import FACT_SYSTEM_PROMPT, GUIDE_SYSTEM_PROMPT, HINT_SYSTEM_PROMPT
from src.state import FactItem, GameState
from src.tools.statistics import lookup_statistic

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Fact Generator (GREEN) — ToolNode 분기
# ---------------------------------------------------------------------------


class FactResponse(BaseModel):
    fact_key: str = Field(description="질문이 묻는 사실의 짧은 식별자. 예: '서울 인구'")
    fact_value: str = Field(
        description="모호한 추정값. 반드시 '약', '대략', '추정' 같은 한정어 포함. 예: '약 940만 명 (추정)'"
    )
    user_message: str = Field(
        description="사용자에게 보낼 응답 메시지. 사실값을 자연스럽게 전달하되 정확한 통계라고 단언하지 말 것."
    )


def fact_generator_node(state: GameState) -> dict:
    """ToolNode 분기 진입점.

    - 첫 호출(messages 비어있거나 마지막이 ToolMessage가 아님): 도구 호출 결정
    - 도구 결과 받은 후(messages 마지막이 ToolMessage): 최종 FactResponse 생성
    """
    llm = init_chat_model(model=MODEL)
    llm_with_tools = llm.bind_tools([lookup_statistic])
    current_problem = state["current_problem"]
    user_question = state["user_question"]

    messages = state["messages"]
    last_message = messages[-1]

    if isinstance(last_message, ToolMessage):
        print("last messages 직접 추가해주기전에 message 상태")
        print(last_message)
        return {"messages": [last_message]}

    user_prompt = (
        f"최종 목표: {current_problem}\n"
        f"사용자 질문: {user_question}\n\n"
        "위 질문에 답하기 위한 사실을 제공하세요."
    )

    response = llm_with_tools.invoke(
        [
            SystemMessage(content=FACT_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
    )

    return {"messages": [response]}


# ---------------------------------------------------------------------------
# Hint Generator (YELLOW)
# ---------------------------------------------------------------------------


class HintResponse(BaseModel):
    """Hint generator의 구조화 출력."""

    user_message: str = Field(description="사용자에게 보낼 쪼개기 힌트")


def hint_generator_node(state: GameState) -> dict:
    """YELLOW 질문에 대해 어떻게 쪼갤지 힌트를 제공한다 (분해 트리 변경 없음)."""
    llm = init_chat_model(model=MODEL)
    structured_llm = llm.with_structured_output(HintResponse)
    user_question = state["user_question"]
    validation_result = state["validation_result"]
    # 그래프 계약상 YELLOW 분기에서는 validation_result가 None일 수 없다.
    reasoning = validation_result.reasoning if validation_result is not None else ""

    user_prompt = (
        f"사용자 질문: {user_question}\n"
        f"검증자 판정 근거: {reasoning}\n\n"
        "위 질문을 어떻게 쪼갤 수 있을지 방향만 짚어 힌트를 주세요."
    )

    logger.debug("hint_generator_node 호출: question=%s", user_question)

    hint_response = structured_llm.invoke(
        [
            SystemMessage(content=HINT_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
    )

    logger.debug("hint_generator_node 결과: %s", hint_response)

    return {
        "assistant_message": hint_response.user_message,
        "messages": [AIMessage(content=hint_response.model_dump_json())],
    }


# ---------------------------------------------------------------------------
# Guide Generator (RED)
# ---------------------------------------------------------------------------


class GuideResponse(BaseModel):
    """Guide generator의 구조화 출력."""

    user_message: str = Field(description="사용자에게 보낼 재시도 가이드")


def guide_generator_node(state: GameState) -> dict:
    """RED 질문에 대해 failed_check별 재시도 가이드를 생성한다 (분해 트리 변경 없음)."""
    llm = init_chat_model(model=MODEL)
    structured_llm = llm.with_structured_output(GuideResponse)
    user_question = state["user_question"]
    validation_result = state["validation_result"]
    failed_check = (
        validation_result.failed_check if validation_result is not None else None
    )

    user_prompt = (
        f"사용자 질문: {user_question}\n"
        f"failed_check: {failed_check}\n\n"
        "위 질문에 대한 재시도 가이드를 만들어 주세요."
    )

    logger.debug(
        "guide_generator_node 호출: question=%s, failed_check=%s",
        user_question,
        failed_check,
    )

    guide_response = structured_llm.invoke(
        [
            SystemMessage(content=GUIDE_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
    )

    logger.debug("guide_generator_node 결과: %s", guide_response)

    return {
        "assistant_message": guide_response.user_message,
        "messages": [AIMessage(content=guide_response.model_dump_json())],
    }
