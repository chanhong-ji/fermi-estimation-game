from operator import add
from typing import Annotated, Literal

from langgraph.graph.message import MessagesState
from pydantic import BaseModel, Field


class ValidationResult(BaseModel):
    """Validator 노드가 반환하는 구조화 출력.

    LLM의 비결정적 출력을 Pydantic으로 강제하여 후속 노드가 안전하게 분기할 수 있게 한다.
    """

    grade: Literal["GREEN", "YELLOW", "RED"] = Field(
        description="질문 등급. GREEN=Good, YELLOW=Decomposable, RED=Out of Scope"
    )
    failed_check: Literal["atomicity", "fact_based", "goal_separation"] | None = Field(
        default=None,
        description="단락 평가에서 첫 번째로 실패한 검증 항목. GREEN이면 None.",
    )
    reasoning: str = Field(description="판정 근거를 한국어로 1-2문장 설명")


class FactItem(BaseModel):
    """분해 트리의 한 항목 (사용자가 GREEN 질문으로 획득한 사실)."""

    key: str = Field(description="사실의 식별자. 예: '서울 인구'")
    value: str = Field(description="모호한 추정값. 예: '약 940만'")
    source_question: str = Field(description="이 사실을 얻기 위해 사용자가 던진 질문")


class GameState(MessagesState):
    """그래프 전체에서 공유되는 상태 컨테이너"""

    current_problem: str  # 페르미 문제 (예: "서울에 있는 카페는 몇 개일까?")
    user_question: str  # 사용자 질문 (예: "서울 인구는 얼마인가요?")
    validation_result: (
        ValidationResult | None
    )  # 검증 결과 (예: "GREEN", "YELLOW", "RED")
    tokens_remaining: int  # 토큰 잔량 (예: 7)
    turn_count: int  # 턴 번호 (예: 1)
    assistant_message: str  # 에이전트 메시지 (예: "서울 인구는 약 940만명입니다.")
    decomposition_tree: Annotated[list[FactItem], add]
