from typing import Literal, TypedDict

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


class GameState(TypedDict):
    """그래프 전체에서 공유되는 상태 컨테이너.

    LangGraph 노드는 이 dict의 일부 필드만 변경한 partial dict를 반환한다.
    """

    current_problem: str
    user_question: str
    validation_result: ValidationResult | None
    tokens_remaining: int
    turn_count: int
