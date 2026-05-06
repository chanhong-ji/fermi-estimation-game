"""결정론적 함수 노드 모음. LLM 호출 없음.

State 업데이트 같은 단순 로직은 LLM에 맡기지 않고 코드로 처리하여 비용/지연을 줄인다.
"""

import logging

from src.state import GameState

logger = logging.getLogger(__name__)


def state_updater_node(state: GameState) -> dict:
    """검증 등급에 따라 토큰 잔량과 턴 카운트를 갱신한다.

    토큰 변동: GREEN→+1, YELLOW→0, RED→-1 (최소 0).
    턴 카운트는 무조건 +1.
    """
    validation_result = state["validation_result"]
    tokens_remaining = state["tokens_remaining"]
    turn_count = state["turn_count"]

    # validator_node가 항상 ValidationResult를 채운다는 그래프 계약을 신뢰한다.
    grade = validation_result.grade if validation_result is not None else "YELLOW"

    if grade == "GREEN":
        next_tokens = tokens_remaining + 1
    elif grade == "RED":
        next_tokens = max(0, tokens_remaining - 1)
    else:
        next_tokens = tokens_remaining

    next_turn_count = turn_count + 1

    logger.debug(
        "state_updater_node: grade=%s, tokens %d→%d, turn %d→%d",
        grade,
        tokens_remaining,
        next_tokens,
        turn_count,
        next_turn_count,
    )

    return {
        "tokens_remaining": next_tokens,
        "turn_count": next_turn_count,
    }
