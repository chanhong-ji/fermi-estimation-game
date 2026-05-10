"""페르미 추정 게임에서 LLM이 우선 조회할 통계 사전과 lookup 도구.

`fact_generator` 노드가 LLM 자체 추정 대신 이 도구를 우선 호출하도록 한다.
사전에 없는 키는 "찾지 못함" 메시지로 fallback하며, LLM은 모호 표현으로 자체 추정.
"""

import logging

from langchain_core.tools import tool

logger = logging.getLogger(__name__)


# Step 5에서 web search 또는 통계 API로 대체 예정.
KNOWN_STATISTICS: dict[str, str] = {
    "서울 인구": "약 940만 명 (2024년 기준 추정)",
    "한국 인구": "약 5,170만 명 (2024년 기준 추정)",
    "서울 가구 수": "약 410만 가구 (추정)",
    "한국 성인 커피 음용 비율": "약 70% (추정)",
    "한국 편의점 수": "약 5만 5천 개 (2023년 기준 추정)",
    "카페당 일평균 고객 수": "약 50~80명 (추정)",
    "1인당 월 카페 방문 횟수": "약 6~8회 (추정)",
}


@tool
def lookup_statistic(key: str) -> str:
    """알려진 통계 사전에서 사실값을 조회한다.

    페르미 추정 게임에서 사용자가 묻는 사실(예: 인구, 비율, 빈도 등)을
    이 도구로 우선 조회하라. 사전에 있으면 신뢰할 수 있는 추정값을 받을 수 있다.
    사전에 없으면 "찾지 못함" 메시지가 반환되며, 이때만 자체 추정하라.

    Args:
        key: 조회할 통계의 한국어 키. 사전과 정확히 일치해야 한다.
             예: "서울 인구", "한국 성인 커피 음용 비율", "카페당 일평균 고객 수"

    Returns:
        통계 사전에 있으면 추정값 문자열 (예: "약 940만 명 (2024년 기준 추정)"),
        없으면 "찾지 못함" 메시지.
    """
    logger.info("lookup_statistic 호출: key=%s", key)
    if key in KNOWN_STATISTICS:
        result = KNOWN_STATISTICS[key]
        logger.info("lookup_statistic 결과: %s", result)
        return result

    logger.info("lookup_statistic: '%s' 사전에 없음", key)
    return f"'{key}'에 대한 통계를 사전에서 찾지 못했습니다. 자체 추정하되 모호한 표현을 사용하세요."
