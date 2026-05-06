"""CLI 진입점. 컴파일된 그래프를 1회 invoke하고 결과를 출력한다.

사용 전 `.env`에 `OPENAI_API_KEY`가 설정되어 있어야 한다.
"""

import logging

from dotenv import load_dotenv

# 노드 모듈 import보다 먼저 환경변수를 로드해야 LLM 클라이언트가 키를 읽을 수 있다.
load_dotenv()

logging.basicConfig(level=logging.INFO)

from src.graph import graph


def main() -> None:
    """초기 State로 그래프를 실행하고 주요 필드를 출력한다."""
    initial_state = {
        "current_problem": "서울에 있는 카페는 몇 개일까?",
        "user_question": "서울 인구는 얼마인가요?",
        "validation_result": None,
        "tokens_remaining": 7,
        "turn_count": 0,
    }

    result = graph.invoke(initial_state)

    print("=" * 50)
    print(f"문제: {result['current_problem']}")
    print(f"질문: {result['user_question']}")
    print(f"검증 결과: {result['validation_result']}")
    print(f"토큰 잔량: {result['tokens_remaining']}")
    print(f"턴 번호: {result['turn_count']}")
    print("=" * 50)


if __name__ == "__main__":
    main()
