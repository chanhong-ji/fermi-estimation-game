"""
CLI 진입점. 페르미 추정 게임을 interactive 모드로 실행한다.
사용 전 `.env`에 `OPENAI_API_KEY`가 설정되어 있어야 한다.
"""

import logging
from dotenv import load_dotenv

from src.helpers.print_turn_result import print_turn_result
from src.helpers.scenarios import initial_state
from src.graph import graph  # noqa: E402

logging.basicConfig(level=logging.INFO)
load_dotenv()


def run_interactive() -> None:
    """사용자와 멀티 턴 대화를 진행한다.

    매 턴 graph.invoke 결과를 같은 state 변수에 다시 대입하여 누적 패턴을 유지한다.
    """
    state = initial_state()

    # 임시 print 함수
    print("=" * 60)
    print("🎯 페르미 추정 게임")
    print(f"문제: {state['current_problem']}")
    print(f"💰 시작 토큰: {state['tokens_remaining']}개")
    print("=" * 60)
    print("규칙:")
    print("  - 원자적이고 사실 기반의 질문만 가능")
    print("  - 좋은 질문은 토큰 +1 보너스 / 나쁜 질문은 -1")
    print("  - 종료하려면 '/끝' 입력")
    print("=" * 60)

    user_quit = False
    while state["tokens_remaining"] > 0:
        user_input = input(
            f"\n[토큰 {state['tokens_remaining']}] 질문 (또는 /끝): "
        ).strip()

        if user_input == "/끝":
            print("\n사용자가 페이즈 2를 종료했습니다.")
            user_quit = True
            break

        if not user_input:
            print("⚠️ 빈 입력은 처리할 수 없어요.")
            continue

        state["user_question"] = user_input
        state["messages"] = []
        state = graph.invoke(state)

        print_turn_result(state)

    if not user_quit and state["tokens_remaining"] <= 0:
        print("\n💸 토큰이 모두 소진되어 페이즈 2가 종료됩니다.")

    print("\n" + "=" * 60)
    print("📋 페이즈 2 종료 요약")
    print(f"총 턴 수: {state['turn_count']}")
    print(f"수집한 사실: {len(state['decomposition_tree'])}개")
    if state["decomposition_tree"]:
        print("\n분해 트리:")
        for fact in state["decomposition_tree"]:
            print(f"  - {fact.key}: {fact.value}")
    print("\n(페이즈 3 '공식 세우기'와 페이즈 4 '회고'는 다음 단계에서 구현)")
    print("=" * 60)


def main() -> None:
    # run_scenarios() # 시나리오 테스트
    run_interactive()


main()
