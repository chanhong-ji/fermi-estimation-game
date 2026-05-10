from src.state import GameState


GRADE_EMOJI = {"GREEN": "🟢", "YELLOW": "🟡", "RED": "🔴"}


# ---------------------------------------------------------------------------
# Print Turn Result
# 한 턴 후 state의 핵심 필드를 사용자 친화적으로 출력한다.
# ---------------------------------------------------------------------------
def print_turn_result(state: GameState) -> None:
    """한 턴 후 state의 핵심 필드를 사용자 친화적으로 출력한다."""
    validation_result = state["validation_result"]
    grade = validation_result.grade if validation_result is not None else "?"
    grade_emoji = GRADE_EMOJI.get(grade, "?")

    print(
        f"\n[{grade_emoji} {grade}] 토큰: {state['tokens_remaining']} | 턴: {state['turn_count']}"
    )
    print(f"\n💬 {state['assistant_message']}")

    if state["decomposition_tree"]:
        print(f"\n📊 분해 트리 ({len(state['decomposition_tree'])}개)")
        for fact in state["decomposition_tree"]:
            print(f"  - {fact.key}: {fact.value}")
