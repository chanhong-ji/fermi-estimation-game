# 페르미 추정 게임 (Fermi Estimation Game)

> 즉답의 시대에, 의도적으로 천천히 사고하게 만드는 추정 게임.

LangGraph 기반의 멀티 노드 에이전트 시스템으로, 사용자가 페르미 문제를
좋은 질문을 통해 분해해가며 풀어나가는 게임형 학습 도구입니다.

---

## 1. 에이전트 정보

### 이름

**Fermi Estimation Game Agent** (코드네임: `fermi-coach`)

### 목적

ChatGPT 같은 LLM에게 _"페르미 문제를 풀어줘"_ 라고 하면 즉시 답을 줘버려서
사용자의 사고력 훈련이 일어나지 않습니다. 이 에이전트는 다음을 해결합니다:

- **즉답을 의도적으로 차단**하여 사용자가 직접 사고하도록 유도
- **좋은 질문하기 능력** 자체를 게임 메커닉으로 훈련
- **분해 트리를 시각적으로 누적**시켜 추정 사고 과정을 가시화
- **자원 제약(질문 토큰)** 을 통해 의사결정의 무게를 부여

### 타겟 사용자

- 사고력을 키우고 싶은 개인
- 추정/논리 게임에서 재미를 느끼는 사람
- 모바일/데스크탑에서 5-10분 단위 세션을 즐기는 사용자

---

## 2. 핵심 기능

### 기능 1: 3단계 검증 기반 질문 등급화

사용자가 던진 질문을 **단일 LLM 호출 + Chain of Thought + 단락 평가** 방식으로
3가지 기준을 검증하여 등급을 매깁니다.

| 검증 기준                       | 통과 조건                  | 예시                                          |
| ------------------------------- | -------------------------- | --------------------------------------------- |
| **원자성** (Atomicity)          | 단일 사실로 답할 수 있는가 | ✅ "서울 인구는?" / ❌ "메뉴와 가격은?"       |
| **사실 기반** (Fact-based)      | 통계/사실로 답할 수 있는가 | ✅ "20대 비율은?" / ❌ "사람들이 좋아하나요?" |
| **목표 분리** (Goal Separation) | 최종 답을 직접 묻지 않는가 | ✅ "1인당 방문 횟수는?" / ❌ "카페 개수는?"   |

**등급 시스템:**

- 🟢 **Good**: 3개 검증 모두 통과 → 사실 답변 + 토큰 +1
- 🟡 **Decomposable**: 원자성 위반 → 쪼개기 힌트 + 토큰 변동 없음
- 🔴 **Out of Scope**: 사실 기반 또는 목표 분리 위반 → 가이드 + 토큰 −1

### 기능 2: 분해 트리 기반 진척 가시화

매 턴마다 사용자가 모은 사실들이 **트리 구조**로 누적되어 화면에 표시됩니다.
이는 페르미 추정의 본질인 _"문제를 작은 하위 문제로 분해"_ 하는 사고 과정을
시각적으로 외화(externalize)합니다.

```

서울 카페 수
├── 서울 인구: ~940만 ✅
├── 카페 이용 인구 비율: ~60% ✅
├── 1인당 월 방문 횟수: ?
└── 카페당 월 평균 고객: ?

```

### 기능 3: 토큰 경제 + 회고 기반 학습

사용자는 시작 시 **N개의 질문 토큰**을 받습니다 (난이도별 차등). 좋은 질문은
보너스를, 나쁜 질문은 손실을 줘서 _"의미 있는 질문 던지기"_ 를 강제합니다.

게임 종료 후 **회고 단계**에서:

- 실제 통계와 비교하여 오차 배수 산출
- 가장 영향이 컸던 가정을 LLM이 분석
- 다음 도전을 위한 인사이트 메시지 제공

---

## 3. 게임 플로우 개요

총 4페이즈로 구성되며, 한 세션은 **5-10분** 내외입니다.

| 페이즈         | 핵심 메커닉                        | 평균 시간 |
| -------------- | ---------------------------------- | --------- |
| 1. 문제 출제   | 규칙 명시, 토큰 부여               | 30초      |
| 2. 질문 루프   | 3단계 검증 + 단락 평가 + 토큰 경제 | 3-5분     |
| 3. 공식 세우기 | 수집한 사실로 공식 입력            | 1분       |
| 4. 결과 + 회고 | 오차 분석 + 인사이트 생성          | 1분       |

---

## 4. 그래프 구조

### 4.1 전체 플로우 (페이즈 단위)

```mermaid
flowchart TD
    Start([세션 시작]) --> P1[Phase 1: 문제 출제]
    P1 --> P2{Phase 2: 질문 루프}
    P2 -->|토큰 남음| P2
    P2 -->|토큰 소진 or 사용자 종료| P3[Phase 3: 공식 입력]
    P3 --> P4[Phase 4: 결과 + 회고]
    P4 --> End([세션 종료])

    style P1 fill:#E1F5EE,stroke:#1D9E75
    style P2 fill:#EEEDFE,stroke:#534AB7
    style P3 fill:#FAEEDA,stroke:#BA7517
    style P4 fill:#FAECE7,stroke:#D85A30
```

### 4.2 페이즈 2 세부 구조 (한 턴)

게임의 코어 루프. **단일 LLM 검증 → 등급 분기 → 등급별 응답 생성** 구조.
🟢 등급에서는 `Fact Generator` 가 `lookup_statistic` 도구를 호출하고,
도구 결과를 받아 다시 호출되어 최종 사실 응답을 생성합니다.

```mermaid
flowchart TD
    Input([사용자 질문 입력]) --> Validator[Validator Node<br/>LLM: CoT + 단락 평가]
    Validator --> Branch{등급 분기}

    Branch -->|🟢 Good| FactGen[Fact Generator<br/>LLM + bind_tools]
    Branch -->|🟡 Decomposable| HintGen[Hint Generator<br/>LLM: 쪼개기 힌트 생성]
    Branch -->|🔴 Out of Scope| GuideGen[Guide Generator<br/>LLM: 재시도 가이드]

    FactGen --> ToolCond{tool_calls?}
    ToolCond -->|있음| ToolNode[Tool Node<br/>lookup_statistic 실행]
    ToolNode --> FactGen
    ToolCond -->|없음| StateUpdate

    StateUpdate[State 업데이트<br/>함수: 토큰/턴 갱신]
    HintGen --> StateUpdate
    GuideGen --> StateUpdate

    StateUpdate --> NextTurn{토큰 잔량 체크}
    NextTurn -->|토큰 > 0| Input
    NextTurn -->|토큰 = 0| Phase3([Phase 3으로])

    style Validator fill:#EEEDFE,stroke:#534AB7
    style FactGen fill:#E1F5EE,stroke:#1D9E75
    style HintGen fill:#FAEEDA,stroke:#BA7517
    style GuideGen fill:#FAECE7,stroke:#D85A30
    style ToolNode fill:#E6F0FB,stroke:#3470B7
    style StateUpdate fill:#F1EFE8,stroke:#888780
```

### 4.3 노드 타입 분류

| 노드                | 타입     | 책임                                                                           |
| ------------------- | -------- | ------------------------------------------------------------------------------ |
| `validator`         | LLM      | 3단계 검증 + 등급 판정 (CoT + 단락 평가)                                       |
| `fact_generator`    | LLM      | 🟢일 때 `lookup_statistic` 도구 호출 후 모호한 사실값 답변 (도구 미사용 가능)  |
| `hint_generator`    | LLM      | 🟡일 때 쪼개기 힌트 메시지                                                     |
| `guide_generator`   | LLM      | 🔴일 때 재시도 가이드                                                          |
| `tool_node`         | 도구     | LangGraph `ToolNode` — `lookup_statistic` 실행 후 `fact_generator` 로 복귀    |
| `state_updater`     | 함수     | 토큰/턴 카운트 갱신 (GREEN +1 / YELLOW 0 / RED −1)                             |
| `reflection`        | LLM      | 페이즈 4의 회고 분석 _(예정)_                                                  |
| `problem_loader`    | 함수     | 문제 풀에서 출제 _(예정)_                                                      |
| `formula_evaluator` | 함수     | 공식 파싱 및 계산 _(예정)_                                                     |
| `phase_router`      | 함수     | 다음 페이즈 결정 _(예정)_                                                      |

---

## 5. 설계 원칙 (ADR 요약)

본 에이전트는 다음 핵심 결정을 기반으로 설계되었습니다.

### 결정 1: LLM 호출은 자율 판단이 필요한 곳에만

기능마다 에이전트를 만들지 않습니다. 결정론적 로직(계산, 트리 갱신,
토큰 카운팅)은 일반 함수로 처리하고, **자연어 이해/생성/비결정적 판단**
이 필요한 곳에만 LLM 노드를 배치합니다.

### 결정 2: 검증은 단일 LLM 호출 + Chain of Thought

3단계 검증을 순차 3번 호출하지 않고, 단일 호출에서 단계적 추론을
유도합니다. **비용 1/3, 레이턴시 1/3** 의 효과.

### 결정 3: 단락 평가(Short-Circuit)로 검증

3가지 검증 중 하나라도 실패하면 즉시 종료하고 응답 노드로 분기.
출력 토큰 절약 + 사용자 메시지 명확성 확보.

### 결정 4: 검증과 응답 생성을 분리

`Validator` 와 `Fact/Hint/Guide Generator` 를 별개 노드로 분리.
**책임 단일화 + 그래프 분기 시각화 + 향후 모델 차등 사용 가능.**

---

## 6. 기술 스택

- **Python 3.13+** · 패키지 매니저는 **uv**
- **LangGraph** — `StateGraph` + `ToolNode` + `tools_condition` 으로 도구 호출 루프 구성
- **LangChain** — LLM 호출 및 프롬프트 관리, `bind_tools` 로 도구 결합
- **Pydantic** — 구조화된 LLM 출력 강제 (`with_structured_output`)
- **OpenAI** — 기본 LLM (`src/constant.py` 의 `MODEL` 상수로 관리)
- **dotenv** — `.env` 의 `OPENAI_API_KEY` 로드

---

## 7. 프로젝트 구조

```
demo-agent/
├── README.md
├── pyproject.toml
├── uv.lock
├── main.py                       # CLI 진입점 (인터랙티브 모드)
├── main.ipynb                    # 그래프 시각화용 노트북
└── src/
    ├── graph.py                  # LangGraph 그래프 정의 (ToolNode 포함)
    ├── state.py                  # GameState / ValidationResult / FactItem
    ├── constant.py               # MODEL 등 상수
    ├── nodes/
    │   ├── validator.py          # 3단계 검증 LLM 노드
    │   ├── responders.py         # fact / hint / guide generators
    │   ├── functions.py          # state_updater 등 결정론적 함수 노드
    │   └── prompt.py             # 노드별 시스템 프롬프트
    ├── tools/
    │   └── statistics.py         # lookup_statistic + 통계 사전
    └── helpers/
        ├── scenarios.py          # 초기 State / 시나리오 자동 실행
        └── print_turn_result.py  # 한 턴 결과 출력
```

> 향후 추가 예정: `nodes/reflection.py`, `problems/pool.json`, `tests/`

---

## 8. 명시적 비범위 (Out of Scope)

다음은 **MVP 1차 범위에서 의도적으로 제외**합니다. 코어 루프가 작동한 후
추가 가능합니다.

- 사용자 인증 / 데이터 영속화 인프라
- 온보딩 / 튜토리얼 경험
- 점수 시스템 세부 밸런싱 (S/A/B/C/D 등)
- 게이미피케이션 확장 (배지, 연속 학습일, 리더보드 등)
- UI 디자인 / 프론트엔드 구현
- 푸시 알림 / 공유 기능
- 장기 메모리 (Store) — 코어 루프 검증 후 추가

---

## 9. 알려진 리스크

### 리스크 1: 질문 검증 정확도

3단계 검증을 LLM이 정확히 분류하는 것이 핵심 가정입니다. 경계 케이스에서
오분류가 발생하면 게임이 성립하지 않습니다.

**대응**:

- 시스템 프롬프트에 풍부한 few-shot 예시 포함
- 50-100개 골든셋(Golden Set)으로 분류 정확도 측정
- 80% 이상 정확도가 마지노선

### 리스크 2: 사실값 LLM 환각

🟢 응답 시 LLM이 잘못된 통계를 제공할 가능성.

**대응**:

- 모든 사실값을 _"약 N (추정)"_ 같은 모호한 형태로 노출
- 페이즈 4 회고에서 web search 또는 사전 큐레이션된 ground truth로 보정

---

## 10. 향후 로드맵

| 단계          | 내용                                                                          |
| ------------- | ----------------------------------------------------------------------------- |
| **Step 1** ✅ | 에이전트 설계 (본 문서)                                                       |
| **Step 2** ✅ | LangGraph 기초 구축 (State + 최소 2개 노드)                                   |
| **Step 3** ✅ | 페이즈 2 한 턴 완전 구현 — 3 응답 노드 + `lookup_statistic` 도구 + 인터랙티브 CLI |
| **Step 4**    | 페이즈 1, 3, 4 통합                                                           |
| **Step 5**    | 골든셋 평가 + 프롬프트 튜닝                                                   |
| **Step 6**    | 장기 메모리 통합                                                              |
| **Step 7**    | UI 통합 (Streamlit/Gradio)                                                    |
