# ReAct: 두 tool 기반 추론·행동 루프

질문에 답하기 위해 모델이 생각(thought), 행동(action), 관찰(observation)을 반복하는 ReAct 연습 프로젝트이다. search와 lookup은 실제로 실행되는 tool이고, finish는 답은 반환하며 반복을 끝낸다.

## 1. 서론

### 1.1 목적

모델이 질문만 보고 바로 답하는 대신, 필요한 정보를 찾고 관찰한 결과에 따라 다음 행동을 선택하는 과정을 구현함

- `search`로 관련 문서를 찾음
- `lookup`으로 찾은 문서에서 필요한 문장을 찾음
- 각 관찰을 기록하여, 다음 행동을 고를 떄 사용
- 충분한 정보를 얻으면 `finish`로 답 제출

### 1.2 참고 논문

[ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/pdf/2210.03629)은 추론 흔적과 외부 행동을 번갈아 수행하는 방식을 제안하였음. 논문의 Wikipedia 환경에서 `search[entity]`는 해당 문서의 첫 다섯 문장을 보여주고, 문서가 없다면 비슷한 항목 top-5를 제안함. `lookup[string]`은 현재 문서에서 검색어가 포함된 다음 문장을 찾음.<br>

본 프로젝트는 이 흐름을 이해하기 위한 작은 예제임. 실제 Wikipedia대신 고정된 문서 세 개를 사용하며, `search`는 첫 문장 하나, `lookup`은 첫 번째 일치 문장 하나만을 반환.

## 2. 본론

### 2.1 프로젝트 구성

- `react_agent.py`: 예제 문서, tool, ReAct 루프, 모델 호출, 자체 점검과 실행 진입점
- `faithfulness_judge.py`: RAGAS 프로젝트에서 작성한 Ollama JSON 호출 함수 `ask_json()`과 서버 주소 제공

### 2.2 환경 설정

- Python 3
- 로컬 Ollama, qwen3:8b
- 검색 대상: ReAct, HotpotQA, FEVER 문서

### 2.3 행동과 관찰

모델의 한 단계 출력은 `{thought, action, input}`. `thought`은 다음 행동을 고른 짧은 이유이며, action은 `search`·`lookup`·`finishi` 중 하나, `input`은 행동에 전달 할 문자열. `observation`은 도구 실행 결과이며, 모델의 다음 호풀에 전달할 `history`에 저장. `finish` 단계의 `observation`은 `None`

| **행동** | **입력** | **실행 결과** |
|---------|---------|-------------|
| search | 문서 검색어 | 제목과 공통 단어가 가장 많은 문서를 열고 첫 문장을 반환 |
| lookup | 찾을 문자열 | 현재 문서의 두 번째 문장부터 검색어가 포함된 첫 문장을 반환 |
| finish | 최종 답 | 도구 호출 없이 반복을 끝내고 답을 반환 |

*현재 코드는 네이티브 function calling API 대신, 모델의 JSON 출력을 python이 해석해서 해당 함수를 직접 호출함*

### 2.4 워크플로우

![ReAct Workflow](./image/react.drawio.png)

원래 질문을 처음부터 고정된 검색어와 문장 검색어로 나누지 않음. `decide()`가 질문과 history를 보고 매 단계의 action과 input을 새로 선택. `react()`는 실행, 기록, 종료를 담당.

### 2.5 주요 함수

| **함수** | **역할** |
|---------|---------|
| `search(query)` | 고정된 문서 중 제목이 검색어와 가장 잘 맞는 문서 열기 |
| `lookup(page, term)` | 열린 문서에서 term이 포함된 문장 찾기 |
| `decide(question, history)` | RAGAS의 `ask_json()`으로 다음 행동의 JSON 받기 |
| `react(question, decide, max_steps=6)` | 행동과 관찰을 반복하고 최종답과 기록 반환 |
| `self_check()` | 모델 없이 도구 실행과 단계 제한 확인 |

`STEP_SCHEMA`는 모델 응답을 thought, action, input 세 문자열로 제한하고, action의 값도 세 행동 중 하나로 제한.
RAGAS는 같은 JSON 호출 함수를 주장 추출·근거 판정에 사용, ReAct는 반복적인 행동 선택에 재사용.

### 2.6 실행 예

질문: **Which ReAct benchmark requires multi-hop reasoning?**

1. `search[ReAct benchmarks]` → `ReAct` 문서의 첫 문장을 관찰
2. `lookup[multi-hop reasoning]` → `HotpotQA requires multi-hop reasoning over multiple Wikipedia passages.`를 관찰
3. `finish[HotpotQA]` → 최종 답 `HotpotQA`를 반환

## 3. 결론

### 3.1 결과

자체 점검에서 검색, 관찰, 종료, 단계 제한을 확인. 로컬 qwen3:8b로 위 질문을 한 번 실행했을 떄 `search` &rarr; `lookup` &rarr; `finish` 순서로 진행하였고 답은 HotpotQA였음. 잘못된 행동 형식은 거절하였으며, 제한 단계 안에서 finish가 없으면 오류로 제한하였음.

### 3.2 한계점

- 고정 문서 세 개만 검색하므로 실제 Wikipedia 검색이나 문서 부재 시 유사 항목 제안이 없음
- `lookup`은 첫 일치 문장만 반환하므로 같은 검색어의 다음 일치 문장을 순서대로 탐색하지 않음
- 모델이 관찰과 무관한 답을 `finish`로 제출해도 코드가 답의 근거를 검증하지 못함
- CoT-SC 전환은 구현되지 않음. 실제 모델 실행 결과도 질문 하나에 대한 한 번의 확인일 뿐

## 참고 문서

- [ReAct 논문](https://arxiv.org/pdf/2210.03629)
- `react_agent.py`: 이번 루프의 구현
- `faithfulness_judge.py`: W2에서 재사용한 `ask_json()` 구현