# HR Document Agent

한국 노동 관계 법령과 (가상) 회사 취업규칙을 근거로 인사·노무 질문에 **조문을 인용해** 답하고,
휴가 신청 같은 업무를 HR 시스템 도구로 실행하는 Agent. 근거가 실제로 맞는지, 모르는 것을 모른다고 하는지까지 평가한다.

> **데모: https://hr.hyungjinkim.dev** (데모 직원을 골라 질문. 답 하나에 30초 안팎)
>
> 데모·평가용이며 법률 자문이 아니다.
>
> **held-out (24문항, 3회 반복, 규칙을 먼저 커밋)**: Agent **22.3/24**, 키워드 검색 + LLM 17.0, 임베딩 16.0, 문서 없는 LLM 8.7. Agent − 키워드 문항당 차이 +0.22, 95% CI [+0.03, +0.43]. Agent는 실행·직원 질문을 전부 맞혔고, 답이 없는 질문에서 3번 중 1번꼴로 일반 정보를 덧붙여 답하려 했다 ([기록 6번](docs/troubleshooting_log.md))

## 실행

```bash
conda create -n hr-agent python=3.11 && conda activate hr-agent
pip install openai python-dotenv numpy pytest langgraph langchain-openai fastapi uvicorn
cp .env.example .env        # OPENAI_API_KEY
pytest                      # 112개, API 호출 없음 (가짜 LLM)
python -m hr.agent "입사 1년이 안 됐는데 연차 쓸 수 있나요?" E001
python eval/run_agent.py --split dev --tag v2
uvicorn web.app:app --port 8000   # 웹 서비스 → http://localhost:8000
```

## 웹 서비스 (`web/`)

- 데모 직원(E001~E007)을 골라 질문한다. Agent는 고른 직원 본인의 정보만 조회·신청할 수 있다 (사번은 코드가 고정).
- Agent가 쓰는 도구(조문 검색, 조문 읽기, HR 조회, 휴가 신청)를 **실시간으로** 보여준다. 답 하나에 평균 약 30초 걸려서 진행 과정을 보여주는 게 필요했다.
- 인용한 조문을 누르면 원문이 뜬다. 근거가 없으면 "인사팀에 문의" 안내가 붙는다.
- 공개 배포용 비용 상한: 하루 전체 예산 `DAILY_BUDGET_USD`(기본 $2), IP당 하루 `PER_IP_DAILY`(기본 30)개. 질문은 500자까지.
- shortcut: HR DB는 SQLite 파일 하나를 방문자가 같이 쓴다. 데모 휴가 신청은 매일 자동으로 지운다 (누구나 누르는 초기화 버튼은 남의 내역까지 지워서 뺐다). 실제 사용자 계정이 생기면 Postgres로.

## 데이터

| 문서 | 출처 | 시행일 | 조문 |
|---|---|---|---|
| 근로기준법, 시행령 | [legalize-kr](https://github.com/legalize-kr/legalize-kr) (국가법령정보센터 원문, 공공저작물) | 2026-10-02, 2025-10-23 | 128, 75 |
| 남녀고용평등과 일ㆍ가정 양립 지원에 관한 법률, 시행령 | 〃 | 2026-11-27 | 72, 39 |
| 근로자퇴직급여 보장법, 시행령 | 〃 | 2026-07-01, 2026-03-24 | 68, 79 |
| 최저임금법, 시행령 | 〃 | 2026-12-08, 2019-01-01 | 32, 26 |
| 예시전자 취업규칙 (가상) | 직접 작성 | 2026-01-01 | 14 |

- 조문 하나를 검색 단위 하나로 쓴다(533개). 근거 대조를 "법령명 + 조 번호"로 하기 때문이다. 부칙과 삭제된 조문은 뺐다.
- 가짜 HR 시스템: 직원 7명(입사 1년 미만, 출근율 80% 미만, 수습 중, 장기근속, 육아휴직 등), 휴가 신청. 기준일 2026-12-01 고정.

## 구성 (진행 상황)

- [x] `hr/corpus.py`: 법령 마크다운 → 조문 단위 (`data/corpus.jsonl`)
- [x] `hr/hrdb.py`: 가짜 HR 시스템 (직원 조회, 휴가 신청, 사내 규정의 형식 검사)
- [x] 평가 세트 (`data/eval/`): dev 32 + held-out 24. 범주: 회사 규정, 법 조문, **2026년 개정 조문**, 법+규정 연결, 직원 정보, 연차 계산, 휴가 신청, 신청 거부, **법과 규정의 충돌**, **답이 없는 질문**. 질문마다 근거 조문과 그 원문 문구를 달고 테스트로 검증
- [x] `hr/reference.py`: 연차 계산 참조 구현 (정답·HR 시드 검증용, Agent에게는 주지 않음)
- [x] 베이스라인 (dev): 문서 없는 LLM 14/32 (2026 개정 조문 0/3, 옛 법으로 답함), 키워드 검색 23/32, 임베딩 21/32, 둘 다 23/32. 실행·직원 정보·충돌·참조 따라가기에서 막힘 ([기록 4번](docs/troubleshooting_log.md))
- [x] Agent (`hr/agent.py`, LangGraph): 도구 5개 + 인용 검증(읽은 조문만 인용 가능). 본인 정보만 조회·신청하도록 코드로 강제. **dev 30/32** (키워드 검색 + LLM 23/32), 실행·직원 질문 전부 정답 ([기록 5번](docs/troubleshooting_log.md))
- [x] held-out 평가 (`eval/summarize.py`)
- [x] 조문 참조 그래프 (`hr/graph.py`, 간선 840개, 무작위 30개 대조 30/30): dev 검색 recall@5 19→22/24, 한 번 검색 RAG 23→26/32. Agent는 원래 참조를 도구로 따라가서 그대로(29~30/32) → Agent에는 안 씀 ([기록 7번](docs/troubleshooting_log.md))
- [x] 사내 대화 → 업무 규칙 추출 (`hr/extract.py`, JSON 스키마 + 근거 구절 대조 + 권한 확인): dev 정답 규칙 18/18, 함정 위반 0 (naive 1~2). held-out(사람이 검토한 정답, 1회): 정답 규칙 10/10, 함정 위반 0 (naive 1). Agent 대화 질문 held-out 2/8 → 7/8, 원문 스레드 검색과 정답은 같고(7/8) 비용 −27%. 원문은 동료 추측을 근거로 써서 틀림 ([기록 8번](docs/troubleshooting_log.md))
- [x] 직원 피드백 → 지식 (`hr/feedback.py`, 웹 `/admin`): 주장 정리 → 법령·취업규칙 대조(근거 구절을 코드가 확인) → 인사 담당자 승인해야 지식. 어긋나는 피드백은 담당자도 승인 불가. held-out 판정 6/8 (사람이 검토한 정답, 1회; 실행 뒤 정답을 확정할 수 없는 G06을 사용자 결정으로 pending으로 바꾸면 7/8): 틀린 2개는 모두 막을 것을 담당자에게 넘긴 쪽이고 원인은 검색. 검증 없이 써도 Agent가 법령을 우선해 오염은 안 일어남 — 게이트 효과를 답 정답률로 보인 것은 아님 ([기록 9번](docs/troubleshooting_log.md))
- [x] 웹 서비스 (`web/`, FastAPI + 진행 과정 스트리밍 UI)
- [x] 배포: https://hr.hyungjinkim.dev (1GB VM, systemd, 메모리 상한 350MB, Cloudflare Tunnel)
