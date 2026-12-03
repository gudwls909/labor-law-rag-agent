"""Agent 도구. 실행 한 번(질문 하나)마다 make_tools()로 새로 만든다.

- 질문한 직원 본인의 정보만 조회·신청할 수 있다. 사번은 도구 인자로 받지 않고 코드가 고정한다
  (프롬프트로 "남의 정보는 보지 마"라고 부탁하지 않고 할 수 없게 만든다 — exp-ops 원칙).
- Agent가 실제로 읽은 조문 id를 기록한다 → 답의 인용이 읽은 조문인지 검증하는 데 쓴다.
"""

from langchain_core.tools import tool

from hr import grade, graph, hrdb
from hr.retrieval import Retriever

_REFS, _ = graph.build()
SHOW_REFS = False  # 조문 아래에 참조 조문 목록 붙이기. dev에서 정답률은 같고 비용만 +32%라 끔 (기록 7번)


def fmt(c):
    refs = _REFS.get(c["id"]) if SHOW_REFS else None
    tail = f"\n→ 이 조문이 참조하는 조문: {', '.join(refs[:10])}" if refs else ""  # 여러 단계 참조를 get_article로 따라가게
    return f"[{c['id']}] {c['title']} (시행 {c['effective']})\n{c['text']}{tail}"


def make_tools(retriever: Retriever, con, user_id=None):
    seen = set()  # 이번 실행에서 Agent가 본 조문 id
    articles = {c["id"]: c for c in retriever.chunks}  # 대화에서 뽑은 업무지식이 더해졌으면 그것도

    @tool
    def search_documents(query: str, k: int = 5) -> str:
        """법령(근로기준법, 남녀고용평등법, 근로자퇴직급여 보장법, 최저임금법과 각 시행령)과 예시전자 취업규칙에서 조문을 검색한다."""
        docs = retriever.search(query, max(1, min(int(k), 10)))
        seen.update(c["id"] for c in docs)
        return "\n\n".join(fmt(c) for c in docs)

    if any(c.get("kind") in ("대화", "피드백") for c in retriever.chunks):
        search_documents.description += " 사내 메신저 대화와 승인된 직원 피드백에서 정리한 업무 지식(절차·기한·금액·담당)도 함께 검색된다."

    @tool
    def get_article(reference: str) -> str:
        """조문 하나를 전문으로 가져온다. 예: "근로기준법 제60조", "남녀고용평등법 제18조의2", "취업규칙 제7조".
        다른 조문을 가리키는 규정("~ 제N조에 따른다")을 따라갈 때 쓴다."""
        cid = reference if reference in articles else grade.cite_to_id(reference)
        if cid is None or cid not in articles:
            return f"찾을 수 없는 조문: {reference}"
        seen.add(cid)
        return fmt(articles[cid])

    @tool
    def get_my_employee_info() -> str:
        """질문한 직원 본인의 HR 정보 (입사일, 출근율, 이번 연차 부여·사용·잔여 일수, 수습 여부, 재직 상태)."""
        if not user_id:
            return "질문한 직원이 확인되지 않아 조회할 수 없다"
        return str(hrdb.get_employee(con, user_id))

    @tool
    def list_my_leave_requests() -> str:
        """질문한 직원 본인의 휴가 신청 내역."""
        if not user_id:
            return "질문한 직원이 확인되지 않아 조회할 수 없다"
        return str(hrdb.list_leave_requests(con, user_id))

    @tool
    def request_my_leave(leave_type: str, start_date: str, days: float) -> str:
        """질문한 직원 본인의 휴가를 신청한다 (팀장 승인 대기로 등록). 직원이 신청을 명시적으로 요청했을 때만 쓴다.
        leave_type: 연차|병가|경조|리프레시, start_date: YYYY-MM-DD, days: 0.5 단위 (반차 = 0.5)"""
        if not user_id:
            return "질문한 직원이 확인되지 않아 신청할 수 없다"
        return str(hrdb.request_leave(con, user_id, leave_type, start_date, days))

    tools = [search_documents, get_article, get_my_employee_info, list_my_leave_requests, request_my_leave]
    return tools, seen
