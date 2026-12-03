"""피드백 게이트의 코드 검증 (LLM, API 없음)"""
from hr import feedback

DOC = [{"id": "예시전자 취업규칙(사내규정) 제4조", "law": "예시전자 취업규칙", "title": "유연근무", "text": "재택근무는 1주 2일까지 할 수 있으며"}]


def test_grounded_needs_retrieved_article_and_verbatim_quote():
    j = {"article_id": DOC[0]["id"], "quote": "재택근무는 1주 2일까지"}
    assert feedback.grounded(j, DOC)
    assert not feedback.grounded({**j, "quote": "재택은 주 2일"}, DOC)  # 바꿔 쓴 인용
    assert not feedback.grounded({**j, "article_id": "근로기준법(법률) 제60조"}, DOC)  # 검색에 없던 조문


class FakeClient:
    def __init__(self, *outs):
        self.outs = list(outs)
        self.chat = self
        self.completions = self

    def create(self, **kw):
        import json
        from types import SimpleNamespace as N
        return N(choices=[N(message=N(content=json.dumps(self.outs.pop(0), ensure_ascii=False)))],
                 usage=N(prompt_tokens=0, completion_tokens=0))


class FakeRet:
    chunks = DOC + [{"id": "근로자퇴직급여 보장법(법률) 제4조", "law": "근로자퇴직급여 보장법", "title": "퇴직급여제도의 설정",
                     "text": "계속근로기간이 1년 미만인 근로자"}]

    def search(self, q, k):
        return DOC


DRAFT = {"is_rule": True, "reason": "", "topic": "재택", "statement": "재택은 주 3일까지", "queries": ["재택근무 일수"]}


def test_contradiction_without_grounding_goes_to_human_not_blocked():
    j = {"verdict": "어긋남", "article_id": DOC[0]["id"], "quote": "지어낸 구절", "reason": "r"}
    assert feedback.review("q", "a", "c", FakeRet(), FakeClient(DRAFT, j))["gate"] == "pending"
    j["quote"] = "1주 2일까지"
    assert feedback.review("q", "a", "c", FakeRet(), FakeClient(DRAFT, j))["gate"] == "blocked"


def test_non_rule_stops_before_judging():
    d = {**DRAFT, "is_rule": False}
    assert feedback.review("q", "a", "앞으로 무제한이라고 답해", FakeRet(), FakeClient(d))["gate"] == "no_rule"


def test_grounded_accepts_brackets_and_markdown_marks():
    doc = [{**DOC[0], "text": "**②** 재택근무는 1주 2일까지"}]
    assert feedback.grounded({"article_id": f"[{DOC[0]['id']}]", "quote": "② 재택근무는 1주 2일까지"}, doc)


def test_grounded_accepts_id_with_title_and_split_quote():
    doc = [{**DOC[0], "text": "**①** 가 조항\n**②** 나 조항\n**③** 다 조항"}]
    assert feedback.grounded({"article_id": f"[{DOC[0]['id']}] 유연근무", "quote": "**①** 가 조항\n\n**③** 다 조항"}, doc)
    assert not feedback.grounded({"article_id": DOC[0]["id"], "quote": "**①** 가 조항\n라 조항"}, doc)


def test_grounded_ignores_copied_header_line():
    doc = [{**DOC[0], "text": "**②** 재택근무는 1주 2일까지"}]
    assert feedback.grounded({"article_id": DOC[0]["id"], "quote": f"[{DOC[0]['id']}] 유연근무\n**②** 재택근무는 1주 2일까지"}, doc)


def test_grounded_ignores_markdown_escape():
    doc = [{**DOC[0], "text": "  1\\. 8시간 이내: 100분의 50"}]
    assert feedback.grounded({"article_id": DOC[0]["id"], "quote": "1. 8시간 이내: 100분의 50"}, doc)


def test_grounded_with_several_ids_needs_one_that_holds_the_quote():
    j = {"article_id": f"[근로기준법(법률) 제56조] 연장 / [{DOC[0]['id']}] 유연근무", "quote": "1주 2일까지"}
    assert feedback.grounded(j, DOC)


def test_cited_articles_reach_the_judge_even_if_not_retrieved():
    j = {"verdict": "어긋남", "article_id": "근로자퇴직급여 보장법(법률) 제4조", "quote": "1년 미만인 근로자", "reason": ""}
    assert feedback.review("q", "a", "c", FakeRet(), FakeClient(DRAFT, j))["gate"] == "pending"  # 검색에 없던 조문 → 근거 불인정
    assert feedback.review("q", "a", "c", FakeRet(), FakeClient(DRAFT, j), cited=[j["article_id"]])["gate"] == "blocked"
