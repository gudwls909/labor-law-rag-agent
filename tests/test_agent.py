"""Agent 그래프: 가짜 LLM으로 (API 호출 없음)"""
import itertools

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from hr import agent, hrdb
from hr.retrieval import Retriever

RET = Retriever("bm25")


class FakeLLM(GenericFakeChatModel):
    def bind_tools(self, tools, **kw):
        return self


def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{next(_ids)}"}])


_ids = itertools.count()


@pytest.fixture
def con(tmp_path):
    return hrdb.reset(str(tmp_path / "hr.db"))


def run(con, msgs, user="E002"):
    return agent.run("질문", user, RET, con, llm=FakeLLM(messages=iter(msgs)))


def test_answer_with_read_citation_passes(con):
    r = run(con, [call("get_article", reference="근로기준법 제60조"),
                  call("submit_answer", answer="16일", citations=["근로기준법(법률) 제60조"], answerable=True)])
    assert r["final"]["answer"] == "16일" and not r["final"]["check_problems"]


def test_unread_citation_is_rejected_once(con):
    r = run(con, [call("submit_answer", answer="16일", citations=["근로기준법 제60조"], answerable=True),   # 안 읽고 인용 → 거부
                  call("get_article", reference="근로기준법 제60조"),
                  call("submit_answer", answer="16일", citations=["근로기준법 제60조"], answerable=True)])
    assert r["final"]["check_problems"] == [] and r["llm_calls"] == 3


def test_fake_citation_kept_after_revision_limit(con):
    bad = call("submit_answer", answer="x", citations=["근로기준법 제999조"], answerable=True)
    r = run(con, [bad, call("submit_answer", answer="x", citations=["근로기준법 제999조"], answerable=True)])
    assert "존재하지 않는" in r["final"]["check_problems"][0]  # 두 번째에는 거부하지 않고 문제를 기록한 채 끝낸다


def test_leave_request_is_scoped_to_asking_user(con):
    run(con, [call("request_my_leave", leave_type="연차", start_date="2026-12-10", days=0.5),
              call("submit_answer", answer="신청했습니다", citations=[], answerable=True)], user="E002")
    assert [r["emp_id"] for r in hrdb.list_leave_requests(con, "E002")] == ["E002"]
    assert hrdb.list_leave_requests(con, "E003") == []


def test_no_user_cannot_read_hr(con):
    r = run(con, [call("get_my_employee_info"), call("submit_answer", answer="모름", citations=[], answerable=False)], user=None)
    assert r["steps"][0]["tool"] == "get_my_employee_info" and r["final"]["answerable"] is False


def test_on_step_reports_each_tool_call_in_order(con):
    seen = []
    agent.run("질문", "E002", RET, con, on_step=lambda name, args: seen.append(name),
              llm=FakeLLM(messages=iter([call("get_article", reference="근로기준법 제60조"),
                                         call("submit_answer", answer="16일", citations=["근로기준법 제60조"], answerable=True)])))
    assert seen == ["get_article", "submit_answer"]
