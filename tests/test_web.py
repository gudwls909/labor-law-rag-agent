"""웹 API: Agent 실행은 가짜로 바꿔서 (API 호출 없음)"""
import json

import pytest
from fastapi.testclient import TestClient

from web import app as web


@pytest.fixture
def client(monkeypatch):
    def fake_run(question, user_id, retriever, con, on_step=None, llm=None):
        on_step("get_article", {"reference": "근로기준법 제60조"})
        return {"final": {"answer": "16일", "citations": ["근로기준법 제60조"], "answerable": True},
                "cost_usd": 0.01, "latency_s": 1.0}
    monkeypatch.setattr(web.agent, "run", fake_run)
    monkeypatch.setitem(web._usage, "day", None)  # 사용량 초기화
    return TestClient(web.app)


def test_ask_streams_steps_then_final_with_resolved_citation(client):
    r = client.post("/api/ask", json={"question": "연차 며칠?", "user_id": "E002"})
    evs = [json.loads(line) for line in r.text.splitlines()]
    assert [e["type"] for e in evs] == ["step", "final"]
    assert evs[1]["citations"] == [{"text": "근로기준법 제60조", "id": "근로기준법(법률) 제60조"}]


def test_unknown_user_and_long_question_rejected(client):
    assert client.post("/api/ask", json={"question": "q", "user_id": "E999"}).status_code == 400
    assert client.post("/api/ask", json={"question": "가" * 501, "user_id": "E002"}).status_code == 422


def test_per_ip_limit_and_daily_budget(client, monkeypatch):
    monkeypatch.setattr(web, "PER_IP_DAILY", 2)
    codes = [client.post("/api/ask", json={"question": "q", "user_id": "E002"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    monkeypatch.setitem(web._usage, "day", None)
    monkeypatch.setattr(web, "DAILY_BUDGET_USD", 0.015)  # 첫 질문 $0.01 → 아직 통과, 두 번째 뒤 초과
    codes = [client.post("/api/ask", json={"question": "q", "user_id": "E002"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_article_lookup_accepts_alias(client):
    assert client.get("/api/article", params={"id": "취업규칙 제7조"}).json()["id"] == "예시전자 취업규칙(사내규정) 제7조"


def test_demo_requests_cleared_once_per_day_and_no_public_reset(client, monkeypatch):
    con = web.hrdb.connect()
    web.hrdb.request_leave(con, "E002", "연차", "2026-12-10", 1)
    monkeypatch.setattr(web, "_cleared_day", None)  # 어제 지운 상태라고 가정 → 오늘 첫 요청에서 지운다
    assert client.get("/api/me/E002").json()["leave_requests"] == []
    web.hrdb.request_leave(con, "E002", "연차", "2026-12-10", 1)
    assert len(client.get("/api/me/E002").json()["leave_requests"]) == 1  # 같은 날에는 다시 지우지 않는다
    assert client.post("/api/reset").status_code in (404, 405)
